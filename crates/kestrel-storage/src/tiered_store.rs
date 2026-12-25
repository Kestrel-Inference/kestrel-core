// SPDX-License-Identifier: Apache-2.0

//! Unified 4KiB page store with sparse in-memory or file-backed paging.
//!
//! Memory stores wrap [`SparsePageCache`] and allocate backing pages only on
//! write. File stores pair a [`PageFile`] with a bounded [`PageCache`] and an
//! [`AsyncPageIoEngine`] that prefetches non-resident pages in the background.
//! Completed prefetches are ingested into the cache just before a synchronous
//! load consumes them, so the load becomes a cache hit. Pages already resident
//! or already scheduled are never prefetched twice.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use crate::error::StorageError;
use crate::page_cache::PageCache;
use crate::page_file::{PAGE_SIZE, PageFile, PageId};
use crate::page_io::PageIoCompletion;
use crate::page_io_async::AsyncPageIoEngine;
use crate::page_io_handle::PageIoHandle;
use crate::sparse_cache::SparsePageCache;

const ASYNC_PAGE_IO_QUEUE_CAPACITY: usize = 4;

/// Cumulative counters for [`TieredPageStore`] operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TieredPageCounters {
    /// Pages read from the backing store: synchronous cache-miss loads plus
    /// accepted asynchronous prefetch reads, counted once per page read.
    pub page_reads: u64,
    /// Pages written through to the backing store.
    pub page_writes: u64,
    /// Host page cache hits for page loads.
    pub cache_hits: u64,
    /// Host page cache misses for page loads.
    pub cache_misses: u64,
    /// Host page cache LRU evictions.
    pub evictions: u64,
}

struct PendingPrefetch {
    handle: PageIoHandle,
    pages: Vec<PageId>,
}

struct FileTier {
    cache: PageCache,
    io: AsyncPageIoEngine,
    pending: Vec<PendingPrefetch>,
    scheduled: HashSet<PageId>,
    prefetch_reads: u64,
    page_writes: u64,
}

enum TieredInner {
    Memory(SparsePageCache),
    File(Box<FileTier>),
}

/// Page store backed either by sparse host memory or a bounded file cache.
pub struct TieredPageStore {
    inner: TieredInner,
}

impl TieredPageStore {
    /// Creates a sparse in-memory store over `total_pages` logical 4KiB pages.
    pub fn new_memory(total_pages: u64, capacity_bytes: usize) -> Result<Self, StorageError> {
        let cache = SparsePageCache::new(total_pages, capacity_bytes)?;
        Ok(Self {
            inner: TieredInner::Memory(cache),
        })
    }

    /// Creates or truncates a file-backed store at `path`.
    pub fn new_file(
        path: impl AsRef<Path>,
        total_pages: u64,
        capacity_bytes: usize,
    ) -> Result<Self, StorageError> {
        let file = PageFile::create(path, total_pages)?;
        let cache = PageCache::new(file, capacity_bytes)?;
        let io = AsyncPageIoEngine::new(cache.shared_file(), ASYNC_PAGE_IO_QUEUE_CAPACITY)?;
        Ok(Self {
            inner: TieredInner::File(Box::new(FileTier {
                cache,
                io,
                pending: Vec::new(),
                scheduled: HashSet::new(),
                prefetch_reads: 0,
                page_writes: 0,
            })),
        })
    }

    /// Returns whether background prefetching is available for this backing.
    pub fn supports_prefetch(&self) -> bool {
        matches!(self.inner, TieredInner::File(_))
    }

    /// Schedules background reads for non-resident pages not already pending.
    ///
    /// File backing schedules at most `capacity_pages` distinct pages per
    /// request so prefetched pages stay resident until their matching load;
    /// remaining pages are loaded synchronously as cache misses. Pending
    /// batches are bounded by the worker queue capacity; excess requests and a
    /// full bounded queue silently skip the prefetch so the next load falls
    /// back to synchronous reads. Every prefetched page is counted once in
    /// `page_reads` when scheduled. Memory backing performs no I/O.
    pub fn prefetch_pages(&mut self, page_ids: &[PageId]) -> Result<(), StorageError> {
        match &mut self.inner {
            TieredInner::Memory(cache) => validate_sparse_pages(cache, page_ids),
            TieredInner::File(file) => file.prefetch_pages(page_ids),
        }
    }

    /// Abandons pending prefetches and waits for the worker to drain them so no
    /// stale snapshot can be ingested after a backing write.
    pub fn discard_prefetches(&mut self) {
        if let TieredInner::File(file) = &mut self.inner {
            file.discard_prefetches();
        }
    }

    /// Loads pages in request order into `out`, replacing its contents.
    pub fn load_pages(
        &mut self,
        page_ids: &[PageId],
        out: &mut Vec<Arc<[u8; PAGE_SIZE]>>,
    ) -> Result<(), StorageError> {
        match &mut self.inner {
            TieredInner::Memory(cache) => {
                validate_sparse_pages(cache, page_ids)?;
                out.clear();
                for &page_id in page_ids {
                    out.push(cache.load_page(page_id.0)?);
                }
                Ok(())
            }
            TieredInner::File(file) => file.load_pages(page_ids, out),
        }
    }

    /// Writes pages through to the backing store and caches them.
    pub fn put_pages(
        &mut self,
        page_ids: &[PageId],
        pages: &[[u8; PAGE_SIZE]],
    ) -> Result<(), StorageError> {
        match &mut self.inner {
            TieredInner::Memory(cache) => cache.put_pages(page_ids, pages),
            TieredInner::File(file) => file.put_pages(page_ids, pages),
        }
    }

    /// Returns cumulative operation counters.
    pub fn counters(&self) -> TieredPageCounters {
        match &self.inner {
            TieredInner::Memory(cache) => {
                let counters = cache.counters();
                TieredPageCounters {
                    page_reads: counters.page_reads,
                    page_writes: counters.page_writes,
                    cache_hits: counters.cache_hits,
                    cache_misses: counters.cache_misses,
                    evictions: counters.evictions,
                }
            }
            TieredInner::File(file) => file.counters(),
        }
    }
}

impl FileTier {
    fn prefetch_pages(&mut self, page_ids: &[PageId]) -> Result<(), StorageError> {
        self.validate_pages(page_ids)?;
        if page_ids.is_empty() {
            return Ok(());
        }
        if self.pending.len() >= ASYNC_PAGE_IO_QUEUE_CAPACITY {
            self.retire_completed_submissions();
            return Ok(());
        }
        let mut new_pages = Vec::with_capacity(page_ids.len());
        for &page in page_ids {
            if self.cache.is_resident(page) {
                continue;
            }
            if self.scheduled.insert(page) {
                new_pages.push(page);
            }
        }
        if new_pages.is_empty() {
            return Ok(());
        }
        new_pages.sort_unstable();
        let capacity_pages = self.cache.stats().capacity_pages;
        let request_len = new_pages.len().min(capacity_pages);
        if request_len == 0 {
            self.rollback_scheduled(&new_pages);
            return Ok(());
        }
        let Ok(scheduled_count) = u64::try_from(request_len) else {
            self.rollback_scheduled(&new_pages);
            return Err(StorageError::Capacity(String::from(
                "tiered page store prefetch page count exceeds u64",
            )));
        };
        match self.io.prefetch(&new_pages[..request_len]) {
            Ok(handle) => {
                self.prefetch_reads = self.prefetch_reads.saturating_add(scheduled_count);
                self.pending.push(PendingPrefetch {
                    handle,
                    pages: new_pages,
                });
                self.retire_completed_submissions();
                Ok(())
            }
            Err(StorageError::QueueFull { .. }) => {
                self.rollback_scheduled(&new_pages);
                Ok(())
            }
            Err(error) => {
                self.rollback_scheduled(&new_pages);
                Err(error)
            }
        }
    }

    fn load_pages(
        &mut self,
        page_ids: &[PageId],
        out: &mut Vec<Arc<[u8; PAGE_SIZE]>>,
    ) -> Result<(), StorageError> {
        self.validate_pages(page_ids)?;
        self.ingest_for(page_ids)?;
        self.retire_completed_submissions();
        self.cache.load_many_into(page_ids, out)?;
        self.retire_completed_submissions();
        Ok(())
    }

    fn put_pages(
        &mut self,
        page_ids: &[PageId],
        pages: &[[u8; PAGE_SIZE]],
    ) -> Result<(), StorageError> {
        self.cache.put_many(page_ids, pages)?;
        let writes = u64::try_from(page_ids.len()).unwrap_or(u64::MAX);
        self.page_writes = self.page_writes.saturating_add(writes);
        Ok(())
    }

    fn discard_prefetches(&mut self) {
        self.pending.clear();
        self.scheduled.clear();
        let _ = self.io.wait_all();
    }

    fn counters(&self) -> TieredPageCounters {
        let stats = self.cache.stats();
        TieredPageCounters {
            page_reads: self.prefetch_reads.saturating_add(stats.misses),
            page_writes: self.page_writes,
            cache_hits: stats.hits,
            cache_misses: stats.misses,
            evictions: stats.evictions,
        }
    }

    fn validate_pages(&self, page_ids: &[PageId]) -> Result<(), StorageError> {
        for &page_id in page_ids {
            self.cache.file().validate_page(page_id)?;
        }
        Ok(())
    }

    fn ingest_for(&mut self, wanted: &[PageId]) -> Result<(), StorageError> {
        if wanted.is_empty() || self.pending.is_empty() {
            return Ok(());
        }
        let mut pairs: Vec<(PageId, Arc<[u8; PAGE_SIZE]>)> = Vec::new();
        let mut index = 0usize;
        while index < self.pending.len() {
            if !prefetch_overlaps(&self.pending[index].pages, wanted) {
                index += 1;
                continue;
            }
            let pending = self.pending.remove(index);
            for page in &pending.pages {
                self.scheduled.remove(page);
            }
            let pending_len = pending.pages.len();
            let completions = pending.handle.wait()?;
            pairs.clear();
            if pairs.capacity() < pending_len {
                pairs.try_reserve_exact(pending_len).map_err(|_| {
                    StorageError::Capacity(String::from(
                        "failed to allocate tiered page store prefetched page batch",
                    ))
                })?;
            }
            for completion in completions {
                match completion {
                    PageIoCompletion::Read { page, data } => pairs.push((page, data)),
                    PageIoCompletion::Write { .. } => {
                        return Err(StorageError::InvalidArgument(String::from(
                            "tiered page store prefetch completed with a non-read operation",
                        )));
                    }
                }
            }
            self.cache.ingest_prefetched(&pairs)?;
        }
        Ok(())
    }

    fn retire_completed_submissions(&self) {
        let _ = self.io.poll_completed();
    }

    fn rollback_scheduled(&mut self, pages: &[PageId]) {
        for page in pages {
            self.scheduled.remove(page);
        }
    }
}

fn validate_sparse_pages(cache: &SparsePageCache, page_ids: &[PageId]) -> Result<(), StorageError> {
    for &page_id in page_ids {
        cache.validate_page(page_id.0)?;
    }
    Ok(())
}

fn prefetch_overlaps(scheduled: &[PageId], wanted: &[PageId]) -> bool {
    wanted
        .iter()
        .any(|page| scheduled.binary_search(page).is_ok())
}
