// SPDX-License-Identifier: Apache-2.0

//! Sparse in-memory 4KiB page backing with a bounded LRU cache.
//!
//! Unlike a dense `Vec` sized to `total_pages`, page storage is allocated only
//! when a page is written, so a multi-GiB logical page address space with a
//! tiny RAM cache starts at zero pages. The LRU cache remains bounded by the
//! configured byte capacity; evicted pages stay readable from the sparse
//! backing.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::error::StorageError;
use crate::page_file::{PAGE_SIZE, PageId};

const PAGE_SIZE_U64: u64 = PAGE_SIZE as u64;

/// Cumulative counters for [`SparsePageCache`] operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparsePageCacheCounters {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub page_reads: u64,
    pub page_writes: u64,
    pub evictions: u64,
}

struct MemPage {
    tick: u64,
    data: Arc<[u8; PAGE_SIZE]>,
}

/// Sparse page backing with a bounded LRU residency cache.
pub struct SparsePageCache {
    backing: HashMap<u64, Arc<[u8; PAGE_SIZE]>>,
    entries: HashMap<u64, MemPage>,
    lru: BTreeMap<u64, u64>,
    next_tick: u64,
    capacity_pages: usize,
    page_count: u64,
    counters: SparsePageCacheCounters,
}

impl SparsePageCache {
    pub fn new(page_count: u64, capacity_bytes: usize) -> Result<Self, StorageError> {
        page_count.checked_mul(PAGE_SIZE_U64).ok_or_else(|| {
            StorageError::Capacity("sparse page cache page count overflows u64 bytes".to_string())
        })?;
        let capacity_pages = capacity_bytes / PAGE_SIZE;
        if capacity_pages == 0 {
            return Err(StorageError::Capacity(
                "sparse page cache capacity must be at least one page".to_string(),
            ));
        }
        Ok(Self {
            backing: HashMap::new(),
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            next_tick: 0,
            capacity_pages,
            page_count,
            counters: SparsePageCacheCounters::default(),
        })
    }

    /// Returns the cumulative operation counters.
    pub fn counters(&self) -> SparsePageCacheCounters {
        self.counters
    }

    /// Loads one page, promoting a cached page to most-recently-used or reading
    /// it from the sparse backing (zero-filled when never written).
    pub fn load_page(&mut self, page_id: u64) -> Result<Arc<[u8; PAGE_SIZE]>, StorageError> {
        self.validate_page(page_id)?;
        if let Some(entry) = self.entries.get_mut(&page_id) {
            let old_tick = entry.tick;
            self.lru.remove(&old_tick);
            self.next_tick = self.next_tick.wrapping_add(1);
            let tick = self.next_tick;
            entry.tick = tick;
            let data = Arc::clone(&entry.data);
            self.lru.insert(tick, page_id);
            self.counters.cache_hits = self.counters.cache_hits.saturating_add(1);
            return Ok(data);
        }
        self.counters.cache_misses = self.counters.cache_misses.saturating_add(1);
        self.counters.page_reads = self.counters.page_reads.saturating_add(1);
        if self.entries.len() >= self.capacity_pages {
            self.evict_lru()?;
        }
        let data = match self.backing.get(&page_id) {
            Some(page) => Arc::clone(page),
            None => Arc::new([0u8; PAGE_SIZE]),
        };
        self.next_tick = self.next_tick.wrapping_add(1);
        let tick = self.next_tick;
        self.entries.insert(
            page_id,
            MemPage {
                tick,
                data: Arc::clone(&data),
            },
        );
        self.lru.insert(tick, page_id);
        Ok(data)
    }

    /// Writes one page into the sparse backing and the LRU cache.
    pub fn put_page(&mut self, page_id: u64, data: [u8; PAGE_SIZE]) -> Result<(), StorageError> {
        self.validate_page(page_id)?;
        self.put_validated(page_id, data)
    }

    /// Writes a batch of pages into sparse backing and the LRU cache.
    ///
    /// Every id is validated before any mutation; cache/eviction order and
    /// counters match repeated [`Self::put_page`] calls in input order.
    pub fn put_pages(
        &mut self,
        page_ids: &[PageId],
        pages: &[[u8; PAGE_SIZE]],
    ) -> Result<(), StorageError> {
        if page_ids.len() != pages.len() {
            return Err(StorageError::InvalidArgument(format!(
                "sparse page cache write batch has {} page ids for {} pages",
                page_ids.len(),
                pages.len()
            )));
        }
        for &page_id in page_ids {
            self.validate_page(page_id.0)?;
        }
        if page_ids.is_empty() {
            return Ok(());
        }
        self.backing.try_reserve(page_ids.len()).map_err(|_| {
            StorageError::Capacity("failed to reserve sparse page backing".to_string())
        })?;
        let entries_room = page_ids
            .len()
            .min(self.capacity_pages.saturating_sub(self.entries.len()));
        if entries_room > 0 {
            self.entries.try_reserve(entries_room).map_err(|_| {
                StorageError::Capacity("failed to reserve sparse page cache".to_string())
            })?;
        }
        for (&page_id, page) in page_ids.iter().zip(pages) {
            self.put_validated(page_id.0, *page)?;
        }
        Ok(())
    }

    fn put_validated(&mut self, page_id: u64, data: [u8; PAGE_SIZE]) -> Result<(), StorageError> {
        let stored: Arc<[u8; PAGE_SIZE]> = Arc::new(data);
        self.backing.insert(page_id, Arc::clone(&stored));
        self.counters.page_writes = self.counters.page_writes.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&page_id) {
            let old_tick = entry.tick;
            self.lru.remove(&old_tick);
            self.next_tick = self.next_tick.wrapping_add(1);
            let tick = self.next_tick;
            entry.tick = tick;
            entry.data = stored;
            self.lru.insert(tick, page_id);
            return Ok(());
        }
        if self.entries.len() >= self.capacity_pages {
            self.evict_lru()?;
        }
        self.next_tick = self.next_tick.wrapping_add(1);
        let tick = self.next_tick;
        self.entries.insert(page_id, MemPage { tick, data: stored });
        self.lru.insert(tick, page_id);
        Ok(())
    }

    fn evict_lru(&mut self) -> Result<(), StorageError> {
        let Some((&tick, &victim)) = self.lru.iter().next() else {
            return Err(StorageError::Capacity(
                "sparse page cache has no evictable page".to_string(),
            ));
        };
        self.lru.remove(&tick);
        self.entries.remove(&victim);
        self.counters.evictions = self.counters.evictions.saturating_add(1);
        Ok(())
    }

    pub(crate) fn validate_page(&self, page_id: u64) -> Result<(), StorageError> {
        if page_id >= self.page_count {
            return Err(StorageError::InvalidArgument(format!(
                "sparse page {page_id} is outside total page count {}",
                self.page_count
            )));
        }
        Ok(())
    }

    #[cfg(test)]
    fn backing_len(&self) -> usize {
        self.backing.len()
    }

    #[cfg(test)]
    fn resident_len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::SparsePageCache;
    use crate::page_file::PAGE_SIZE;

    fn page(seed: u8) -> [u8; PAGE_SIZE] {
        let mut data = [0u8; PAGE_SIZE];
        for (index, byte) in data.iter_mut().enumerate() {
            *byte = seed.wrapping_add((index % 251) as u8);
        }
        data
    }

    #[test]
    fn sparse_new_does_not_allocate_full_backing_and_allocates_only_written_pages() {
        let page_count = 1u64 << 30;
        let mut cache = SparsePageCache::new(page_count, PAGE_SIZE).expect("huge sparse cache");
        assert_eq!(cache.backing_len(), 0);
        let high = page_count - 1;
        let data_low = page(3);
        let data_high = page(99);
        cache.put_page(0, data_low).expect("put low");
        cache.put_page(high, data_high).expect("put high");
        assert_eq!(cache.backing_len(), 2);
        assert_eq!(cache.resident_len(), 1);
        assert_eq!(cache.counters().page_writes, 2);
        let loaded_high = cache.load_page(high).expect("load high");
        assert_eq!(loaded_high.as_ref(), &data_high);
        assert_eq!(cache.backing_len(), 2);
        let unwritten = cache.load_page(7).expect("load unwritten");
        assert!(unwritten.iter().all(|&byte| byte == 0));
        assert_eq!(cache.backing_len(), 2);
    }

    #[test]
    fn small_cache_evicts_lru_and_evicted_pages_remain_readable_from_backing() {
        let mut cache = SparsePageCache::new(64, 2 * PAGE_SIZE).expect("two-page cache");
        let mut expected = Vec::new();
        for id in 0..10u64 {
            let data = page(id as u8 + 7);
            cache.put_page(id, data).expect("put page");
            expected.push(data);
            assert!(cache.resident_len() <= 2, "cache stays bounded");
        }
        assert_eq!(cache.backing_len(), 10);
        assert_eq!(cache.resident_len(), 2);
        assert_eq!(cache.counters().page_writes, 10);
        assert!(cache.counters().evictions >= 8);
        let writes = cache.counters().page_writes;
        for (id, want) in expected.iter().enumerate() {
            let got = cache.load_page(id as u64).expect("reload");
            assert_eq!(got.as_ref(), want, "page {id} lost after eviction");
            assert!(cache.resident_len() <= 2);
        }
        assert!(cache.counters().cache_misses > 0);
        assert!(cache.counters().page_reads > 0);
        assert_eq!(cache.counters().page_writes, writes);
        assert_eq!(cache.backing_len(), 10);
    }

    #[test]
    fn rejects_out_of_range_pages_and_invalid_capacity() {
        assert!(SparsePageCache::new(4, PAGE_SIZE - 1).is_err());
        let mut cache = SparsePageCache::new(2, PAGE_SIZE).expect("cache");
        assert!(cache.put_page(2, page(0)).is_err());
        assert!(cache.load_page(2).is_err());
        assert_eq!(cache.backing_len(), 0);
        assert_eq!(cache.counters().page_writes, 0);
        assert_eq!(cache.counters().page_reads, 0);
    }
}
