use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use crate::error::StorageError;
use crate::page_file::{PAGE_SIZE, PageFile, PageId};

/// Snapshot of cache lookup, residency, eviction, and backing-file I/O counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PageCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resident_pages: usize,
    pub capacity_pages: usize,
    pub bytes_read: u64,
    pub bytes_written: u64,
}

#[derive(Debug)]
struct CacheEntry {
    data: Arc<[u8; PAGE_SIZE]>,
    pin_count: u32,
    last_used: u64,
}

/// Single-threaded LRU cache over a `PageFile`; wrap in `Mutex` for shared use.
#[derive(Debug)]
pub struct PageCache {
    file: PageFile,
    capacity_pages: usize,
    entries: HashMap<PageId, CacheEntry>,
    lru: BTreeMap<u64, PageId>,
    next_tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    bytes_read: u64,
    bytes_written: u64,
}

impl PageCache {
    /// Creates a cache with an exact page-aligned byte budget.
    pub fn new(file: PageFile, capacity_bytes: usize) -> Result<Self, StorageError> {
        let capacity_pages = validate_capacity(capacity_bytes)?;
        Ok(Self {
            file,
            capacity_pages,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            next_tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            bytes_read: 0,
            bytes_written: 0,
        })
    }

    /// Borrows the backing file for out-of-band I/O; direct writes bypass cache entries and stats.
    pub fn file(&self) -> &PageFile {
        &self.file
    }

    /// Returns a shared backing-file handle for concurrent positioned I/O.
    pub fn shared_file(&self) -> PageFile {
        self.file.clone()
    }

    pub fn into_file(self) -> PageFile {
        self.file
    }

    /// Reports cache residency without changing LRU order or stats.
    pub fn is_resident(&self, id: PageId) -> bool {
        self.entries.contains_key(&id)
    }

    /// Returns a resident page and promotes it to most-recently-used.
    pub fn get(&mut self, id: PageId) -> Option<Arc<[u8; PAGE_SIZE]>> {
        if let Some(data) = self.lookup_hit(id) {
            self.hits += 1;
            Some(data)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Loads a page from the backing file on a cache miss.
    pub fn load(&mut self, id: PageId) -> Result<Arc<[u8; PAGE_SIZE]>, StorageError> {
        self.file.validate_page(id)?;
        let mut no_prefetch = HashMap::new();
        self.load_prefetched(id, &mut no_prefetch)
    }

    /// Loads a batch of pages in order, returning one handle per request.
    ///
    /// Cache hits/misses, LRU promotion, evictions, and byte counters are
    /// identical to repeated [`Self::load`] calls, while pages that are missing
    /// at the start of the batch are read from the backing file in one
    /// [`PageFile::read_pages`] call. All page ids are validated before any
    /// cache state changes.
    pub fn load_many(&mut self, ids: &[PageId]) -> Result<Vec<Arc<[u8; PAGE_SIZE]>>, StorageError> {
        let mut out = Vec::with_capacity(ids.len());
        self.load_many_into(ids, &mut out)?;
        Ok(out)
    }

    /// Reusable-output variant of [`Self::load_many`].
    pub fn load_many_into(
        &mut self,
        ids: &[PageId],
        out: &mut Vec<Arc<[u8; PAGE_SIZE]>>,
    ) -> Result<(), StorageError> {
        for &id in ids {
            self.file.validate_page(id)?;
        }
        out.clear();
        out.reserve(ids.len());
        if ids.is_empty() {
            return Ok(());
        }
        let mut prefetched = self.read_missing_pages(ids)?;
        for &id in ids {
            let data = self.load_prefetched(id, &mut prefetched)?;
            out.push(data);
        }
        Ok(())
    }

    /// Writes a page through to the backing file and caches it.
    pub fn put(&mut self, id: PageId, data: [u8; PAGE_SIZE]) -> Result<(), StorageError> {
        self.put_many(std::slice::from_ref(&id), std::slice::from_ref(&data))
    }

    /// Writes a batch of pages through to the backing file and caches them.
    ///
    /// All ids and capacity preconditions are checked before any side effect;
    /// dirty pages are written to the backing file in coalesced contiguous
    /// runs. Cache insertions, LRU promotion, and evictions follow request
    /// order, matching repeated [`Self::put`] calls for distinct ids.
    /// `bytes_written` counts distinct pages actually written to the file.
    pub fn put_many(
        &mut self,
        ids: &[PageId],
        pages: &[[u8; PAGE_SIZE]],
    ) -> Result<(), StorageError> {
        if ids.len() != pages.len() {
            return Err(StorageError::InvalidArgument(format!(
                "put_many received {} page ids for {} pages",
                ids.len(),
                pages.len()
            )));
        }
        for &id in ids {
            self.file.validate_page(id)?;
        }
        if ids.is_empty() {
            return Ok(());
        }
        if self.entries.len() >= self.capacity_pages
            && !self.has_evictable_resident()
            && ids.iter().any(|id| !self.entries.contains_key(id))
        {
            return Err(all_pinned_error());
        }
        let written = self.file.write_pages_counted(ids, pages)?;
        self.bytes_written = self.bytes_written.saturating_add(
            u64::try_from(written)
                .unwrap_or(u64::MAX)
                .saturating_mul(PAGE_SIZE as u64),
        );
        for (&id, page) in ids.iter().zip(pages) {
            self.commit_insert(id, Arc::new(*page))?;
        }
        Ok(())
    }

    /// Preloads pages in order, returning how many were newly cached.
    ///
    /// Missing pages are batch-read through [`PageFile::read_pages`] while
    /// preserving the exact hit/miss/eviction/LRU ordering of repeated
    /// [`Self::load`] calls.
    pub fn prefetch(&mut self, ids: &[PageId]) -> Result<usize, StorageError> {
        for &id in ids {
            self.file.validate_page(id)?;
        }
        if ids.is_empty() {
            return Ok(0);
        }
        let mut prefetched = self.read_missing_pages(ids)?;
        let mut loaded = 0;
        for &id in ids {
            let was_resident = self.entries.contains_key(&id);
            let _ = self.load_prefetched(id, &mut prefetched)?;
            if !was_resident {
                loaded += 1;
            }
        }
        Ok(loaded)
    }

    /// Inserts already-read pages into the cache without touching the backing file.
    ///
    /// Pages are processed in input order with normal LRU eviction. Resident
    /// entries are left untouched (a prefetched snapshot never replaces newer
    /// cached bytes) and repeated ids are ignored after the first insertion.
    /// All ids are validated before any cache mutation; hits, misses, and byte
    /// counters are unchanged because the caller performed the I/O. Returns the
    /// number of pages newly inserted.
    pub fn ingest_prefetched(
        &mut self,
        pages: &[(PageId, Arc<[u8; PAGE_SIZE]>)],
    ) -> Result<usize, StorageError> {
        for &(id, _) in pages {
            self.file.validate_page(id)?;
        }
        if pages.is_empty() {
            return Ok(0);
        }
        let needs_new = pages.iter().any(|(id, _)| !self.entries.contains_key(id));
        if needs_new && self.entries.len() >= self.capacity_pages && !self.has_evictable_resident()
        {
            return Err(all_pinned_error());
        }
        let mut inserted = 0usize;
        for (id, data) in pages {
            let id = *id;
            if self.entries.contains_key(&id) {
                continue;
            }
            self.commit_insert(id, Arc::clone(data))?;
            inserted += 1;
        }
        Ok(inserted)
    }

    /// Collects missing pages that are not resident at the start of a batch and
    /// reads them in one call. A page resident at the start that is evicted
    /// before its turn falls back to a single-page read, preserving sequential
    /// semantics.
    fn read_missing_pages(
        &self,
        ids: &[PageId],
    ) -> Result<HashMap<PageId, Arc<[u8; PAGE_SIZE]>>, StorageError> {
        let mut missing = Vec::new();
        if ids.windows(2).all(|pair| pair[0].0 < pair[1].0) {
            for &id in ids {
                if !self.entries.contains_key(&id) {
                    missing.push(id);
                }
            }
        } else {
            let mut seen = HashSet::with_capacity(ids.len());
            for &id in ids {
                if !self.entries.contains_key(&id) && seen.insert(id) {
                    missing.push(id);
                }
            }
        }
        if missing.is_empty() {
            return Ok(HashMap::new());
        }
        let pages = self.file.read_pages(&missing)?;
        let mut prefetched = HashMap::with_capacity(missing.len());
        for (id, page) in missing.into_iter().zip(pages) {
            prefetched.insert(id, Arc::new(page));
        }
        Ok(prefetched)
    }

    fn load_prefetched(
        &mut self,
        id: PageId,
        prefetched: &mut HashMap<PageId, Arc<[u8; PAGE_SIZE]>>,
    ) -> Result<Arc<[u8; PAGE_SIZE]>, StorageError> {
        if let Some(data) = self.lookup_hit(id) {
            self.hits += 1;
            return Ok(data);
        }
        self.misses += 1;
        self.ensure_insert_room(id)?;
        let data = match prefetched.get(&id) {
            Some(data) => Arc::clone(data),
            None => {
                let mut page = [0u8; PAGE_SIZE];
                self.file.read_page(id, &mut page)?;
                Arc::new(page)
            }
        };
        self.bytes_read += PAGE_SIZE as u64;
        let result = Arc::clone(&data);
        self.commit_insert(id, data)?;
        Ok(result)
    }

    /// Returns and removes a resident page; explicit removal ignores pins.
    pub fn remove(&mut self, id: PageId) -> Option<Arc<[u8; PAGE_SIZE]>> {
        let entry = self.entries.remove(&id)?;
        self.lru.remove(&entry.last_used);
        Some(entry.data)
    }

    /// Pins a resident page against eviction; returns false if it is not resident.
    pub fn pin(&mut self, id: PageId) -> bool {
        let Some(entry) = self.entries.get_mut(&id) else {
            return false;
        };
        entry.pin_count = entry.pin_count.saturating_add(1);
        true
    }

    /// Releases one pin from a resident page; returns false if none was held.
    pub fn unpin(&mut self, id: PageId) -> bool {
        let Some(entry) = self.entries.get_mut(&id) else {
            return false;
        };
        if entry.pin_count == 0 {
            return false;
        }
        entry.pin_count -= 1;
        true
    }

    pub fn pin_count(&self, id: PageId) -> u32 {
        self.entries.get(&id).map_or(0, |entry| entry.pin_count)
    }

    pub fn stats(&self) -> PageCacheStats {
        PageCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            resident_pages: self.entries.len(),
            capacity_pages: self.capacity_pages,
            bytes_read: self.bytes_read,
            bytes_written: self.bytes_written,
        }
    }

    fn lookup_hit(&mut self, id: PageId) -> Option<Arc<[u8; PAGE_SIZE]>> {
        let tick = self.next_tick.wrapping_add(1);
        let (old_tick, data) = {
            let entry = self.entries.get_mut(&id)?;
            let old_tick = entry.last_used;
            entry.last_used = tick;
            (old_tick, Arc::clone(&entry.data))
        };
        self.next_tick = tick;
        self.lru.remove(&old_tick);
        self.lru.insert(tick, id);
        Some(data)
    }

    fn next_tick(&mut self) -> u64 {
        self.next_tick = self.next_tick.wrapping_add(1);
        self.next_tick
    }

    fn ensure_insert_room(&self, id: PageId) -> Result<(), StorageError> {
        let has_room = self.entries.contains_key(&id)
            || self.entries.len() < self.capacity_pages
            || self.has_evictable_resident();
        if has_room {
            Ok(())
        } else {
            Err(all_pinned_error())
        }
    }

    fn has_evictable_resident(&self) -> bool {
        self.lru.values().any(|id| {
            self.entries
                .get(id)
                .is_some_and(|entry| entry.pin_count == 0)
        })
    }

    fn commit_insert(
        &mut self,
        id: PageId,
        data: Arc<[u8; PAGE_SIZE]>,
    ) -> Result<(), StorageError> {
        if let Some(previous) = self.entries.remove(&id) {
            self.lru.remove(&previous.last_used);
            let tick = self.next_tick();
            self.entries.insert(
                id,
                CacheEntry {
                    data,
                    pin_count: previous.pin_count,
                    last_used: tick,
                },
            );
            self.lru.insert(tick, id);
            return Ok(());
        }
        while self.entries.len() >= self.capacity_pages {
            self.evict_lru_unpinned()?;
        }
        let tick = self.next_tick();
        self.entries.insert(
            id,
            CacheEntry {
                data,
                pin_count: 0,
                last_used: tick,
            },
        );
        self.lru.insert(tick, id);
        Ok(())
    }

    fn evict_lru_unpinned(&mut self) -> Result<(), StorageError> {
        let victim = self
            .lru
            .values()
            .copied()
            .find(|id| {
                self.entries
                    .get(id)
                    .is_some_and(|entry| entry.pin_count == 0)
            })
            .ok_or_else(all_pinned_error)?;
        if let Some(entry) = self.entries.remove(&victim) {
            self.lru.remove(&entry.last_used);
            self.evictions += 1;
        }
        Ok(())
    }
}

fn validate_capacity(capacity_bytes: usize) -> Result<usize, StorageError> {
    if capacity_bytes < PAGE_SIZE {
        return Err(StorageError::Capacity(format!(
            "cache capacity {capacity_bytes} is below one page ({PAGE_SIZE} bytes)"
        )));
    }
    if !capacity_bytes.is_multiple_of(PAGE_SIZE) {
        return Err(StorageError::Capacity(format!(
            "cache capacity {capacity_bytes} is not a multiple of page size {PAGE_SIZE}"
        )));
    }
    Ok(capacity_bytes / PAGE_SIZE)
}

fn all_pinned_error() -> StorageError {
    StorageError::Capacity(String::from("all resident pages are pinned"))
}
