mod common;

use std::sync::Arc;

use common::{TempPath, page};
use kestrel_storage::{
    AsyncPageIoEngine, PAGE_SIZE, PageCache, PageFile, PageId, PageIoCompletion, StorageError,
};

fn new_cache(temp: &TempPath, file_pages: u64, capacity_pages: usize) -> PageCache {
    let file = PageFile::create(temp.path(), file_pages).expect("create page file");
    PageCache::new(file, capacity_pages * PAGE_SIZE).expect("create page cache")
}

#[test]
fn cache_tracks_hits_misses_writes_and_removal() {
    let temp = TempPath::new("cache-stats");
    let mut cache = new_cache(&temp, 2, 2);
    let data = page(0xA0);

    assert!(cache.get(PageId(0)).is_none());
    assert_eq!(cache.stats().misses, 1);
    cache.put(PageId(0), data).expect("put page");
    let stats = cache.stats();
    assert_eq!(stats.resident_pages, 1);
    assert_eq!(stats.resident_pages * PAGE_SIZE, PAGE_SIZE);
    assert_eq!(stats.capacity_pages, 2);
    assert_eq!(stats.bytes_written, PAGE_SIZE as u64);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, 1);
    let mut persisted = [0u8; PAGE_SIZE];
    cache
        .file()
        .read_page(PageId(0), &mut persisted)
        .expect("read backing page");
    assert_eq!(persisted, data);

    let cached = cache.get(PageId(0)).expect("hit cached page");
    assert_eq!(&*cached, &data);
    let loaded = cache.load(PageId(0)).expect("load cached page");
    assert_eq!(&*loaded, &data);
    let stats = cache.stats();
    assert_eq!(stats.hits, 2);
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.bytes_read, 0);

    let removed = cache.remove(PageId(0)).expect("remove cached page");
    assert_eq!(&*removed, &data);
    assert!(cache.remove(PageId(0)).is_none());
    assert_eq!(cache.stats().resident_pages, 0);
    assert!(cache.get(PageId(0)).is_none());
    assert_eq!(cache.stats().misses, 2);
    assert_eq!(cache.stats().evictions, 0);
}

#[test]
fn cache_reloads_evicted_pages_from_backing_file() {
    let temp = TempPath::new("cache-reload");
    let first = page(0x01);
    let second = page(0x02);
    let third = page(0x03);
    {
        let mut cache = new_cache(&temp, 4, 2);
        cache.put(PageId(0), first).expect("put first page");
        cache.put(PageId(1), second).expect("put second page");
        let hit = cache.get(PageId(0)).expect("touch first page");
        assert_eq!(&*hit, &first);
        cache.put(PageId(2), third).expect("put third page");
        assert!(cache.get(PageId(1)).is_none());

        let evicted = cache.load(PageId(1)).expect("reload evicted page");
        assert_eq!(&*evicted, &second);
        assert!(cache.get(PageId(0)).is_none());
        assert_eq!(
            &*cache.get(PageId(2)).expect("second page resident"),
            &third
        );
        assert_eq!(
            &*cache.get(PageId(1)).expect("reloaded page resident"),
            &second
        );
        let stats = cache.stats();
        assert_eq!(stats.hits, 3);
        assert_eq!(stats.misses, 3);
        assert_eq!(stats.evictions, 2);
        assert_eq!(stats.resident_pages, 2);
        assert_eq!(stats.capacity_pages, 2);
        assert_eq!(stats.bytes_read, PAGE_SIZE as u64);
        assert_eq!(stats.bytes_written, 3 * PAGE_SIZE as u64);
    }

    let reopened = PageFile::open(temp.path()).expect("reopen backing file");
    let pages = reopened
        .read_pages(&[PageId(0), PageId(1), PageId(2)])
        .expect("read persisted pages");
    assert_eq!(pages[0], first);
    assert_eq!(pages[1], second);
    assert_eq!(pages[2], third);
}

#[test]
fn cache_eviction_skips_pinned_pages_and_fails_when_all_pinned() {
    let temp = TempPath::new("cache-pins");
    let mut cache = new_cache(&temp, 5, 2);
    cache.put(PageId(0), page(0x00)).expect("put page zero");
    cache.put(PageId(1), page(0x01)).expect("put page one");
    assert!(cache.pin(PageId(0)));
    assert!(cache.pin(PageId(0)));
    assert_eq!(cache.pin_count(PageId(0)), 2);
    assert!(!cache.pin(PageId(9)));
    assert_eq!(cache.pin_count(PageId(9)), 0);

    cache
        .put(PageId(2), page(0x02))
        .expect("evict unpinned page");
    assert!(cache.get(PageId(1)).is_none());
    assert!(cache.get(PageId(0)).is_some());
    assert_eq!(cache.pin_count(PageId(0)), 2);
    assert_eq!(cache.stats().evictions, 1);

    assert!(cache.pin(PageId(2)));
    let updated = page(0x10);
    cache
        .put(PageId(0), updated)
        .expect("update pinned resident page");
    let updated_cached = cache.get(PageId(0)).expect("updated page resident");
    assert_eq!(&*updated_cached, &updated);
    assert_eq!(cache.pin_count(PageId(0)), 2);
    let bytes_written_before = cache.stats().bytes_written;
    assert_eq!(bytes_written_before, 4 * PAGE_SIZE as u64);

    let saved_third = page(0x03);
    cache
        .file()
        .write_page(PageId(3), &saved_third)
        .expect("write sentinel third page");
    let error = cache
        .put(PageId(3), page(0x33))
        .expect_err("all pages pinned");
    assert!(matches!(error, StorageError::Capacity(_)));
    assert_eq!(cache.stats().evictions, 1);
    assert_eq!(cache.stats().resident_pages, 2);
    assert_eq!(cache.stats().bytes_written, bytes_written_before);
    assert!(cache.get(PageId(3)).is_none());
    let mut persisted_third = [0u8; PAGE_SIZE];
    cache
        .file()
        .read_page(PageId(3), &mut persisted_third)
        .expect("read sentinel third page");
    assert_eq!(persisted_third, saved_third);

    assert!(cache.unpin(PageId(0)));
    assert!(cache.unpin(PageId(0)));
    assert!(!cache.unpin(PageId(0)));
    assert!(!cache.unpin(PageId(1)));
    cache
        .put(PageId(3), page(0x33))
        .expect("evict unpinned page");
    assert!(cache.get(PageId(0)).is_none());
    assert!(cache.get(PageId(2)).is_some());
    assert!(cache.get(PageId(3)).is_some());
    assert_eq!(cache.pin_count(PageId(2)), 1);
    assert!(cache.remove(PageId(2)).is_some());
    assert_eq!(cache.pin_count(PageId(2)), 0);
    assert_eq!(cache.stats().evictions, 2);
    assert_eq!(cache.stats().resident_pages, 1);
}

#[test]
fn cache_prefetch_loads_missing_pages_in_order() {
    let temp = TempPath::new("cache-prefetch");
    let mut cache = new_cache(&temp, 4, 2);
    cache
        .file()
        .write_page(PageId(0), &page(0x20))
        .expect("seed page zero");
    cache
        .file()
        .write_page(PageId(1), &page(0x21))
        .expect("seed page one");
    cache
        .file()
        .write_page(PageId(2), &page(0x22))
        .expect("seed page two");
    cache
        .file()
        .write_page(PageId(3), &page(0x23))
        .expect("seed page three");

    let loaded = cache
        .prefetch(&[PageId(0), PageId(1)])
        .expect("prefetch first pages");
    assert_eq!(loaded, 2);
    assert_eq!(cache.stats().resident_pages, 2);
    assert_eq!(cache.stats().misses, 2);
    assert_eq!(cache.stats().bytes_read, 2 * PAGE_SIZE as u64);

    let loaded = cache
        .prefetch(&[PageId(0), PageId(1)])
        .expect("prefetch resident pages");
    assert_eq!(loaded, 0);
    assert_eq!(cache.stats().hits, 2);

    let loaded = cache
        .prefetch(&[PageId(2), PageId(3)])
        .expect("prefetch replacement pages");
    assert_eq!(loaded, 2);
    assert_eq!(cache.stats().evictions, 2);
    assert_eq!(cache.stats().resident_pages, 2);
    assert_eq!(cache.stats().bytes_read, 4 * PAGE_SIZE as u64);
    assert!(cache.get(PageId(0)).is_none());
    assert!(cache.get(PageId(1)).is_none());
    assert_eq!(
        &*cache.get(PageId(2)).expect("page two resident"),
        &page(0x22)
    );
    assert_eq!(
        &*cache.get(PageId(3)).expect("page three resident"),
        &page(0x23)
    );

    let hits_before = cache.stats().hits;
    let misses_before = cache.stats().misses;
    let bytes_before = cache.stats().bytes_read;
    let error = cache
        .prefetch(&[PageId(0), PageId(9)])
        .expect_err("invalid prefetch id");
    assert_eq!(error, StorageError::PageNotFound(9));
    assert_eq!(cache.stats().hits, hits_before);
    assert_eq!(cache.stats().misses, misses_before);
    assert_eq!(cache.stats().bytes_read, bytes_before);
    assert!(cache.get(PageId(0)).is_none());
}

#[test]
fn cache_validates_capacity_and_accepts_large_lazy_budgets() {
    let temp = TempPath::new("cache-capacity");
    for capacity in [0, PAGE_SIZE - 1, PAGE_SIZE + 1, usize::MAX] {
        let file = PageFile::create(temp.path(), 1).expect("create page file");
        let error = PageCache::new(file, capacity).expect_err("invalid capacity must fail");
        assert!(matches!(error, StorageError::Capacity(_)));
    }

    let file = PageFile::create(temp.path(), 2).expect("create page file");
    let mut cache = PageCache::new(file, PAGE_SIZE).expect("minimum capacity");
    assert_eq!(cache.stats().capacity_pages, 1);
    cache.put(PageId(0), page(0x01)).expect("put page zero");
    cache.put(PageId(1), page(0x02)).expect("put page one");
    assert_eq!(cache.stats().evictions, 1);
    assert!(cache.get(PageId(0)).is_none());
    assert!(cache.get(PageId(1)).is_some());
    assert_eq!(cache.into_file().page_count(), 2);

    let large_capacity = (usize::MAX / PAGE_SIZE) * PAGE_SIZE;
    let file = PageFile::create(temp.path(), 1).expect("create page file");
    let mut large = PageCache::new(file, large_capacity).expect("large aligned capacity");
    assert_eq!(large.stats().capacity_pages, large_capacity / PAGE_SIZE);
    assert_eq!(large.stats().resident_pages, 0);
    large
        .put(PageId(0), page(0x03))
        .expect("put into large cache");
    assert_eq!(large.stats().resident_pages, 1);
}

#[test]
fn cache_rejects_out_of_range_page_ids_without_side_effects() {
    let temp = TempPath::new("cache-bounds");
    let mut cache = new_cache(&temp, 1, 1);

    let error = cache
        .put(PageId(1), page(0x01))
        .expect_err("put out of range");
    assert_eq!(error, StorageError::PageNotFound(1));
    let error = cache.load(PageId(1)).expect_err("load out of range");
    assert_eq!(error, StorageError::PageNotFound(1));
    assert!(cache.get(PageId(1)).is_none());
    assert!(!cache.pin(PageId(1)));
    assert_eq!(cache.pin_count(PageId(1)), 0);
    assert!(cache.remove(PageId(1)).is_none());

    let stats = cache.stats();
    assert_eq!(stats.resident_pages, 0);
    assert_eq!(stats.bytes_read, 0);
    assert_eq!(stats.bytes_written, 0);
    assert_eq!(stats.evictions, 0);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, 1);
}

#[test]
fn load_many_matches_repeated_load_stats_and_order() {
    let temp_seq = TempPath::new("load-many-seq");
    let temp_batch = TempPath::new("load-many-batch");
    let seed = [page(0x31), page(0x32), page(0x33)];
    let ids = [
        PageId(0),
        PageId(1),
        PageId(2),
        PageId(0),
        PageId(2),
        PageId(1),
        PageId(0),
    ];

    let mut sequential = new_cache(&temp_seq, 3, 2);
    sequential
        .file()
        .write_pages(&[PageId(0), PageId(1), PageId(2)], &seed)
        .expect("seed sequential file");
    let mut expected = Vec::new();
    for &id in &ids {
        expected.push(sequential.load(id).expect("sequential load"));
    }

    let mut batch = new_cache(&temp_batch, 3, 2);
    batch
        .file()
        .write_pages(&[PageId(0), PageId(1), PageId(2)], &seed)
        .expect("seed batch file");
    let loaded = batch.load_many(&ids).expect("batch load");
    assert_eq!(loaded.len(), ids.len());
    for (actual, wanted) in loaded.iter().zip(expected.iter()) {
        assert_eq!(actual.as_ref(), wanted.as_ref());
    }
    assert_eq!(batch.stats(), sequential.stats());

    let mut out = Vec::new();
    batch
        .load_many_into(&[PageId(1), PageId(2)], &mut out)
        .expect("reusable load_many_into");
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].as_ref(), &seed[1]);
    assert_eq!(out[1].as_ref(), &seed[2]);
    assert_eq!(
        batch.stats().bytes_read,
        sequential.stats().bytes_read + PAGE_SIZE as u64,
        "two cache misses in the reusable batch call"
    );

    let before = batch.stats();
    let error = batch
        .load_many(&[PageId(0), PageId(9)])
        .expect_err("invalid id must fail before loading");
    assert_eq!(error, StorageError::PageNotFound(9));
    assert_eq!(batch.stats(), before);
}

#[test]
fn put_many_matches_repeated_put_stats_and_eviction_order() {
    let temp_seq = TempPath::new("put-many-seq");
    let temp_batch = TempPath::new("put-many-batch");
    let ids = [PageId(2), PageId(0), PageId(3), PageId(1)];
    let pages = [page(0x52), page(0x50), page(0x53), page(0x51)];

    let mut sequential = new_cache(&temp_seq, 5, 2);
    for (&id, &data) in ids.iter().zip(pages.iter()) {
        sequential.put(id, data).expect("sequential put");
    }
    let sequential_stats = sequential.stats();

    let mut batch = new_cache(&temp_batch, 5, 2);
    batch.put_many(&ids, &pages).expect("batch put");
    assert_eq!(batch.stats(), sequential_stats);
    assert_eq!(batch.stats().evictions, 2);
    assert_eq!(
        batch.stats().bytes_written,
        4 * PAGE_SIZE as u64,
        "one write per distinct page"
    );

    let all = [PageId(0), PageId(1), PageId(2), PageId(3), PageId(4)];
    let stored_batch = batch.file().read_pages(&all).expect("read batch pages");
    let stored_seq = sequential
        .file()
        .read_pages(&all)
        .expect("read sequential pages");
    for (stored, wanted) in stored_batch
        .iter()
        .take(4)
        .zip([pages[1], pages[3], pages[0], pages[2]])
    {
        assert_eq!(stored, &wanted);
    }
    assert_eq!(stored_batch, stored_seq);

    let batch_resident = batch.get(PageId(3)).expect("page three resident");
    assert_eq!(&*batch_resident, &pages[2]);
    let seq_resident = sequential.get(PageId(3)).expect("page three resident");
    assert_eq!(&*batch_resident, &*seq_resident);
    assert_eq!(batch.stats(), sequential.stats());
}

#[test]
fn put_many_last_duplicate_wins_and_validates_before_writing() {
    let temp = TempPath::new("put-many-dup");
    let mut cache = new_cache(&temp, 4, 2);
    let first = page(0x20);
    let zero = page(0x30);
    let last = page(0x21);
    cache
        .put_many(&[PageId(2), PageId(0), PageId(2)], &[first, zero, last])
        .expect("duplicate put batch");
    assert_eq!(
        cache.stats().bytes_written,
        2 * PAGE_SIZE as u64,
        "duplicate page written once to the backing file"
    );
    let mut readback = [0u8; PAGE_SIZE];
    cache
        .file()
        .read_page(PageId(2), &mut readback)
        .expect("read page two");
    assert_eq!(readback, last);
    cache
        .file()
        .read_page(PageId(0), &mut readback)
        .expect("read page zero");
    assert_eq!(readback, zero);
    assert_eq!(&*cache.get(PageId(2)).expect("page two cached"), &last);
    assert_eq!(&*cache.get(PageId(0)).expect("page zero cached"), &zero);

    let before = cache.stats();
    let error = cache
        .put_many(&[PageId(1), PageId(9)], &[page(0x41), page(0x42)])
        .expect_err("invalid id must fail before writing");
    assert_eq!(error, StorageError::PageNotFound(9));
    assert_eq!(cache.stats(), before);
    cache
        .file()
        .read_page(PageId(1), &mut readback)
        .expect("read untouched page");
    assert_eq!(readback, [0u8; PAGE_SIZE]);
}

#[test]
fn put_many_preflights_pinned_capacity_before_writing() {
    let temp = TempPath::new("put-many-pinned");
    let mut cache = new_cache(&temp, 4, 2);
    let old_zero = page(0x10);
    let old_one = page(0x11);
    let updated_zero = page(0x20);
    let new_two = page(0x22);
    cache.put(PageId(0), old_zero).expect("put page zero");
    cache.put(PageId(1), old_one).expect("put page one");
    assert!(cache.pin(PageId(0)));
    assert!(cache.pin(PageId(1)));
    let before = cache.stats();
    let error = cache
        .put_many(&[PageId(0), PageId(2)], &[updated_zero, new_two])
        .expect_err("new page with all resident pages pinned must fail");
    assert!(matches!(error, StorageError::Capacity(_)));
    assert_eq!(cache.stats(), before);
    assert_eq!(cache.pin_count(PageId(0)), 1);
    let mut readback = [0u8; PAGE_SIZE];
    cache
        .file()
        .read_page(PageId(0), &mut readback)
        .expect("read page zero");
    assert_eq!(readback, old_zero);
    cache
        .file()
        .read_page(PageId(2), &mut readback)
        .expect("read page two");
    assert_eq!(readback, [0u8; PAGE_SIZE]);

    cache
        .put_many(&[PageId(0), PageId(1)], &[updated_zero, old_one])
        .expect("updating resident pinned pages must succeed");
    assert_eq!(cache.pin_count(PageId(0)), 1);
    assert_eq!(cache.pin_count(PageId(1)), 1);
    cache
        .file()
        .read_page(PageId(0), &mut readback)
        .expect("read updated page zero");
    assert_eq!(readback, updated_zero);
}

#[test]
fn load_many_sorted_unique_matches_repeated_load() {
    let temp = TempPath::new("load-many-sorted");
    let mut cache = new_cache(&temp, 4, 3);
    let seed = [page(0x71), page(0x72), page(0x73)];
    cache
        .file()
        .write_pages(&[PageId(0), PageId(1), PageId(2)], &seed)
        .expect("seed sorted cache");
    let loaded = cache
        .load_many(&[PageId(0), PageId(1), PageId(2)])
        .expect("sorted unique load_many");
    assert_eq!(loaded.len(), 3);
    for (actual, wanted) in loaded.iter().zip(seed.iter()) {
        assert_eq!(actual.as_ref(), wanted);
    }
    let stats = cache.stats();
    assert_eq!(stats.misses, 3);
    assert_eq!(stats.bytes_read, 3 * PAGE_SIZE as u64);
    assert_eq!(stats.resident_pages, 3);
    assert_eq!(stats.evictions, 0);
}

#[test]
fn shared_file_handle_feeds_async_engine_and_cache() {
    let temp = TempPath::new("shared-file-handle");
    let mut cache = new_cache(&temp, 2, 2);
    let data = page(0x5C);
    cache.put(PageId(0), data).expect("put through cache");

    let shared = cache.shared_file();
    let engine = AsyncPageIoEngine::new(shared.clone(), 2).expect("async engine over shared file");
    let completions = engine
        .prefetch(&[PageId(0)])
        .expect("prefetch shared page")
        .wait()
        .expect("wait prefetch");
    assert_eq!(
        completions,
        vec![PageIoCompletion::Read {
            page: PageId(0),
            data: Arc::new(data),
        }]
    );

    let updated = page(0x6D);
    shared
        .write_page(PageId(1), &updated)
        .expect("write through shared handle");
    let loaded = cache.load(PageId(1)).expect("cache loads shared write");
    assert_eq!(&*loaded, &updated);
}

#[test]
fn ingest_prefetched_serves_reads_without_backing_io_and_preserves_eviction_order() {
    let temp = TempPath::new("ingest-prefetched");
    let mut cache = new_cache(&temp, 4, 2);
    assert_eq!(cache.ingest_prefetched(&[]).expect("empty ingest"), 0);

    let first = page(0xA1);
    let second = page(0xA2);
    assert_eq!(
        cache
            .ingest_prefetched(&[(PageId(0), Arc::new(first)), (PageId(1), Arc::new(second)),])
            .expect("ingest two pages"),
        2
    );
    let stats = cache.stats();
    assert_eq!(stats.resident_pages, 2);
    assert_eq!(stats.bytes_read, 0);
    assert_eq!(stats.bytes_written, 0);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, 0);
    assert_eq!(stats.evictions, 0);
    let mut persisted = [0u8; PAGE_SIZE];
    cache
        .file()
        .read_page(PageId(0), &mut persisted)
        .expect("read backing page");
    assert_eq!(
        persisted, [0u8; PAGE_SIZE],
        "ingestion must not write the backing file"
    );
    assert!(cache.is_resident(PageId(0)));
    let loaded = cache.load(PageId(0)).expect("hit ingested page");
    assert_eq!(&*loaded, &first);
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(cache.stats().misses, 0);
    assert_eq!(cache.stats().bytes_read, 0);

    assert!(cache.is_resident(PageId(0)));
    assert!(cache.is_resident(PageId(1)));
    let third = page(0xA3);
    assert_eq!(
        cache
            .ingest_prefetched(&[(PageId(2), Arc::new(third))])
            .expect("evict lru"),
        1
    );
    assert!(!cache.is_resident(PageId(1)), "LRU page evicted");
    assert!(cache.is_resident(PageId(0)));
    assert!(cache.is_resident(PageId(2)));
    assert_eq!(cache.stats().evictions, 1);

    let newer = page(0xB0);
    cache.put(PageId(0), newer).expect("write newer resident");
    let stale = page(0xB1);
    assert_eq!(
        cache
            .ingest_prefetched(&[(PageId(0), Arc::new(stale))])
            .expect("skip resident"),
        0
    );
    assert_eq!(&*cache.get(PageId(0)).expect("resident unchanged"), &newer);
}

#[test]
fn ingest_prefetched_validates_before_mutation_and_handles_duplicates_and_pins() {
    let temp = TempPath::new("ingest-prefetch-edges");
    let mut cache = new_cache(&temp, 3, 1);
    let data = page(0x10);
    let error = cache
        .ingest_prefetched(&[(PageId(0), Arc::new(data)), (PageId(3), Arc::new(data))])
        .expect_err("out-of-range id");
    assert_eq!(error, StorageError::PageNotFound(3));
    assert_eq!(cache.stats().resident_pages, 0);

    let first = page(0x21);
    let second = page(0x22);
    assert_eq!(
        cache
            .ingest_prefetched(&[(PageId(0), Arc::new(first)), (PageId(0), Arc::new(second)),])
            .expect("duplicate id first wins"),
        1
    );
    assert_eq!(&*cache.get(PageId(0)).expect("resident"), &first);

    assert!(cache.pin(PageId(0)));
    let other = page(0x31);
    let error = cache
        .ingest_prefetched(&[(PageId(1), Arc::new(other))])
        .expect_err("all pinned capacity must fail");
    assert!(matches!(error, StorageError::Capacity(_)));
    assert!(!cache.is_resident(PageId(1)));
    assert_eq!(cache.pin_count(PageId(0)), 1);
    assert!(cache.unpin(PageId(0)));
    assert_eq!(
        cache
            .ingest_prefetched(&[(PageId(1), Arc::new(other))])
            .expect("room after unpin"),
        1
    );
    assert!(cache.is_resident(PageId(1)));
}

#[test]
fn ingest_prefetched_batch_larger_than_capacity_keeps_latest_pages() {
    let temp = TempPath::new("ingest-prefetch-overflow-batch");
    let mut cache = new_cache(&temp, 4, 2);
    let pages = [
        (PageId(0), Arc::new(page(0x41))),
        (PageId(1), Arc::new(page(0x42))),
        (PageId(2), Arc::new(page(0x43))),
    ];
    assert_eq!(
        cache
            .ingest_prefetched(&pages)
            .expect("ingest more pages than capacity"),
        3
    );
    assert_eq!(cache.stats().resident_pages, 2);
    assert_eq!(cache.stats().evictions, 1);
    assert!(!cache.is_resident(PageId(0)));
    assert!(cache.is_resident(PageId(1)));
    assert!(cache.is_resident(PageId(2)));
}
