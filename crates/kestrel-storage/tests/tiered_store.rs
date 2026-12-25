mod common;

use common::{TempPath, page};
use kestrel_storage::{PAGE_SIZE, PageId, StorageError, TieredPageCounters, TieredPageStore};

#[test]
fn memory_store_roundtrips_sparse_pages_and_reports_counters() {
    assert!(matches!(
        TieredPageStore::new_memory(4, PAGE_SIZE - 1),
        Err(StorageError::Capacity(_))
    ));
    let total_pages = 1u64 << 20;
    let mut store = TieredPageStore::new_memory(total_pages, 2 * PAGE_SIZE).expect("memory store");
    assert!(!store.supports_prefetch());
    assert_eq!(store.counters(), TieredPageCounters::default());
    store
        .prefetch_pages(&[PageId(0)])
        .expect("memory prefetch no-op");
    store.discard_prefetches();
    assert_eq!(store.counters(), TieredPageCounters::default());

    let high = total_pages - 1;
    let low = page(0x11);
    let high_page = page(0x22);
    let third = page(0x33);
    store
        .put_pages(
            &[PageId(0), PageId(high), PageId(7)],
            &[low, high_page, third],
        )
        .expect("put sparse pages");
    let counters = store.counters();
    assert_eq!(counters.page_writes, 3);
    assert_eq!(counters.evictions, 1, "two-page cache evicts oldest page");
    assert_eq!(counters.cache_hits, 0);
    assert_eq!(counters.cache_misses, 0);
    assert_eq!(counters.page_reads, 0);

    let mut out = vec![std::sync::Arc::new([0u8; PAGE_SIZE])];
    store
        .load_pages(&[PageId(7), PageId(high)], &mut out)
        .expect("load resident sparse pages");
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].as_ref(), &third);
    assert_eq!(out[1].as_ref(), &high_page);
    let counters = store.counters();
    assert_eq!(counters.cache_hits, 2);
    assert_eq!(counters.cache_misses, 0);

    store
        .load_pages(&[PageId(0)], &mut out)
        .expect("load evicted sparse page");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].as_ref(), &low);
    let counters = store.counters();
    assert_eq!(counters.cache_hits, 2);
    assert_eq!(counters.cache_misses, 1);
    assert_eq!(counters.page_reads, 1);
    assert_eq!(counters.evictions, 2);

    let before = store.counters();
    let error = store
        .put_pages(&[PageId(total_pages)], &[page(0x44)])
        .expect_err("out-of-range put");
    assert!(matches!(error, StorageError::InvalidArgument(_)));
    assert_eq!(store.counters(), before);
    let error = store
        .load_pages(&[PageId(total_pages)], &mut out)
        .expect_err("out-of-range load");
    assert!(matches!(error, StorageError::InvalidArgument(_)));
    assert_eq!(store.counters(), before);
    assert_eq!(out.len(), 1, "invalid load leaves output untouched");
    let error = store
        .prefetch_pages(&[PageId(total_pages)])
        .expect_err("out-of-range prefetch");
    assert!(matches!(error, StorageError::InvalidArgument(_)));
    assert_eq!(store.counters(), before);
}

#[test]
fn file_store_roundtrips_pages_and_reports_counters() {
    let temp = TempPath::new("tiered-file");
    assert!(matches!(
        TieredPageStore::new_file(temp.path(), 4, PAGE_SIZE - 1),
        Err(StorageError::Capacity(_))
    ));
    let mut store = TieredPageStore::new_file(temp.path(), 4, 2 * PAGE_SIZE).expect("file store");
    assert!(store.supports_prefetch());
    assert_eq!(store.counters(), TieredPageCounters::default());

    let pages = [page(1), page(2), page(3), page(4)];
    let ids = [PageId(0), PageId(1), PageId(2), PageId(3)];
    store.put_pages(&ids, &pages).expect("put pages");
    let counters = store.counters();
    assert_eq!(counters.page_writes, 4);
    assert_eq!(counters.evictions, 2);
    assert_eq!(counters.page_reads, 0);
    assert_eq!(counters.cache_hits, 0);
    assert_eq!(counters.cache_misses, 0);

    let mut out = Vec::new();
    store.load_pages(&ids, &mut out).expect("load pages");
    assert_eq!(out.len(), 4);
    for (got, want) in out.iter().zip(&pages) {
        assert_eq!(got.as_ref(), want);
    }
    let counters = store.counters();
    assert_eq!(counters.cache_hits, 0);
    assert_eq!(counters.cache_misses, 4);
    assert_eq!(counters.page_reads, 4);
    assert_eq!(counters.evictions, 6);
    assert_eq!(counters.page_writes, 4);

    let before = counters;
    let error = store
        .put_pages(&[PageId(4)], &[page(5)])
        .expect_err("out-of-range put");
    assert_eq!(error, StorageError::PageNotFound(4));
    assert_eq!(store.counters(), before);
    let error = store
        .load_pages(&[PageId(4)], &mut out)
        .expect_err("out-of-range load");
    assert_eq!(error, StorageError::PageNotFound(4));
    assert_eq!(store.counters(), before);
    assert_eq!(out.len(), 4, "invalid load leaves output untouched");
}

#[test]
fn file_prefetch_dedups_schedules_and_turns_loads_into_hits() {
    let temp = TempPath::new("tiered-prefetch");
    let mut store = TieredPageStore::new_file(temp.path(), 4, 2 * PAGE_SIZE).expect("store");
    let pages = [page(0x10), page(0x11), page(0x12), page(0x13)];
    let ids = [PageId(0), PageId(1), PageId(2), PageId(3)];
    store.put_pages(&ids, &pages).expect("seed pages");
    let baseline = store.counters();
    assert_eq!(baseline.page_writes, 4);
    assert_eq!(baseline.evictions, 2);

    store
        .prefetch_pages(&[PageId(0), PageId(1), PageId(1)])
        .expect("schedule prefetch");
    let after_prefetch = store.counters();
    assert_eq!(after_prefetch.page_reads - baseline.page_reads, 2);
    assert_eq!(after_prefetch.cache_hits, baseline.cache_hits);
    assert_eq!(after_prefetch.cache_misses, baseline.cache_misses);
    assert_eq!(after_prefetch.evictions, baseline.evictions);

    store
        .prefetch_pages(&[PageId(0), PageId(1)])
        .expect("repeat pending prefetch");
    assert_eq!(
        store.counters(),
        after_prefetch,
        "pending pages are deduplicated"
    );

    let mut out = Vec::new();
    store
        .load_pages(&[PageId(0), PageId(1)], &mut out)
        .expect("load prefetched pages");
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].as_ref(), &pages[0]);
    assert_eq!(out[1].as_ref(), &pages[1]);
    let after_load = store.counters();
    assert_eq!(after_load.page_reads - baseline.page_reads, 2);
    assert_eq!(after_load.cache_hits - baseline.cache_hits, 2);
    assert_eq!(after_load.cache_misses, baseline.cache_misses);
    assert_eq!(after_load.evictions - baseline.evictions, 2);

    store
        .prefetch_pages(&[PageId(0), PageId(1)])
        .expect("resident prefetch is skipped");
    assert_eq!(
        store.counters(),
        after_load,
        "resident pages are not prefetched"
    );
}

#[test]
fn file_prefetch_discard_keeps_reads_counted_and_forces_cache_misses() {
    let temp = TempPath::new("tiered-discard");
    let mut store = TieredPageStore::new_file(temp.path(), 4, 2 * PAGE_SIZE).expect("store");
    let pages = [page(0x21), page(0x22), page(0x23), page(0x24)];
    let ids = [PageId(0), PageId(1), PageId(2), PageId(3)];
    store.put_pages(&ids, &pages).expect("seed pages");
    let baseline = store.counters();

    store
        .prefetch_pages(&[PageId(0), PageId(1)])
        .expect("prefetch");
    let after_prefetch = store.counters();
    assert_eq!(after_prefetch.page_reads - baseline.page_reads, 2);

    store.discard_prefetches();
    assert_eq!(
        store.counters(),
        after_prefetch,
        "discard keeps scheduled read count"
    );

    let mut out = Vec::new();
    store
        .load_pages(&[PageId(0), PageId(1)], &mut out)
        .expect("load after discard");
    assert_eq!(out[0].as_ref(), &pages[0]);
    assert_eq!(out[1].as_ref(), &pages[1]);
    let after_load = store.counters();
    assert_eq!(after_load.page_reads - baseline.page_reads, 4);
    assert_eq!(after_load.cache_misses - baseline.cache_misses, 2);
    assert_eq!(after_load.cache_hits - baseline.cache_hits, 0);
}

#[test]
fn file_prefetch_capacity_one_schedules_only_one_page() {
    let temp = TempPath::new("tiered-capacity-one");
    let mut store = TieredPageStore::new_file(temp.path(), 4, PAGE_SIZE).expect("store");
    let pages = [page(0x31), page(0x32), page(0x33), page(0x34)];
    let ids = [PageId(0), PageId(1), PageId(2), PageId(3)];
    store.put_pages(&ids, &pages).expect("seed pages");
    let baseline = store.counters();

    store
        .prefetch_pages(&[PageId(0), PageId(1)])
        .expect("prefetch");
    let after_prefetch = store.counters();
    assert_eq!(after_prefetch.page_reads - baseline.page_reads, 1);
    assert_eq!(after_prefetch.cache_hits, baseline.cache_hits);
    assert_eq!(after_prefetch.cache_misses, baseline.cache_misses);

    let mut out = Vec::new();
    store
        .load_pages(&[PageId(0), PageId(1)], &mut out)
        .expect("load");
    assert_eq!(out[0].as_ref(), &pages[0]);
    assert_eq!(out[1].as_ref(), &pages[1]);
    let after = store.counters();
    assert_eq!(after.page_reads - baseline.page_reads, 2);
    assert_eq!(after.cache_hits - baseline.cache_hits, 1);
    assert_eq!(after.cache_misses - baseline.cache_misses, 1);
    assert_eq!(after.evictions - baseline.evictions, 2);
}

#[test]
fn file_prefetch_pending_queue_is_bounded_to_four_batches() {
    let temp = TempPath::new("tiered-queue");
    let mut store = TieredPageStore::new_file(temp.path(), 8, 8 * PAGE_SIZE).expect("store");
    for id in 0..4u64 {
        store.prefetch_pages(&[PageId(id)]).expect("prefetch page");
    }
    let after_four = store.counters();
    assert_eq!(after_four.page_reads, 4);

    store
        .prefetch_pages(&[PageId(4)])
        .expect("fifth prefetch is skipped");
    assert_eq!(
        store.counters(),
        after_four,
        "pending batches are bounded to four"
    );

    let mut out = Vec::new();
    store
        .load_pages(&[PageId(0)], &mut out)
        .expect("consume first pending batch");
    let after_load = store.counters();
    assert_eq!(after_load.cache_hits, 1);
    assert_eq!(after_load.page_reads, 4);

    store
        .prefetch_pages(&[PageId(4)])
        .expect("prefetch after a pending batch retires");
    assert_eq!(store.counters().page_reads, 5);
}

#[test]
fn file_prefetch_ingests_only_overlapping_pending_batches() {
    let temp = TempPath::new("tiered-overlap");
    let mut store = TieredPageStore::new_file(temp.path(), 8, 4 * PAGE_SIZE).expect("store");
    let pages: Vec<[u8; PAGE_SIZE]> = (0..8u8).map(|fill| page(0x40 + fill)).collect();
    let ids: Vec<PageId> = (0..8u64).map(PageId).collect();
    store.put_pages(&ids, &pages).expect("seed pages");
    let baseline = store.counters();

    store
        .prefetch_pages(&[PageId(0), PageId(1)])
        .expect("first prefetch");
    store
        .prefetch_pages(&[PageId(2), PageId(3)])
        .expect("second prefetch");
    assert_eq!(store.counters().page_reads - baseline.page_reads, 4);

    let mut out = Vec::new();
    store
        .load_pages(&[PageId(0)], &mut out)
        .expect("load first batch");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].as_ref(), &pages[0]);
    let after_first = store.counters();
    assert_eq!(after_first.cache_hits - baseline.cache_hits, 1);
    assert_eq!(after_first.cache_misses, baseline.cache_misses);
    assert_eq!(after_first.page_reads - baseline.page_reads, 4);
    assert_eq!(after_first.evictions - baseline.evictions, 2);

    store
        .load_pages(&[PageId(2)], &mut out)
        .expect("load second batch");
    assert_eq!(out[0].as_ref(), &pages[2]);
    let after_second = store.counters();
    assert_eq!(after_second.cache_hits - baseline.cache_hits, 2);
    assert_eq!(after_second.cache_misses, baseline.cache_misses);
    assert_eq!(after_second.evictions - baseline.evictions, 4);
}

#[test]
fn file_prefetch_rejects_out_of_range_pages_without_side_effects() {
    let temp = TempPath::new("tiered-bounds");
    let mut store = TieredPageStore::new_file(temp.path(), 4, 2 * PAGE_SIZE).expect("store");
    let error = store
        .prefetch_pages(&[PageId(4)])
        .expect_err("out-of-range prefetch");
    assert_eq!(error, StorageError::PageNotFound(4));
    assert_eq!(store.counters(), TieredPageCounters::default());
}

#[test]
fn dropping_file_store_releases_backing_file() {
    let temp = TempPath::new("tiered-drop");
    let mut store = TieredPageStore::new_file(temp.path(), 16, 4 * PAGE_SIZE).expect("store");
    store
        .prefetch_pages(&[PageId(0), PageId(1)])
        .expect("prefetch");
    drop(store);
    std::fs::remove_file(temp.path()).expect("backing file released after worker shutdown");
}
