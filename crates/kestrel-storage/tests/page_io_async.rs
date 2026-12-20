mod common;

use std::sync::{Arc, Barrier};
use std::thread;

use common::{TempPath, page};
use kestrel_storage::{
    AsyncPageIoEngine, PAGE_SIZE, PageFile, PageId, PageIoBatch, PageIoCompletion, PageIoEngine,
    StorageError,
};

fn create_seeded_file(temp: &TempPath, pages: &[[u8; PAGE_SIZE]]) -> PageFile {
    let page_count = u64::try_from(pages.len()).expect("page count fits u64");
    let file = PageFile::create(temp.path(), page_count).expect("create page file");
    let ids: Vec<PageId> = (0..page_count).map(PageId).collect();
    file.write_pages(&ids, pages).expect("seed pages");
    file
}

#[test]
fn async_batch_matches_synchronous_execution_and_preserves_push_order() {
    let temp_sync = TempPath::new("async-equivalence-sync");
    let temp_async = TempPath::new("async-equivalence-async");
    let seed = [page(0x01), page(0x02), page(0x03), page(0x04)];
    let sync_file = create_seeded_file(&temp_sync, &seed);
    let async_file = create_seeded_file(&temp_async, &seed);

    let mut batch = PageIoBatch::new();
    batch.push_write(PageId(0), page(0x10));
    batch.push_read(PageId(0));
    batch.push_read(PageId(1));
    batch.push_read(PageId(2));
    batch.push_read(PageId(1));
    batch.push_write(PageId(1), page(0x11));
    batch.push_read(PageId(1));
    batch.push_write(PageId(2), page(0x22));
    batch.push_read(PageId(2));
    batch.push_write(PageId(3), page(0x33));
    batch.push_read(PageId(3));
    let expected = batch.execute(&sync_file).expect("sync execute");

    let engine = AsyncPageIoEngine::new(async_file, 4).expect("create async engine");
    let handle = engine.submit(&batch).expect("submit batch");
    assert_eq!(handle.sequence(), 0);
    let actual = handle.wait().expect("async completions");
    assert_eq!(actual, expected);
    assert!(handle.is_complete());
    assert_eq!(handle.poll(), Some(Ok(expected.clone())));
    assert_eq!(handle.wait().expect("repeat wait"), expected);

    let ids = [PageId(0), PageId(1), PageId(2), PageId(3)];
    let sync_pages = sync_file.read_pages(&ids).expect("read sync pages");
    let async_pages = engine.file().read_pages(&ids).expect("read async pages");
    assert_eq!(async_pages, sync_pages);
    assert_eq!(async_pages[0], page(0x10));
    assert_eq!(async_pages[1], page(0x11));
    assert_eq!(async_pages[2], page(0x22));
    assert_eq!(async_pages[3], page(0x33));

    let empty = engine
        .submit(&PageIoBatch::new())
        .expect("empty batch accepted");
    assert!(empty.wait().expect("empty completions").is_empty());
}

#[test]
fn async_engine_matches_synchronous_engine_across_outstanding_batches() {
    let temp_sync = TempPath::new("multi-sync");
    let temp_async = TempPath::new("multi-async");
    let seed = [page(0x51), page(0x52), page(0x53)];
    let sync_file = create_seeded_file(&temp_sync, &seed);
    let async_file = create_seeded_file(&temp_async, &seed);

    let mut write_then_read = PageIoBatch::new();
    write_then_read.push_write(PageId(0), page(0xA0));
    write_then_read.push_read(PageId(0));
    let mut read_then_write = PageIoBatch::new();
    read_then_write.push_read(PageId(0));
    read_then_write.push_write(PageId(1), page(0xB1));
    read_then_write.push_read(PageId(1));
    let mut reads = PageIoBatch::new();
    reads.push_read(PageId(2));
    reads.push_read(PageId(1));
    reads.push_read(PageId(0));
    let batches = [write_then_read, read_then_write, reads];

    let mut sync_engine = PageIoEngine::new(&sync_file);
    for batch in &batches {
        sync_engine.submit(batch).expect("sync submit");
    }
    let expected = sync_engine.finish();

    let async_engine = AsyncPageIoEngine::new(async_file, 4).expect("create async engine");
    let mut handles = Vec::new();
    for batch in &batches {
        handles.push(async_engine.submit(batch).expect("async submit"));
    }
    assert_eq!(
        handles
            .iter()
            .map(|handle| handle.sequence())
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    let results = async_engine.wait_all();
    assert_eq!(results.len(), 3);
    let actual: Vec<PageIoCompletion> = results
        .into_iter()
        .flat_map(|result| result.expect("batch succeeds"))
        .collect();
    assert_eq!(actual, expected);
    assert!(async_engine.wait_all().is_empty());

    let ids = [PageId(0), PageId(1), PageId(2)];
    assert_eq!(
        async_engine.file().read_pages(&ids).expect("read final"),
        sync_file.read_pages(&ids).expect("read sync final")
    );
}

#[test]
fn poll_completed_collects_finished_batches_in_submission_order() {
    let temp = TempPath::new("poll-completed");
    let seed = [page(0x61), page(0x62)];
    let file = create_seeded_file(&temp, &seed);
    let engine = AsyncPageIoEngine::new(file, 4).expect("create engine");

    let mut first = PageIoBatch::new();
    first.push_read(PageId(0));
    let mut second = PageIoBatch::new();
    second.push_write(PageId(1), page(0x72));
    let mut third = PageIoBatch::new();
    third.push_read(PageId(1));
    let handle0 = engine.submit(&first).expect("submit first");
    let handle1 = engine.submit(&second).expect("submit second");
    let handle2 = engine.submit(&third).expect("submit third");

    let result0 = handle0.wait().expect("first completes");
    let result1 = handle1.wait().expect("second completes");
    let result2 = handle2.wait().expect("third completes");
    assert_eq!(
        engine.poll_completed(),
        vec![Ok(result0), Ok(result1), Ok(result2)]
    );
    assert!(engine.poll_completed().is_empty());
    assert!(engine.wait_all().is_empty());
}

#[test]
fn worker_batch_errors_propagate_and_leave_engine_usable() {
    let temp = TempPath::new("worker-error");
    let seed = [page(0x71), page(0x72)];
    let file = create_seeded_file(&temp, &seed);
    let engine = AsyncPageIoEngine::new(file, 4).expect("create engine");

    let mut invalid = PageIoBatch::new();
    invalid.push_write(PageId(0), page(0xFF));
    invalid.push_read(PageId(2));
    let mut valid = PageIoBatch::new();
    valid.push_read(PageId(0));
    valid.push_read(PageId(1));
    let expected_valid = vec![
        PageIoCompletion::Read {
            page: PageId(0),
            data: Arc::new(page(0x71)),
        },
        PageIoCompletion::Read {
            page: PageId(1),
            data: Arc::new(page(0x72)),
        },
    ];

    let bad = engine.submit(&invalid).expect("enqueue invalid batch");
    let good = engine.submit(&valid).expect("enqueue valid batch");
    let results = engine.wait_all();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0], Err(StorageError::PageNotFound(2)));
    assert_eq!(results[1], Ok(expected_valid.clone()));
    assert_eq!(bad.wait(), Err(StorageError::PageNotFound(2)));
    assert_eq!(good.wait(), Ok(expected_valid));

    let mut page_zero = [0u8; PAGE_SIZE];
    engine
        .file()
        .read_page(PageId(0), &mut page_zero)
        .expect("read untouched page");
    assert_eq!(page_zero, page(0x71), "failed batch must not write");

    let invalid_prefetch = engine
        .prefetch(&[PageId(5)])
        .expect("enqueue invalid prefetch");
    assert_eq!(invalid_prefetch.wait(), Err(StorageError::PageNotFound(5)));
    let retry_prefetch = engine.prefetch(&[PageId(5)]).expect("retry prefetch");
    assert_eq!(retry_prefetch.wait(), Err(StorageError::PageNotFound(5)));
}

#[test]
fn prefetch_collapses_duplicate_ids_and_returns_request_order() {
    let temp = TempPath::new("prefetch-order");
    let seed = [page(0x10), page(0x20), page(0x30), page(0x40)];
    let file = create_seeded_file(&temp, &seed);
    let engine = AsyncPageIoEngine::new(file, 4).expect("create engine");

    let handle = engine
        .prefetch(&[PageId(2), PageId(0), PageId(2), PageId(3), PageId(0)])
        .expect("prefetch duplicates");
    assert_eq!(
        handle.wait().expect("prefetch completions"),
        vec![
            PageIoCompletion::Read {
                page: PageId(2),
                data: Arc::new(page(0x30)),
            },
            PageIoCompletion::Read {
                page: PageId(0),
                data: Arc::new(page(0x10)),
            },
            PageIoCompletion::Read {
                page: PageId(3),
                data: Arc::new(page(0x40)),
            },
        ]
    );
    assert!(
        engine
            .prefetch(&[])
            .expect("empty prefetch")
            .wait()
            .expect("empty prefetch completions")
            .is_empty()
    );
}

#[test]
fn shared_file_constructor_exposes_cloneable_handle() {
    let temp = TempPath::new("shared-file");
    let seed = [page(0x15)];
    let file = create_seeded_file(&temp, &seed);
    let shared = Arc::new(file);
    let engine =
        AsyncPageIoEngine::with_shared(Arc::clone(&shared), 2).expect("create shared engine");
    let handle = engine.prefetch(&[PageId(0)]).expect("prefetch");
    assert_eq!(
        handle.wait().expect("read shared page"),
        vec![PageIoCompletion::Read {
            page: PageId(0),
            data: Arc::new(page(0x15)),
        }]
    );
    assert!(Arc::ptr_eq(&shared, &engine.shared_file()));
}

#[test]
fn engine_validates_capacity_and_rejects_submissions_after_shutdown() {
    let temp = TempPath::new("shutdown-submit");
    let file = PageFile::create(temp.path(), 1).expect("create page file");
    let error = AsyncPageIoEngine::new(file, 0).expect_err("zero capacity must fail");
    assert!(matches!(error, StorageError::InvalidArgument(_)));

    let file = create_seeded_file(&temp, &[page(0x99)]);
    let mut engine = AsyncPageIoEngine::new(file, 1).expect("create engine");
    let handle = engine.prefetch(&[PageId(0)]).expect("prefetch");
    assert_eq!(
        handle.wait().expect("read page"),
        vec![PageIoCompletion::Read {
            page: PageId(0),
            data: Arc::new(page(0x99)),
        }]
    );
    engine.shutdown().expect("first shutdown");
    engine.shutdown().expect("second shutdown");

    let mut batch = PageIoBatch::new();
    batch.push_read(PageId(0));
    let error = engine.submit(&batch).expect_err("submit after shutdown");
    assert_eq!(error, StorageError::Shutdown);
    let error = engine
        .prefetch(&[PageId(0)])
        .expect_err("prefetch after shutdown");
    assert_eq!(error, StorageError::Shutdown);
    let error = engine
        .submit(&PageIoBatch::new())
        .expect_err("empty submit after shutdown");
    assert_eq!(error, StorageError::Shutdown);
}

struct SubmissionExpectation {
    sequence: u64,
    write_page: PageId,
    reference_page: PageId,
    fill: u8,
    reference_fill: u8,
}

#[test]
fn concurrent_producers_and_worker_preserve_global_submission_order() {
    const PRODUCERS: usize = 4;
    const BATCHES_PER_PRODUCER: usize = 25;
    const WRITER_PAGES_PER_PRODUCER: usize = 4;
    const REFERENCE_OFFSET: usize = 4;
    const PAGES_PER_PRODUCER: usize = WRITER_PAGES_PER_PRODUCER + 1;
    const PAGE_COUNT: usize = PRODUCERS * PAGES_PER_PRODUCER;

    let temp = TempPath::new("async-concurrent");
    let seed: Vec<[u8; PAGE_SIZE]> = (0..PAGE_COUNT)
        .map(|index| page(0x80 + u8::try_from(index).expect("page index fits u8")))
        .collect();
    let file = create_seeded_file(&temp, &seed);
    let engine = Arc::new(AsyncPageIoEngine::new(file, 8).expect("create engine"));
    let barrier = Arc::new(Barrier::new(PRODUCERS));

    let mut workers = Vec::new();
    for producer in 0..PRODUCERS {
        let engine = Arc::clone(&engine);
        let barrier = Arc::clone(&barrier);
        workers.push(thread::spawn(move || {
            barrier.wait();
            let base = producer * PAGES_PER_PRODUCER;
            let reference = base + REFERENCE_OFFSET;
            let reference_page =
                PageId(u64::try_from(reference).expect("reference page id fits u64"));
            let reference_fill = 0x80 + u8::try_from(reference).expect("reference fits u8");
            let mut submitted = Vec::with_capacity(BATCHES_PER_PRODUCER);
            for iteration in 0..BATCHES_PER_PRODUCER {
                let write_page = base + (iteration % WRITER_PAGES_PER_PRODUCER);
                let write_page_id =
                    PageId(u64::try_from(write_page).expect("write page id fits u64"));
                let fill = 0x10 + u8::try_from(producer * 32 + iteration).expect("fill fits u8");
                let mut batch = PageIoBatch::new();
                batch.push_write(write_page_id, page(fill));
                batch.push_read(write_page_id);
                batch.push_read(reference_page);
                let handle = loop {
                    match engine.submit(&batch) {
                        Ok(handle) => break handle,
                        Err(StorageError::QueueFull { .. }) => thread::yield_now(),
                        Err(error) => panic!("unexpected submit failure: {error}"),
                    }
                };
                submitted.push(SubmissionExpectation {
                    sequence: handle.sequence(),
                    write_page: write_page_id,
                    reference_page,
                    fill,
                    reference_fill,
                });
            }
            submitted
        }));
    }

    let mut expectations = Vec::new();
    for worker in workers {
        expectations.extend(worker.join().expect("join producer"));
    }
    expectations.sort_by_key(|expectation| expectation.sequence);
    assert_eq!(expectations.len(), PRODUCERS * BATCHES_PER_PRODUCER);
    for (expected_index, expectation) in expectations.iter().enumerate() {
        assert_eq!(
            expectation.sequence,
            u64::try_from(expected_index).expect("expectation index fits u64"),
            "concurrent submissions must receive contiguous global sequences"
        );
    }

    let results = engine.wait_all();
    assert_eq!(results.len(), expectations.len());
    for (expectation, result) in expectations.iter().zip(results) {
        let completions = result.expect("concurrent batch succeeds");
        assert_eq!(completions.len(), 3);
        assert_eq!(
            completions[0],
            PageIoCompletion::Write {
                page: expectation.write_page
            }
        );
        assert_eq!(
            completions[1],
            PageIoCompletion::Read {
                page: expectation.write_page,
                data: Arc::new(page(expectation.fill)),
            }
        );
        assert_eq!(
            completions[2],
            PageIoCompletion::Read {
                page: expectation.reference_page,
                data: Arc::new(page(expectation.reference_fill)),
            }
        );
    }

    let mut expected_pages = seed;
    for producer in 0..PRODUCERS {
        let base = producer * PAGES_PER_PRODUCER;
        for iteration in 0..BATCHES_PER_PRODUCER {
            let write_page = base + (iteration % WRITER_PAGES_PER_PRODUCER);
            let fill = 0x10 + u8::try_from(producer * 32 + iteration).expect("fill fits u8");
            expected_pages[write_page] = page(fill);
        }
    }
    let all_ids: Vec<PageId> = (0..u64::try_from(PAGE_COUNT).expect("page count fits u64"))
        .map(PageId)
        .collect();
    let final_pages = engine
        .file()
        .read_pages(&all_ids)
        .expect("read final pages");
    assert_eq!(final_pages, expected_pages);
}
