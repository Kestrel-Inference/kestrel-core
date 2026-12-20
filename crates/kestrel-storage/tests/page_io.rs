mod common;

use std::sync::Arc;

use common::{TempPath, page};
use kestrel_storage::{
    PAGE_SIZE, PageFile, PageId, PageIoBatch, PageIoCompletion, PageIoEngine, PageIoOp,
    StorageError,
};

#[test]
fn mixed_batch_executes_in_push_order() {
    let temp = TempPath::new("mixed-batch");
    let file = PageFile::create(temp.path(), 3).expect("create page file");
    let initial_first = page(0x01);
    let initial_second = page(0x02);
    file.write_pages(&[PageId(0), PageId(1)], &[initial_first, initial_second])
        .expect("seed pages");
    let written_first = page(0x11);
    let written_third = page(0x22);

    let mut batch = PageIoBatch::new();
    assert!(batch.is_empty());
    batch.push_write(PageId(0), written_first);
    batch.push_read(PageId(0));
    batch.push_read(PageId(1));
    batch.push_write(PageId(2), written_third);
    batch.push_read(PageId(2));
    batch.push_op(PageIoOp::Read { page: PageId(1) });
    assert_eq!(batch.len(), 6);

    let completions = batch.execute(&file).expect("execute mixed batch");
    assert_eq!(
        completions,
        vec![
            PageIoCompletion::Write { page: PageId(0) },
            PageIoCompletion::Read {
                page: PageId(0),
                data: Arc::new(written_first),
            },
            PageIoCompletion::Read {
                page: PageId(1),
                data: Arc::new(initial_second),
            },
            PageIoCompletion::Write { page: PageId(2) },
            PageIoCompletion::Read {
                page: PageId(2),
                data: Arc::new(written_third),
            },
            PageIoCompletion::Read {
                page: PageId(1),
                data: Arc::new(initial_second),
            },
        ]
    );
    assert!(
        PageIoBatch::new()
            .execute(&file)
            .expect("empty batch")
            .is_empty()
    );
    assert!(PageIoBatch::default().is_empty());
}

#[test]
fn batch_validates_all_page_ids_before_io() {
    let temp = TempPath::new("batch-validation");
    let file = PageFile::create(temp.path(), 2).expect("create page file");
    let sentinel = page(0x05);
    file.write_page(PageId(0), &sentinel)
        .expect("write sentinel");

    let mut batch = PageIoBatch::new();
    batch.push_write(PageId(0), page(0x99));
    batch.push_read(PageId(2));
    let error = batch
        .execute(&file)
        .expect_err("invalid page must fail batch");
    assert_eq!(error, StorageError::PageNotFound(2));

    let mut readback = [0u8; PAGE_SIZE];
    file.read_page(PageId(0), &mut readback)
        .expect("read sentinel");
    assert_eq!(readback, sentinel);
}

#[test]
fn engine_submits_and_finishes_in_submission_order() {
    let temp = TempPath::new("engine");
    let file = PageFile::create(temp.path(), 3).expect("create page file");
    let initial_first = page(0x10);
    let initial_second = page(0x20);
    file.write_pages(&[PageId(0), PageId(1)], &[initial_first, initial_second])
        .expect("seed pages");
    let updated_second = page(0x21);

    let mut engine = PageIoEngine::new(&file);
    let mut first = PageIoBatch::new();
    first.push_read(PageId(0));
    first.push_write(PageId(1), updated_second);
    engine.submit(&first).expect("submit first batch");

    let mut bad = PageIoBatch::new();
    bad.push_read(PageId(3));
    assert_eq!(engine.submit(&bad), Err(StorageError::PageNotFound(3)));

    let mut second = PageIoBatch::new();
    second.push_read(PageId(1));
    second.push_read(PageId(0));
    engine.submit(&second).expect("submit second batch");

    let completions = engine.finish();
    assert_eq!(
        completions,
        vec![
            PageIoCompletion::Read {
                page: PageId(0),
                data: Arc::new(initial_first),
            },
            PageIoCompletion::Write { page: PageId(1) },
            PageIoCompletion::Read {
                page: PageId(1),
                data: Arc::new(updated_second),
            },
            PageIoCompletion::Read {
                page: PageId(0),
                data: Arc::new(initial_first),
            },
        ]
    );
    assert!(engine.finish().is_empty());

    let mut persisted = [0u8; PAGE_SIZE];
    file.read_page(PageId(1), &mut persisted)
        .expect("read persisted page");
    assert_eq!(persisted, updated_second);
}

#[test]
fn consecutive_writes_coalesce_and_preserve_push_order() {
    let temp = TempPath::new("consecutive-writes");
    let file = PageFile::create(temp.path(), 4).expect("create page file");
    let first = page(0x10);
    let second = page(0x20);
    let second_updated = page(0x21);

    let mut batch = PageIoBatch::new();
    batch.push_write(PageId(2), second);
    batch.push_write(PageId(0), first);
    batch.push_write(PageId(2), second_updated);
    batch.push_read(PageId(0));
    batch.push_read(PageId(2));
    let completions = batch.execute(&file).expect("execute consecutive writes");
    assert_eq!(
        completions,
        vec![
            PageIoCompletion::Write { page: PageId(2) },
            PageIoCompletion::Write { page: PageId(0) },
            PageIoCompletion::Write { page: PageId(2) },
            PageIoCompletion::Read {
                page: PageId(0),
                data: Arc::new(first),
            },
            PageIoCompletion::Read {
                page: PageId(2),
                data: Arc::new(second_updated),
            },
        ]
    );
    let mut persisted = [0u8; PAGE_SIZE];
    file.read_page(PageId(2), &mut persisted)
        .expect("read persisted page");
    assert_eq!(persisted, second_updated);
}
