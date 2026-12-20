mod common;

use std::fs;

use common::{TempPath, page};
use kestrel_storage::{PAGE_SIZE, PageFile, PageId, StorageError};

#[test]
fn page_file_round_trips_pages_across_reopen() {
    let temp = TempPath::new("round-trip");
    let first = page(0x11);
    let second = page(0x22);
    {
        let file = PageFile::create(temp.path(), 2).expect("create page file");
        assert_eq!(file.page_count(), 2);
        file.write_page(PageId(0), &first)
            .expect("write first page");
        file.write_page(PageId(1), &second)
            .expect("write second page");

        let mut readback = [0u8; PAGE_SIZE];
        file.read_page(PageId(0), &mut readback)
            .expect("read first page");
        assert_eq!(readback, first);
        let pages = file
            .read_pages(&[PageId(1), PageId(0)])
            .expect("read pages in request order");
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0], second);
        assert_eq!(pages[1], first);
    }

    let reopened = PageFile::open(temp.path()).expect("reopen page file");
    assert_eq!(reopened.page_count(), 2);
    let pages = reopened
        .read_pages(&[PageId(0), PageId(1)])
        .expect("read persisted pages");
    assert_eq!(pages[0], first);
    assert_eq!(pages[1], second);
}

#[test]
fn page_file_rejects_invalid_page_ids_and_layouts() {
    let temp = TempPath::new("invalid-layout");
    fs::write(temp.path(), [0u8; PAGE_SIZE - 1]).expect("write malformed file");
    let error = PageFile::open(temp.path()).expect_err("unaligned file length must fail");
    assert!(matches!(error, StorageError::InvalidArgument(_)));

    let temp = TempPath::new("bounds");
    let file = PageFile::create(temp.path(), 2).expect("create page file");
    let mut dst = [0u8; PAGE_SIZE];
    assert_eq!(
        file.read_page(PageId(2), &mut dst),
        Err(StorageError::PageNotFound(2))
    );
    assert_eq!(
        file.write_page(PageId(3), &page(0x33)),
        Err(StorageError::PageNotFound(3))
    );
    assert!(matches!(
        file.read_pages(&[PageId(0), PageId(2)]),
        Err(StorageError::PageNotFound(2))
    ));
}

#[test]
fn page_file_batches_reads_and_validates_writes() {
    let temp = TempPath::new("batch");
    let file = PageFile::create(temp.path(), 3).expect("create page file");
    let first = page(0x10);
    let second = page(0x20);
    let third = page(0x30);

    file.write_pages(&[PageId(0), PageId(2)], &[first, third])
        .expect("write page batch");
    let pages = file
        .read_pages(&[PageId(0), PageId(2)])
        .expect("read page batch");
    assert_eq!(pages.len(), 2);
    assert_eq!(pages[0], first);
    assert_eq!(pages[1], third);
    assert!(file.read_pages(&[]).expect("empty read batch").is_empty());
    file.write_pages(&[], &[]).expect("empty write batch");

    let mismatch = file
        .write_pages(&[PageId(0)], &[first, second])
        .expect_err("mismatched batch must fail");
    assert!(matches!(mismatch, StorageError::InvalidArgument(_)));

    let sentinel = page(0x40);
    file.write_page(PageId(0), &sentinel)
        .expect("write sentinel");
    let invalid = file
        .write_pages(&[PageId(0), PageId(3)], &[first, second])
        .expect_err("invalid page id must fail batch");
    assert_eq!(invalid, StorageError::PageNotFound(3));
    let mut check = [0u8; PAGE_SIZE];
    file.read_page(PageId(0), &mut check)
        .expect("read sentinel");
    assert_eq!(check, sentinel);
    assert!(matches!(
        file.read_pages(&[PageId(0), PageId(3)]),
        Err(StorageError::PageNotFound(3))
    ));
}

#[test]
fn page_file_create_truncates_existing_contents() {
    let temp = TempPath::new("truncate");
    {
        let file = PageFile::create(temp.path(), 3).expect("create larger file");
        file.write_page(PageId(2), &page(0x77))
            .expect("write last page");
    }
    let file = PageFile::create(temp.path(), 1).expect("recreate smaller file");
    assert_eq!(file.page_count(), 1);
    let mut dst = [0u8; PAGE_SIZE];
    assert_eq!(
        file.read_page(PageId(1), &mut dst),
        Err(StorageError::PageNotFound(1))
    );
    drop(file);
    let reopened = PageFile::open(temp.path()).expect("reopen truncated file");
    assert_eq!(reopened.page_count(), 1);
}

#[test]
fn page_file_supports_zero_pages_and_rejects_overflowing_counts() {
    let temp = TempPath::new("zero-pages");
    let file = PageFile::create(temp.path(), 0).expect("create empty page file");
    assert_eq!(file.page_count(), 0);
    let mut dst = [0u8; PAGE_SIZE];
    assert_eq!(
        file.read_page(PageId(0), &mut dst),
        Err(StorageError::PageNotFound(0))
    );
    drop(file);
    let reopened = PageFile::open(temp.path()).expect("reopen empty page file");
    assert_eq!(reopened.page_count(), 0);

    let temp = TempPath::new("overflow");
    let sentinel = b"existing contents";
    fs::write(temp.path(), sentinel).expect("write sentinel file");
    let error =
        PageFile::create(temp.path(), u64::MAX).expect_err("overflowing page count must fail");
    assert!(matches!(error, StorageError::Capacity(_)));
    assert_eq!(fs::read(temp.path()).expect("read sentinel file"), sentinel);
}

#[test]
fn page_file_read_pages_into_handles_coalesced_runs_and_validates() {
    let temp = TempPath::new("read-pages-into");
    let file = PageFile::create(temp.path(), 5).expect("create page file");
    let pages = [page(0x01), page(0x02), page(0x03), page(0x04), page(0x05)];
    let ids = [PageId(0), PageId(1), PageId(2), PageId(3), PageId(4)];
    file.write_pages(&ids, &pages).expect("seed pages");

    let requested = [PageId(0), PageId(1), PageId(2), PageId(4), PageId(1)];
    let mut dst = [[0u8; PAGE_SIZE]; 5];
    file.read_pages_into(&requested, &mut dst)
        .expect("read pages into");
    assert_eq!(dst[0], pages[0]);
    assert_eq!(dst[1], pages[1]);
    assert_eq!(dst[2], pages[2]);
    assert_eq!(dst[3], pages[4]);
    assert_eq!(dst[4], pages[1]);

    let mut short = [[0u8; PAGE_SIZE]; 2];
    assert!(matches!(
        file.read_pages_into(&requested, &mut short),
        Err(StorageError::InvalidArgument(_))
    ));

    let mut untouched = [[0xAAu8; PAGE_SIZE]; 2];
    let error = file
        .read_pages_into(&[PageId(0), PageId(5)], &mut untouched)
        .expect_err("invalid id must fail before I/O");
    assert_eq!(error, StorageError::PageNotFound(5));
    assert_eq!(untouched[0], [0xAAu8; PAGE_SIZE]);
}

#[test]
fn page_file_handles_native_paths_and_missing_parents() {
    let temp = TempPath::new("native path with spaces");
    let data = page(0x55);
    {
        let file = PageFile::create(temp.path(), 1).expect("create path with spaces");
        file.write_page(PageId(0), &data)
            .expect("write path with spaces");
    }
    let reopened = PageFile::open(temp.path()).expect("reopen path with spaces");
    let mut readback = [0u8; PAGE_SIZE];
    reopened
        .read_page(PageId(0), &mut readback)
        .expect("read path with spaces");
    assert_eq!(readback, data);

    let missing = TempPath::new("missing-parent");
    let nested = missing.path().join("nested").join("store.pages");
    let error = PageFile::create(&nested, 1).expect_err("missing parent must fail");
    assert!(matches!(error, StorageError::Io(_)));
}

#[test]
fn page_file_write_pages_sorts_unsorted_runs_and_last_duplicate_wins() {
    let temp = TempPath::new("write-unsorted");
    let file = PageFile::create(temp.path(), 6).expect("create page file");
    let pages: Vec<[u8; PAGE_SIZE]> = (0..6).map(|seed| page(0x60 + seed)).collect();

    file.write_pages(
        &[PageId(4), PageId(3), PageId(2), PageId(1)],
        &[pages[4], pages[3], pages[2], pages[1]],
    )
    .expect("write unsorted contiguous run");
    let duplicate_first = page(0xD1);
    let duplicate_last = page(0xD2);
    file.write_pages(
        &[PageId(5), PageId(0), PageId(5)],
        &[duplicate_first, pages[0], duplicate_last],
    )
    .expect("write duplicate batch");

    let all = [
        PageId(0),
        PageId(1),
        PageId(2),
        PageId(3),
        PageId(4),
        PageId(5),
    ];
    let stored = file.read_pages(&all).expect("read all pages");
    assert_eq!(stored[0], pages[0]);
    assert_eq!(stored[1], pages[1]);
    assert_eq!(stored[2], pages[2]);
    assert_eq!(stored[3], pages[3]);
    assert_eq!(stored[4], pages[4]);
    assert_eq!(stored[5], duplicate_last, "last duplicate write wins");

    let sentinel = page(0x77);
    file.write_page(PageId(2), &sentinel)
        .expect("write sentinel");
    let error = file
        .write_pages(&[PageId(1), PageId(6)], &[pages[1], duplicate_first])
        .expect_err("invalid id must fail unsorted batch");
    assert_eq!(error, StorageError::PageNotFound(6));
    let mut check = [0u8; PAGE_SIZE];
    file.read_page(PageId(2), &mut check)
        .expect("read sentinel");
    assert_eq!(check, sentinel);
    file.read_page(PageId(1), &mut check)
        .expect("read untouched page");
    assert_eq!(check, pages[1]);
}

#[test]
fn page_file_clones_share_contents_and_bounds() {
    let temp = TempPath::new("clone-shared");
    let file = PageFile::create(temp.path(), 2).expect("create page file");
    let clone = file.clone();
    let data = page(0x9A);
    clone
        .write_page(PageId(1), &data)
        .expect("write through clone");
    let mut readback = [0u8; PAGE_SIZE];
    file.read_page(PageId(1), &mut readback)
        .expect("read through original");
    assert_eq!(readback, data);
    assert_eq!(clone.page_count(), 2);
    assert_eq!(
        file.read_page(PageId(2), &mut readback),
        Err(StorageError::PageNotFound(2))
    );
}
