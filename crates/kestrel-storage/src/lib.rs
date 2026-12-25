// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod error;
mod page_cache;
mod page_file;
mod page_io;
mod page_io_async;
mod page_io_handle;
mod page_io_worker;
mod positioned;
mod sparse_cache;
mod tiered_store;

pub use error::StorageError;
pub use page_cache::{PageCache, PageCacheStats};
pub use page_file::{PAGE_SIZE, PageFile, PageId};
pub use page_io::{PageIoBatch, PageIoCompletion, PageIoEngine, PageIoOp};
pub use page_io_async::AsyncPageIoEngine;
pub use page_io_handle::PageIoHandle;
pub use positioned::read_exact_at;
pub use sparse_cache::{SparsePageCache, SparsePageCacheCounters};
pub use tiered_store::{TieredPageCounters, TieredPageStore};
