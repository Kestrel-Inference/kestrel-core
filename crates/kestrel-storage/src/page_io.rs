use std::sync::Arc;

use crate::error::StorageError;
use crate::page_file::{PAGE_SIZE, PageFile, PageId};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PageIoOp {
    Read {
        page: PageId,
    },
    Write {
        page: PageId,
        data: Arc<[u8; PAGE_SIZE]>,
    },
}

impl PageIoOp {
    fn page(&self) -> PageId {
        match self {
            Self::Read { page } | Self::Write { page, .. } => *page,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PageIoCompletion {
    Read {
        page: PageId,
        data: Arc<[u8; PAGE_SIZE]>,
    },
    Write {
        page: PageId,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PageIoBatch {
    ops: Vec<PageIoOp>,
}

impl PageIoBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_op(&mut self, op: PageIoOp) {
        self.ops.push(op);
    }

    pub fn push_read(&mut self, page: PageId) {
        self.push_op(PageIoOp::Read { page });
    }

    pub fn push_write(&mut self, page: PageId, data: [u8; PAGE_SIZE]) {
        self.push_op(PageIoOp::Write {
            page,
            data: Arc::new(data),
        });
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Executes operations in push order; all page ids are validated before any I/O.
    pub fn execute(&self, file: &PageFile) -> Result<Vec<PageIoCompletion>, StorageError> {
        for op in &self.ops {
            file.validate_page(op.page())?;
        }
        let mut completions = Vec::with_capacity(self.ops.len());
        let mut index = 0usize;
        while index < self.ops.len() {
            match &self.ops[index] {
                PageIoOp::Read { .. } => {
                    // Consecutive read operations observe the same file state;
                    // execute them as one batch so adjacent pages coalesce.
                    let start = index;
                    while index < self.ops.len() && matches!(self.ops[index], PageIoOp::Read { .. })
                    {
                        index += 1;
                    }
                    let ids: Vec<PageId> =
                        self.ops[start..index].iter().map(PageIoOp::page).collect();
                    let pages = file.read_pages(&ids)?;
                    for (page, data) in ids.into_iter().zip(pages) {
                        completions.push(PageIoCompletion::Read {
                            page,
                            data: Arc::new(data),
                        });
                    }
                }
                PageIoOp::Write { .. } => {
                    // Consecutive writes have no intervening read: apply them
                    // as one batch so contiguous page runs coalesce.
                    let start = index;
                    while index < self.ops.len()
                        && matches!(self.ops[index], PageIoOp::Write { .. })
                    {
                        index += 1;
                    }
                    if index == start + 1 {
                        if let PageIoOp::Write { page, data } = &self.ops[start] {
                            file.write_page(*page, data.as_ref())?;
                            completions.push(PageIoCompletion::Write { page: *page });
                        }
                    } else {
                        let mut ids = Vec::with_capacity(index - start);
                        let mut pages = Vec::with_capacity(index - start);
                        for op in &self.ops[start..index] {
                            if let PageIoOp::Write { page, data } = op {
                                ids.push(*page);
                                pages.push(**data);
                            }
                        }
                        file.write_pages(&ids, &pages)?;
                        for page in ids {
                            completions.push(PageIoCompletion::Write { page });
                        }
                    }
                }
            }
        }
        Ok(completions)
    }
}

/// Synchronous host submit/finish facade over a `PageFile`.
#[derive(Debug)]
pub struct PageIoEngine<'a> {
    file: &'a PageFile,
    completions: Vec<PageIoCompletion>,
}

impl<'a> PageIoEngine<'a> {
    pub fn new(file: &'a PageFile) -> Self {
        Self {
            file,
            completions: Vec::new(),
        }
    }

    /// Executes a batch synchronously and appends its completions in submission order.
    pub fn submit(&mut self, batch: &PageIoBatch) -> Result<(), StorageError> {
        let completions = batch.execute(self.file)?;
        self.completions.extend(completions);
        Ok(())
    }

    /// Drains all submitted completions in submission order.
    pub fn finish(&mut self) -> Vec<PageIoCompletion> {
        std::mem::take(&mut self.completions)
    }
}
