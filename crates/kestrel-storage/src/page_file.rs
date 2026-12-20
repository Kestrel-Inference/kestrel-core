use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::StorageError;

pub const PAGE_SIZE: usize = 4096;

const PAGE_SIZE_U64: u64 = PAGE_SIZE as u64;

#[cfg(not(any(unix, windows)))]
compile_error!("kestrel-storage requires unix or windows positioned file I/O");

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageId(pub u64);

/// Positioned page file handle; clones share the same OS file handle and
/// page count for concurrent positioned I/O.
#[derive(Debug, Clone)]
pub struct PageFile {
    file: Arc<File>,
    path: PathBuf,
    page_count: u64,
}

impl PageFile {
    /// Creates or truncates a headerless page file of `page_count` pages.
    pub fn create(path: impl AsRef<Path>, page_count: u64) -> Result<Self, StorageError> {
        let path = path.as_ref().to_path_buf();
        let byte_len = page_count.checked_mul(PAGE_SIZE_U64).ok_or_else(|| {
            StorageError::Capacity(format!(
                "page file size overflow for {page_count} pages of {PAGE_SIZE} bytes"
            ))
        })?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .map_err(|error| io_error(&path, "create", error))?;
        file.set_len(byte_len)
            .map_err(|error| io_error(&path, "resize", error))?;
        Ok(Self {
            file: Arc::new(file),
            path,
            page_count,
        })
    }

    /// Opens an existing page file whose length is an exact multiple of `PAGE_SIZE`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StorageError> {
        let path = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|error| io_error(&path, "open", error))?;
        let byte_len = file
            .metadata()
            .map_err(|error| io_error(&path, "read metadata for", error))?
            .len();
        if !byte_len.is_multiple_of(PAGE_SIZE_U64) {
            return Err(StorageError::InvalidArgument(format!(
                "page file {} has {byte_len} bytes, which is not a multiple of {PAGE_SIZE}",
                path.display()
            )));
        }
        Ok(Self {
            file: Arc::new(file),
            path,
            page_count: byte_len / PAGE_SIZE_U64,
        })
    }

    pub fn page_count(&self) -> u64 {
        self.page_count
    }

    pub fn read_page(&self, id: PageId, dst: &mut [u8; PAGE_SIZE]) -> Result<(), StorageError> {
        let offset = self.page_offset(id)?;
        read_exact_at(&self.file, dst, offset)
            .map_err(|error| self.page_io_error("read", id, offset, error))
    }

    pub fn write_page(&self, id: PageId, src: &[u8; PAGE_SIZE]) -> Result<(), StorageError> {
        let offset = self.page_offset(id)?;
        write_all_at(&self.file, src, offset)
            .map_err(|error| self.page_io_error("write", id, offset, error))
    }

    pub fn read_pages(&self, ids: &[PageId]) -> Result<Vec<[u8; PAGE_SIZE]>, StorageError> {
        for &id in ids {
            self.validate_page(id)?;
        }
        let mut pages = Vec::with_capacity(ids.len());
        pages.resize(ids.len(), [0u8; PAGE_SIZE]);
        self.read_validated_runs(ids, &mut pages)?;
        Ok(pages)
    }

    /// Reads `ids.len()` pages into `dst` in request order, coalescing
    /// contiguous ascending page runs into single positioned reads.
    pub fn read_pages_into(
        &self,
        ids: &[PageId],
        dst: &mut [[u8; PAGE_SIZE]],
    ) -> Result<(), StorageError> {
        if dst.len() != ids.len() {
            return Err(StorageError::InvalidArgument(format!(
                "read_pages_into received {} page ids for {} destination pages",
                ids.len(),
                dst.len()
            )));
        }
        for &id in ids {
            self.validate_page(id)?;
        }
        self.read_validated_runs(ids, dst)
    }

    fn read_validated_runs(
        &self,
        ids: &[PageId],
        dst: &mut [[u8; PAGE_SIZE]],
    ) -> Result<(), StorageError> {
        let mut start = 0usize;
        while start < ids.len() {
            let mut end = start + 1;
            while end < ids.len() && ids[end - 1].0.checked_add(1) == Some(ids[end].0) {
                end += 1;
            }
            let offset = self.page_offset(ids[start])?;
            read_exact_at(&self.file, dst[start..end].as_flattened_mut(), offset)
                .map_err(|error| self.page_io_error("read", ids[start], offset, error))?;
            start = end;
        }
        Ok(())
    }

    /// Writes `pages` to `ids`, coalescing contiguous ascending page runs.
    ///
    /// Lengths must match and every page id is validated before any I/O. The
    /// batch may arrive in any order; writes are sorted into contiguous page
    /// runs issued as single positioned writes. Duplicate page ids are applied
    /// in request order, so the last occurrence wins.
    pub fn write_pages(
        &self,
        ids: &[PageId],
        pages: &[[u8; PAGE_SIZE]],
    ) -> Result<(), StorageError> {
        self.write_pages_counted(ids, pages).map(|_| ())
    }

    /// Counted variant of [`Self::write_pages`] returning the number of distinct
    /// pages written for cache byte accounting.
    pub(crate) fn write_pages_counted(
        &self,
        ids: &[PageId],
        pages: &[[u8; PAGE_SIZE]],
    ) -> Result<usize, StorageError> {
        if ids.len() != pages.len() {
            return Err(StorageError::InvalidArgument(format!(
                "write_pages received {} page ids for {} pages",
                ids.len(),
                pages.len()
            )));
        }
        for &id in ids {
            self.validate_page(id)?;
        }
        if ids.is_empty() {
            return Ok(0);
        }
        if ids.windows(2).all(|pair| pair[0].0 < pair[1].0) {
            self.write_ordered_runs(ids, pages)?;
            return Ok(ids.len());
        }
        let mut order: Vec<usize> = (0..ids.len()).collect();
        order.sort_by_key(|&index| ids[index].0);
        let mut unique: Vec<(PageId, usize)> = Vec::with_capacity(order.len());
        for index in order {
            let id = ids[index];
            match unique.last_mut() {
                Some(last) if last.0 == id => last.1 = index,
                _ => unique.push((id, index)),
            }
        }
        let unique_count = unique.len();
        let mut run_buf: Vec<u8> = Vec::new();
        let mut start = 0usize;
        while start < unique.len() {
            let mut end = start + 1;
            while end < unique.len() && unique[end - 1].0.0.checked_add(1) == Some(unique[end].0.0)
            {
                end += 1;
            }
            let run_len = end - start;
            let first = unique[start].1;
            let offset = self.page_offset(unique[start].0)?;
            if run_len == 1 {
                write_all_at(&self.file, &pages[first], offset)
                    .map_err(|error| self.page_io_error("write", unique[start].0, offset, error))?;
            } else if unique[start..end]
                .iter()
                .enumerate()
                .all(|(offset, &(_, index))| index == first + offset)
            {
                write_all_at(
                    &self.file,
                    pages[first..first + run_len].as_flattened(),
                    offset,
                )
                .map_err(|error| self.page_io_error("write", unique[start].0, offset, error))?;
            } else {
                run_buf.clear();
                run_buf.reserve(run_len * PAGE_SIZE);
                for &(_, index) in &unique[start..end] {
                    run_buf.extend_from_slice(&pages[index]);
                }
                write_all_at(&self.file, &run_buf, offset)
                    .map_err(|error| self.page_io_error("write", unique[start].0, offset, error))?;
            }
            start = end;
        }
        Ok(unique_count)
    }

    fn write_ordered_runs(
        &self,
        ids: &[PageId],
        pages: &[[u8; PAGE_SIZE]],
    ) -> Result<(), StorageError> {
        let mut start = 0usize;
        while start < ids.len() {
            let mut end = start + 1;
            while end < ids.len() && ids[end - 1].0.checked_add(1) == Some(ids[end].0) {
                end += 1;
            }
            let offset = self.page_offset(ids[start])?;
            write_all_at(&self.file, pages[start..end].as_flattened(), offset)
                .map_err(|error| self.page_io_error("write", ids[start], offset, error))?;
            start = end;
        }
        Ok(())
    }

    pub(crate) fn validate_page(&self, id: PageId) -> Result<(), StorageError> {
        if id.0 >= self.page_count {
            return Err(StorageError::PageNotFound(id.0));
        }
        Ok(())
    }

    fn page_offset(&self, id: PageId) -> Result<u64, StorageError> {
        self.validate_page(id)?;
        Ok(id.0 * PAGE_SIZE_U64)
    }

    fn page_io_error(
        &self,
        action: &str,
        id: PageId,
        offset: u64,
        error: io::Error,
    ) -> StorageError {
        StorageError::Io(format!(
            "failed to {action} page {} at offset {offset} in {}: {error}",
            id.0,
            self.path.display()
        ))
    }
}

fn io_error(path: &Path, action: &str, error: io::Error) -> StorageError {
    StorageError::Io(format!(
        "failed to {action} page file {}: {error}",
        path.display()
    ))
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;

    let mut filled = 0;
    while filled < buf.len() {
        match file.read_at(&mut buf[filled..], offset + filled as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected end of page file",
                ));
            }
            Ok(read) => filled += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;

    let mut written = 0;
    while written < buf.len() {
        match file.write_at(&buf[written..], offset + written as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write page file",
                ));
            }
            Ok(count) => written += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;

    let mut filled = 0;
    while filled < buf.len() {
        match file.seek_read(&mut buf[filled..], offset + filled as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected end of page file",
                ));
            }
            Ok(read) => filled += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;

    let mut written = 0;
    while written < buf.len() {
        match file.seek_write(&buf[written..], offset + written as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write page file",
                ));
            }
            Ok(count) => written += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}
