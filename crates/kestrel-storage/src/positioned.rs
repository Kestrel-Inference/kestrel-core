// SPDX-License-Identifier: Apache-2.0

//! Cross-platform positioned file reads shared by storage consumers.

use std::fs::File;
use std::io;

/// Reads exactly `buf.len()` bytes from `file` starting at `offset`.
///
/// Partial reads and `Interrupted` errors are retried. Returns
/// `io::ErrorKind::UnexpectedEof` when the file ends before `buf` is filled
/// and `io::ErrorKind::InvalidInput` when the positioned offset overflows.
pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;

        read_exact_at_with(buf, offset, |dst, position| file.read_at(dst, position))
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;

        read_exact_at_with(buf, offset, |dst, position| file.seek_read(dst, position))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positioned file reads are unsupported on this platform",
        ))
    }
}

#[cfg(any(unix, windows))]
fn read_exact_at_with(
    buf: &mut [u8],
    offset: u64,
    mut read_at: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
) -> io::Result<()> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let position = read_position(offset, filled)?;
        match read_at(&mut buf[filled..], position) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected end of file",
                ));
            }
            Ok(read) => filled += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(any(unix, windows))]
fn read_position(offset: u64, filled: usize) -> io::Result<u64> {
    let filled = u64::try_from(filled)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "read offset overflows"))?;
    offset
        .checked_add(filled)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "read offset overflows"))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::ErrorKind;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::read_exact_at;

    static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(contents: &[u8]) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let id = NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "kestrel-storage-positioned-test-{}-{nanos}-{id}",
                std::process::id()
            ));
            fs::write(&path, contents).expect("write temporary file");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    #[test]
    fn read_exact_at_reads_from_offset_and_reports_eof() {
        let temp = TempFile::new(b"0123456789");
        let file = fs::File::open(temp.path()).expect("open temporary file");
        let mut buf = [0u8; 4];
        read_exact_at(&file, &mut buf, 3).expect("read from offset");
        assert_eq!(&buf, b"3456");
        let mut tail = [0u8; 2];
        read_exact_at(&file, &mut tail, 8).expect("read tail");
        assert_eq!(&tail, b"89");
        let mut past = [0u8; 1];
        let error = read_exact_at(&file, &mut past, 10).expect_err("read past eof");
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
        let mut crossing = [0u8; 2];
        let error = read_exact_at(&file, &mut crossing, 9).expect_err("read across eof");
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    }
}
