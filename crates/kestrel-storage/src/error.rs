use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageError {
    Io(String),
    InvalidArgument(String),
    PageNotFound(u64),
    Capacity(String),
    QueueFull { capacity: usize },
    Shutdown,
}

impl fmt::Display for StorageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(message) => write!(formatter, "storage I/O error: {message}"),
            Self::InvalidArgument(message) => {
                write!(formatter, "invalid storage argument: {message}")
            }
            Self::PageNotFound(page) => write!(formatter, "storage page not found: {page}"),
            Self::Capacity(message) => write!(formatter, "storage capacity error: {message}"),
            Self::QueueFull { capacity } => {
                write!(formatter, "storage I/O queue full at capacity {capacity}")
            }
            Self::Shutdown => write!(formatter, "storage I/O engine is shut down"),
        }
    }
}

impl std::error::Error for StorageError {}
