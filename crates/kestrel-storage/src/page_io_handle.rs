use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use crate::error::StorageError;
use crate::page_io::PageIoCompletion;

#[derive(Debug)]
enum CompletionStatus {
    Pending,
    Completed(Result<Vec<PageIoCompletion>, StorageError>),
}

#[derive(Debug)]
pub(crate) struct CompletionState {
    status: Mutex<CompletionStatus>,
    ready: Condvar,
}

impl CompletionState {
    pub(crate) fn pending() -> Arc<Self> {
        Arc::new(Self {
            status: Mutex::new(CompletionStatus::Pending),
            ready: Condvar::new(),
        })
    }

    pub(crate) fn complete(&self, result: Result<Vec<PageIoCompletion>, StorageError>) {
        let mut status = lock_unpoisoned(&self.status);
        *status = CompletionStatus::Completed(result);
        drop(status);
        self.ready.notify_all();
    }
}

/// Completion handle for an asynchronous page I/O submission.
#[derive(Debug, Clone)]
pub struct PageIoHandle {
    sequence: u64,
    state: Arc<CompletionState>,
}

impl PageIoHandle {
    pub(crate) fn new(sequence: u64, state: Arc<CompletionState>) -> Self {
        Self { sequence, state }
    }

    pub(crate) fn completed(
        sequence: u64,
        result: Result<Vec<PageIoCompletion>, StorageError>,
    ) -> Self {
        let state = CompletionState::pending();
        state.complete(result);
        Self::new(sequence, state)
    }

    /// Global submission sequence assigned by the owning engine.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    pub fn is_complete(&self) -> bool {
        matches!(
            *lock_unpoisoned(&self.state.status),
            CompletionStatus::Completed(_)
        )
    }

    /// Returns the batch result without blocking, or `None` while pending.
    pub fn poll(&self) -> Option<Result<Vec<PageIoCompletion>, StorageError>> {
        match &*lock_unpoisoned(&self.state.status) {
            CompletionStatus::Pending => None,
            CompletionStatus::Completed(result) => Some(result.clone()),
        }
    }

    /// Blocks until the worker settles the batch.
    pub fn wait(&self) -> Result<Vec<PageIoCompletion>, StorageError> {
        let mut status = lock_unpoisoned(&self.state.status);
        loop {
            match &*status {
                CompletionStatus::Pending => {
                    status = wait_unpoisoned(&self.state.ready, status);
                }
                CompletionStatus::Completed(result) => return result.clone(),
            }
        }
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn wait_unpoisoned<'a, T>(condvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    condvar.wait(guard).unwrap_or_else(PoisonError::into_inner)
}
