use std::collections::HashSet;
#[cfg(test)]
use std::sync::Condvar;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, PoisonError};

use crate::page_file::{PageFile, PageId};
use crate::page_io::PageIoBatch;
use crate::page_io_handle::CompletionState;

pub(crate) struct WorkerJob {
    pub(crate) batch: PageIoBatch,
    pub(crate) completion: Arc<CompletionState>,
    pub(crate) prefetch_pages: Option<Vec<PageId>>,
}

#[derive(Default)]
pub(crate) struct WorkerHooks {
    #[cfg(test)]
    gate: Option<Arc<TestGate>>,
}

impl WorkerHooks {
    fn before_job(&self) {
        #[cfg(test)]
        if let Some(gate) = &self.gate {
            gate.wait_while_held();
        }
    }

    #[cfg(test)]
    pub(crate) fn paused() -> (Self, Arc<TestGate>) {
        let gate = Arc::new(TestGate::new());
        (
            Self {
                gate: Some(Arc::clone(&gate)),
            },
            gate,
        )
    }
}

pub(crate) fn worker_main(
    receiver: Receiver<WorkerJob>,
    file: Arc<PageFile>,
    pending_prefetch: Arc<Mutex<HashSet<PageId>>>,
    hooks: WorkerHooks,
) {
    for job in receiver {
        hooks.before_job();
        let result = job.batch.execute(&file);
        if let Some(pages) = job.prefetch_pages {
            let mut pending = pending_prefetch
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for page in pages {
                pending.remove(&page);
            }
        }
        job.completion.complete(result);
    }
}

#[cfg(test)]
#[derive(Debug)]
pub(crate) struct TestGate {
    state: Mutex<GateState>,
    condvar: Condvar,
}

#[cfg(test)]
#[derive(Debug)]
struct GateState {
    held: bool,
    entered: bool,
}

#[cfg(test)]
impl TestGate {
    fn new() -> Self {
        Self {
            state: Mutex::new(GateState {
                held: true,
                entered: false,
            }),
            condvar: Condvar::new(),
        }
    }

    pub(crate) fn wait_until_entered(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while !state.entered {
            state = self
                .condvar
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    pub(crate) fn release(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.held = false;
        self.condvar.notify_all();
    }

    fn wait_while_held(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !state.held {
            return;
        }
        state.entered = true;
        self.condvar.notify_all();
        while state.held {
            state = self
                .condvar
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}
