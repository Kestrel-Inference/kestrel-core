use std::collections::{HashSet, VecDeque};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};

use crate::error::StorageError;
use crate::page_file::{PageFile, PageId};
use crate::page_io::{PageIoBatch, PageIoCompletion};
use crate::page_io_handle::{CompletionState, PageIoHandle};
use crate::page_io_worker::{WorkerHooks, WorkerJob, worker_main};

const WORKER_THREAD_NAME: &str = "kestrel-storage-page-io";

/// Bounded worker-thread page I/O engine.
///
/// Accepted batches run one at a time in submission order, and each batch keeps
/// its push order, so reads and writes to the same page have deterministic order.
#[derive(Debug)]
pub struct AsyncPageIoEngine {
    file: Arc<PageFile>,
    queue_capacity: usize,
    queue: Mutex<QueueState>,
    pending_prefetch: Arc<Mutex<HashSet<PageId>>>,
    worker: Option<JoinHandle<()>>,
}

#[derive(Debug)]
struct QueueState {
    sender: Option<SyncSender<WorkerJob>>,
    next_sequence: u64,
    submitted: VecDeque<PageIoHandle>,
}

impl AsyncPageIoEngine {
    /// Creates an engine owning `file` with a bounded submission queue.
    pub fn new(file: PageFile, queue_capacity: usize) -> Result<Self, StorageError> {
        Self::spawn(Arc::new(file), queue_capacity, WorkerHooks::default())
    }

    /// Creates an engine sharing a cloneable file handle with the caller.
    pub fn with_shared(file: Arc<PageFile>, queue_capacity: usize) -> Result<Self, StorageError> {
        Self::spawn(file, queue_capacity, WorkerHooks::default())
    }

    fn spawn(
        file: Arc<PageFile>,
        queue_capacity: usize,
        hooks: WorkerHooks,
    ) -> Result<Self, StorageError> {
        if queue_capacity == 0 {
            return Err(StorageError::InvalidArgument(String::from(
                "async page I/O queue capacity must be at least 1",
            )));
        }
        let (sender, receiver) = sync_channel::<WorkerJob>(queue_capacity);
        let pending_prefetch = Arc::new(Mutex::new(HashSet::new()));
        let worker_file = Arc::clone(&file);
        let worker_pending = Arc::clone(&pending_prefetch);
        let worker = thread::Builder::new()
            .name(String::from(WORKER_THREAD_NAME))
            .spawn(move || worker_main(receiver, worker_file, worker_pending, hooks))
            .map_err(|error| {
                StorageError::Io(format!(
                    "failed to spawn async page I/O worker thread: {error}"
                ))
            })?;
        Ok(Self {
            file,
            queue_capacity,
            queue: Mutex::new(QueueState {
                sender: Some(sender),
                next_sequence: 0,
                submitted: VecDeque::new(),
            }),
            pending_prefetch,
            worker: Some(worker),
        })
    }

    pub fn file(&self) -> &PageFile {
        self.file.as_ref()
    }

    pub fn shared_file(&self) -> Arc<PageFile> {
        Arc::clone(&self.file)
    }

    /// Clones and queues a batch, returning a handle for its completions.
    ///
    /// A full queue returns [`StorageError::QueueFull`] without enqueuing;
    /// submissions after shutdown return [`StorageError::Shutdown`].
    pub fn submit(&self, batch: &PageIoBatch) -> Result<PageIoHandle, StorageError> {
        let mut queue = lock_unpoisoned(&self.queue);
        if queue.sender.is_none() {
            return Err(StorageError::Shutdown);
        }
        if batch.is_empty() {
            return self.complete_now(&mut queue, Vec::new());
        }
        self.enqueue(&mut queue, batch.clone(), None)
    }

    /// Queues reads for pages not already pending in an earlier prefetch.
    ///
    /// Duplicate ids are collapsed in request order; pages already tracked by an
    /// in-flight prefetch are skipped. The returned handle contains completions
    /// only for newly scheduled pages.
    pub fn prefetch(&self, ids: &[PageId]) -> Result<PageIoHandle, StorageError> {
        let mut queue = lock_unpoisoned(&self.queue);
        if queue.sender.is_none() {
            return Err(StorageError::Shutdown);
        }
        let mut new_pages = Vec::new();
        {
            let mut pending = lock_unpoisoned(&self.pending_prefetch);
            for &page in ids {
                if pending.insert(page) {
                    new_pages.push(page);
                }
            }
        }
        if new_pages.is_empty() {
            return self.complete_now(&mut queue, Vec::new());
        }
        let mut batch = PageIoBatch::new();
        for &page in &new_pages {
            batch.push_read(page);
        }
        self.enqueue(&mut queue, batch, Some(new_pages))
    }

    /// Removes and returns completed submissions in submission order.
    ///
    /// Stops at the first submission that is still pending.
    pub fn poll_completed(&self) -> Vec<Result<Vec<PageIoCompletion>, StorageError>> {
        let mut queue = lock_unpoisoned(&self.queue);
        let mut completed = Vec::new();
        while let Some(result) = queue.submitted.front().and_then(PageIoHandle::poll) {
            completed.push(result);
            queue.submitted.pop_front();
        }
        completed
    }

    /// Waits for all submissions tracked before this call, in submission order.
    pub fn wait_all(&self) -> Vec<Result<Vec<PageIoCompletion>, StorageError>> {
        let handles: Vec<PageIoHandle> = {
            let mut queue = lock_unpoisoned(&self.queue);
            queue.submitted.drain(..).collect()
        };
        handles.into_iter().map(|handle| handle.wait()).collect()
    }

    /// Rejects new submissions, drains queued jobs, and joins the worker.
    pub fn shutdown(&mut self) -> Result<(), StorageError> {
        {
            let mut queue = lock_unpoisoned(&self.queue);
            queue.sender.take();
        }
        let Some(worker) = self.worker.take() else {
            return Ok(());
        };
        worker
            .join()
            .map_err(|_| StorageError::Io(String::from("async page I/O worker thread panicked")))
    }

    fn enqueue(
        &self,
        queue: &mut QueueState,
        batch: PageIoBatch,
        prefetch_pages: Option<Vec<PageId>>,
    ) -> Result<PageIoHandle, StorageError> {
        let Some(sender) = queue.sender.as_ref() else {
            self.rollback_prefetch(prefetch_pages);
            return Err(StorageError::Shutdown);
        };
        let sequence = queue.next_sequence;
        let Some(next_sequence) = sequence.checked_add(1) else {
            self.rollback_prefetch(prefetch_pages);
            return Err(sequence_overflow_error());
        };
        let state = CompletionState::pending();
        let handle = PageIoHandle::new(sequence, Arc::clone(&state));
        let job = WorkerJob {
            batch,
            completion: state,
            prefetch_pages,
        };
        match sender.try_send(job) {
            Ok(()) => {
                queue.next_sequence = next_sequence;
                queue.submitted.push_back(handle.clone());
                Ok(handle)
            }
            Err(TrySendError::Full(job)) => {
                self.rollback_prefetch(job.prefetch_pages);
                Err(StorageError::QueueFull {
                    capacity: self.queue_capacity,
                })
            }
            Err(TrySendError::Disconnected(job)) => {
                self.rollback_prefetch(job.prefetch_pages);
                Err(StorageError::Io(String::from(
                    "async page I/O worker channel is disconnected",
                )))
            }
        }
    }

    fn complete_now(
        &self,
        queue: &mut QueueState,
        result: Vec<PageIoCompletion>,
    ) -> Result<PageIoHandle, StorageError> {
        if queue.sender.is_none() {
            return Err(StorageError::Shutdown);
        }
        let sequence = queue.next_sequence;
        let Some(next_sequence) = sequence.checked_add(1) else {
            return Err(sequence_overflow_error());
        };
        queue.next_sequence = next_sequence;
        let handle = PageIoHandle::completed(sequence, Ok(result));
        queue.submitted.push_back(handle.clone());
        Ok(handle)
    }

    fn rollback_prefetch(&self, pages: Option<Vec<PageId>>) {
        let Some(pages) = pages else {
            return;
        };
        let mut pending = lock_unpoisoned(&self.pending_prefetch);
        for page in pages {
            pending.remove(&page);
        }
    }

    #[cfg(test)]
    fn new_paused(
        file: PageFile,
        queue_capacity: usize,
    ) -> Result<(Self, Arc<crate::page_io_worker::TestGate>), StorageError> {
        let (hooks, gate) = WorkerHooks::paused();
        let engine = Self::spawn(Arc::new(file), queue_capacity, hooks)?;
        Ok((engine, gate))
    }
}

impl Drop for AsyncPageIoEngine {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn sequence_overflow_error() -> StorageError {
    StorageError::Capacity(String::from("async page I/O submission sequence overflow"))
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page_file::PAGE_SIZE;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_FILE: AtomicU64 = AtomicU64::new(1);

    struct TempPath {
        path: PathBuf,
    }

    impl TempPath {
        fn new(label: &str) -> Self {
            let sequence = NEXT_TEMP_FILE.fetch_add(1, Ordering::Relaxed);
            let name = format!(
                "kestrel-storage-async-{}-{label}-{sequence}.pages",
                std::process::id()
            );
            Self {
                path: std::env::temp_dir().join(name),
            }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempPath {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    fn page(fill: u8) -> [u8; PAGE_SIZE] {
        [fill; PAGE_SIZE]
    }

    fn seeded_file(temp: &TempPath, count: u64, fills: &[u8]) -> PageFile {
        let file = PageFile::create(temp.path(), count).expect("create page file");
        let ids: Vec<PageId> = (0..u64::try_from(fills.len()).expect("len fits u64"))
            .map(PageId)
            .collect();
        let pages: Vec<[u8; PAGE_SIZE]> = fills.iter().map(|&fill| page(fill)).collect();
        file.write_pages(&ids, &pages).expect("seed pages");
        file
    }

    #[test]
    fn queue_full_backpressures_accepted_batches_and_poll_is_nonblocking() {
        let temp = TempPath::new("queue-full");
        let file = seeded_file(&temp, 3, &[0x10, 0x20, 0x30]);
        let (engine, gate) = AsyncPageIoEngine::new_paused(file, 2).expect("paused engine");

        let mut first = PageIoBatch::new();
        first.push_read(PageId(0));
        let handle0 = engine.submit(&first).expect("submit first batch");
        gate.wait_until_entered();
        assert!(
            handle0.poll().is_none(),
            "paused worker keeps batch pending"
        );
        assert!(!handle0.is_complete());

        let mut second = PageIoBatch::new();
        second.push_read(PageId(1));
        let handle1 = engine.submit(&second).expect("submit second batch");
        let mut third = PageIoBatch::new();
        third.push_read(PageId(2));
        let handle2 = engine.submit(&third).expect("submit third batch");
        assert_eq!(handle0.sequence(), 0);
        assert_eq!(handle1.sequence(), 1);
        assert_eq!(handle2.sequence(), 2);

        let error = engine.submit(&third).expect_err("full queue must reject");
        assert_eq!(error, StorageError::QueueFull { capacity: 2 });

        gate.release();
        let results = engine.wait_all();
        assert_eq!(results.len(), 3);
        assert_eq!(
            results[0].as_ref().expect("first result"),
            &vec![PageIoCompletion::Read {
                page: PageId(0),
                data: Arc::new(page(0x10)),
            }]
        );
        assert_eq!(
            results[1].as_ref().expect("second result"),
            &vec![PageIoCompletion::Read {
                page: PageId(1),
                data: Arc::new(page(0x20)),
            }]
        );
        assert_eq!(
            results[2].as_ref().expect("third result"),
            &vec![PageIoCompletion::Read {
                page: PageId(2),
                data: Arc::new(page(0x30)),
            }]
        );
        assert_eq!(
            handle0.poll().expect("completed handle poll"),
            Ok(vec![PageIoCompletion::Read {
                page: PageId(0),
                data: Arc::new(page(0x10)),
            }])
        );
    }

    #[test]
    fn prefetch_dedups_pages_pending_in_an_in_flight_prefetch() {
        let temp = TempPath::new("prefetch-dedup");
        let file = seeded_file(&temp, 3, &[0x40, 0x50, 0x60]);
        let (engine, gate) = AsyncPageIoEngine::new_paused(file, 4).expect("paused engine");

        let first = engine
            .prefetch(&[PageId(0), PageId(1)])
            .expect("first prefetch");
        gate.wait_until_entered();
        let second = engine
            .prefetch(&[PageId(1), PageId(2), PageId(2)])
            .expect("second prefetch");
        assert_eq!(first.sequence(), 0);
        assert_eq!(second.sequence(), 1);

        gate.release();
        assert_eq!(
            first.wait().expect("first completions"),
            vec![
                PageIoCompletion::Read {
                    page: PageId(0),
                    data: Arc::new(page(0x40)),
                },
                PageIoCompletion::Read {
                    page: PageId(1),
                    data: Arc::new(page(0x50)),
                },
            ]
        );
        assert_eq!(
            second.wait().expect("second completions"),
            vec![PageIoCompletion::Read {
                page: PageId(2),
                data: Arc::new(page(0x60)),
            }]
        );
    }

    #[test]
    fn poll_completed_stops_at_the_first_pending_submission() {
        let temp = TempPath::new("ordered-poll");
        let file = seeded_file(&temp, 1, &[0x70]);
        let (engine, gate) = AsyncPageIoEngine::new_paused(file, 4).expect("paused engine");

        let mut first = PageIoBatch::new();
        first.push_read(PageId(0));
        let pending = engine.submit(&first).expect("submit pending batch");
        gate.wait_until_entered();
        let immediate = engine
            .submit(&PageIoBatch::new())
            .expect("submit empty batch");
        assert!(immediate.is_complete());
        assert!(engine.poll_completed().is_empty());

        gate.release();
        let results = engine.wait_all();
        assert_eq!(results.len(), 2);
        assert!(results[0].is_ok());
        assert_eq!(results[1], Ok(Vec::new()));
        assert!(pending.is_complete());
    }

    #[test]
    fn shutdown_drains_in_flight_and_queued_work() {
        let temp = TempPath::new("shutdown-drain");
        let file = seeded_file(&temp, 2, &[0x81, 0x82]);
        let (mut engine, gate) = AsyncPageIoEngine::new_paused(file, 4).expect("paused engine");

        let mut first_batch = PageIoBatch::new();
        first_batch.push_read(PageId(0));
        let first = engine.submit(&first_batch).expect("submit first");
        gate.wait_until_entered();
        let mut second_batch = PageIoBatch::new();
        second_batch.push_read(PageId(1));
        let second = engine.submit(&second_batch).expect("submit second");

        let releaser = {
            let gate = Arc::clone(&gate);
            thread::spawn(move || gate.release())
        };
        engine.shutdown().expect("shutdown joins drained worker");
        releaser.join().expect("join releaser");

        assert_eq!(
            first.wait().expect("first drained result"),
            vec![PageIoCompletion::Read {
                page: PageId(0),
                data: Arc::new(page(0x81)),
            }]
        );
        assert_eq!(
            second.wait().expect("second drained result"),
            vec![PageIoCompletion::Read {
                page: PageId(1),
                data: Arc::new(page(0x82)),
            }]
        );
        assert_eq!(engine.shutdown(), Ok(()));
        let mut late = PageIoBatch::new();
        late.push_read(PageId(0));
        let error = engine.submit(&late).expect_err("submit after shutdown");
        assert_eq!(error, StorageError::Shutdown);
        let error = engine
            .prefetch(&[PageId(0)])
            .expect_err("prefetch after shutdown");
        assert_eq!(error, StorageError::Shutdown);
    }

    #[test]
    fn drop_drains_work_pending_behind_a_blocked_worker() {
        let temp = TempPath::new("drop-drain");
        let file = seeded_file(&temp, 1, &[0x91]);
        let (engine, gate) = AsyncPageIoEngine::new_paused(file, 4).expect("paused engine");

        let mut batch = PageIoBatch::new();
        batch.push_read(PageId(0));
        let handle = engine.submit(&batch).expect("submit read");
        gate.wait_until_entered();
        let mut queued = PageIoBatch::new();
        queued.push_write(PageId(0), page(0x92));
        let write = engine.submit(&queued).expect("submit write");

        let releaser = {
            let gate = Arc::clone(&gate);
            thread::spawn(move || gate.release())
        };
        drop(engine);
        releaser.join().expect("join releaser");

        assert_eq!(
            handle.wait().expect("read drained"),
            vec![PageIoCompletion::Read {
                page: PageId(0),
                data: Arc::new(page(0x91)),
            }]
        );
        assert_eq!(
            write.wait().expect("write drained"),
            vec![PageIoCompletion::Write { page: PageId(0) }]
        );
    }
}
