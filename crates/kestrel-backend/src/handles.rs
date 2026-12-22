// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use kestrel_backend_abi::{
    KestrelBuffer, KestrelContext, KestrelEvent, KestrelHostBuffer, KestrelPreparedWeight,
    KestrelStream,
};

use crate::error::BackendError;
use crate::ffi::{check_status, require_fn};
use crate::inner::{ContextInner, PluginInner};

#[derive(Debug)]
pub struct Context {
    pub(crate) inner: Arc<ContextInner>,
}

impl Context {
    pub(crate) fn from_raw(plugin: Arc<PluginInner>, raw: *mut KestrelContext) -> Self {
        Self {
            inner: Arc::new(ContextInner::new(plugin, raw)),
        }
    }

    /// Returns the raw plugin context handle.
    ///
    /// The handle is owned by this `Context` and stays valid until it is
    /// dropped. Extension wrappers pass it back to the plugin only while the
    /// context (and its plugin) are borrowed; callers must not retain it beyond
    /// that lifetime or use it after plugin release.
    pub fn raw_handle(&self) -> *mut KestrelContext {
        self.inner.raw()
    }
}

pub(crate) fn ensure_same_context(
    current: &Arc<ContextInner>,
    other: &Arc<ContextInner>,
    resource: &str,
) -> Result<(), BackendError> {
    if Arc::ptr_eq(current, other) {
        Ok(())
    } else {
        Err(BackendError::invalid_argument(format!(
            "{resource} belongs to a different backend context"
        )))
    }
}

#[derive(Debug)]
pub struct Buffer {
    inner: Arc<ContextInner>,
    raw: *mut KestrelBuffer,
    len: u64,
}

impl Buffer {
    pub(crate) fn new(inner: Arc<ContextInner>, raw: *mut KestrelBuffer, len: u64) -> Self {
        Self { inner, raw, len }
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns whether this buffer was allocated on `context`.
    pub fn belongs_to_context(&self, context: &Context) -> bool {
        Arc::ptr_eq(&self.inner, &context.inner)
    }

    /// Returns the raw plugin buffer handle.
    ///
    /// The handle is owned by this `Buffer` and valid until it is dropped.
    /// Extension callers must only pass it to operations on the owning context
    /// while the buffer is alive.
    pub fn raw_handle(&self) -> *mut KestrelBuffer {
        self.raw
    }

    pub(crate) fn raw(&self) -> *mut KestrelBuffer {
        self.raw
    }

    pub(crate) fn context_inner(&self) -> &Arc<ContextInner> {
        &self.inner
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(free) = self.inner.api().buffer_free
            && !self.raw.is_null()
        {
            // SAFETY: raw was returned by buffer_alloc on this context and is freed once
            // while the retained context Arc keeps the context alive.
            let _ = unsafe { free(self.raw) };
        }
    }
}

#[derive(Debug)]
pub struct HostBuffer {
    inner: Arc<ContextInner>,
    raw: *mut KestrelHostBuffer,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: HostBuffer owns a pinned host allocation with a stable pointer; the
// context Arc keeps the allocation protocol valid across threads, access only
// happens through `&self` (read-only slice) or exclusive `&mut self`, and the
// buffer carries no thread-affine device handle of its own.
unsafe impl Send for HostBuffer {}
// SAFETY: sharing `&HostBuffer` only exposes read-only slice access; mutable
// access requires `&mut HostBuffer`, so no data race is possible.
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    pub(crate) fn new(
        inner: Arc<ContextInner>,
        raw: *mut KestrelHostBuffer,
        ptr: *mut u8,
        len: usize,
    ) -> Self {
        Self {
            inner,
            raw,
            ptr,
            len,
        }
    }

    pub fn len(&self) -> u64 {
        self.len as u64
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: alloc_pinned_host validated ptr is non-null and len fits isize::MAX; the
        // memory stays valid until this HostBuffer is dropped and &self keeps it alive.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: same allocation guarantees as as_slice; &mut self guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        if let Some(free) = self.inner.api().pinned_host_free
            && !self.raw.is_null()
        {
            // SAFETY: raw was returned by pinned_host_alloc on this context and is freed
            // once while the retained context Arc keeps the context alive.
            let _ = unsafe { free(self.raw) };
        }
    }
}

#[derive(Debug)]
pub struct Stream {
    inner: Arc<ContextInner>,
    raw: *mut KestrelStream,
}

impl Stream {
    pub(crate) fn new(inner: Arc<ContextInner>, raw: *mut KestrelStream) -> Self {
        Self { inner, raw }
    }

    /// Returns the raw plugin stream handle.
    ///
    /// The handle is owned by this `Stream` and valid until it is dropped.
    /// Extension callers must only pass it to operations on its owning context
    /// while the stream is alive.
    pub fn raw_handle(&self) -> *mut KestrelStream {
        self.raw
    }

    pub(crate) fn raw(&self) -> *mut KestrelStream {
        self.raw
    }

    pub(crate) fn context_inner(&self) -> &Arc<ContextInner> {
        &self.inner
    }

    pub fn sync(&self) -> Result<(), BackendError> {
        let sync = require_fn(self.inner.api().stream_sync, "stream_sync")?;
        // SAFETY: raw is a live stream handle belonging to the live context.
        let status = unsafe { sync(self.raw) };
        check_status("stream_sync", status)
    }

    pub fn wait_event(&self, event: &Event) -> Result<(), BackendError> {
        ensure_same_context(&self.inner, event.context_inner(), "event")?;
        let wait = require_fn(self.inner.api().stream_wait_event, "stream_wait_event")?;
        // SAFETY: both handles are live and verified to belong to the same context.
        let status = unsafe { wait(self.raw, event.raw()) };
        check_status("stream_wait_event", status)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Some(destroy) = self.inner.api().stream_destroy
            && !self.raw.is_null()
        {
            // SAFETY: raw was returned by stream_create on this context and is destroyed
            // once while the retained context Arc keeps the context alive.
            let _ = unsafe { destroy(self.raw) };
        }
    }
}

#[derive(Debug)]
pub struct Event {
    inner: Arc<ContextInner>,
    raw: *mut KestrelEvent,
}

impl Event {
    pub(crate) fn new(inner: Arc<ContextInner>, raw: *mut KestrelEvent) -> Self {
        Self { inner, raw }
    }

    pub(crate) fn raw(&self) -> *mut KestrelEvent {
        self.raw
    }

    fn context_inner(&self) -> &Arc<ContextInner> {
        &self.inner
    }

    pub fn record(&self, stream: &Stream) -> Result<(), BackendError> {
        ensure_same_context(&self.inner, stream.context_inner(), "stream")?;
        let record = require_fn(self.inner.api().event_record, "event_record")?;
        // SAFETY: event and stream are live handles verified to belong to the same context.
        let status = unsafe { record(self.raw, stream.raw()) };
        check_status("event_record", status)
    }

    pub fn elapsed_ns(&self, end: &Event) -> Result<u64, BackendError> {
        ensure_same_context(&self.inner, end.context_inner(), "event")?;
        let elapsed = require_fn(self.inner.api().event_elapsed_ns, "event_elapsed_ns")?;
        let mut out_ns: u64 = 0;
        // SAFETY: start/end are live events in the same context and out_ns is a valid pointer.
        let status = unsafe { elapsed(self.raw, end.raw(), &mut out_ns) };
        check_status("event_elapsed_ns", status)?;
        Ok(out_ns)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Some(destroy) = self.inner.api().event_destroy
            && !self.raw.is_null()
        {
            // SAFETY: raw was returned by event_create on this context and is destroyed
            // once while the retained context Arc keeps the context alive.
            let _ = unsafe { destroy(self.raw) };
        }
    }
}

#[derive(Debug)]
pub struct PreparedWeight {
    inner: Arc<ContextInner>,
    raw: *mut KestrelPreparedWeight,
    shape: Option<[u64; 2]>,
}

impl PreparedWeight {
    #[cfg(test)]
    pub(crate) fn new(inner: Arc<ContextInner>, raw: *mut KestrelPreparedWeight) -> Self {
        Self {
            inner,
            raw,
            shape: None,
        }
    }

    pub(crate) fn new_with_shape(
        inner: Arc<ContextInner>,
        raw: *mut KestrelPreparedWeight,
        shape: [u64; 2],
    ) -> Self {
        Self {
            inner,
            raw,
            shape: Some(shape),
        }
    }

    pub(crate) fn raw(&self) -> *mut KestrelPreparedWeight {
        self.raw
    }

    /// Returns whether this prepared weight was created on `context`.
    pub fn belongs_to_context(&self, context: &Context) -> bool {
        Arc::ptr_eq(&self.inner, &context.inner)
    }

    /// Returns the raw plugin prepared-weight handle.
    ///
    /// The handle is owned by this `PreparedWeight` and valid until it is
    /// dropped. Extension callers must only pass it to operations on the
    /// owning context while the weight is alive.
    pub fn raw_handle(&self) -> *mut KestrelPreparedWeight {
        self.raw
    }

    /// Logical matrix dimensions recorded when this weight was prepared.
    pub fn shape(&self) -> Option<&[u64; 2]> {
        self.shape.as_ref()
    }

    pub(crate) fn context_inner(&self) -> &Arc<ContextInner> {
        &self.inner
    }
}

impl Drop for PreparedWeight {
    fn drop(&mut self) {
        if let Some(destroy) = self.inner.api().prepared_weight_destroy
            && !self.raw.is_null()
        {
            // SAFETY: raw was returned by prepare_weight on this context and is destroyed
            // once while the retained context Arc keeps the context alive.
            let _ = unsafe { destroy(self.raw) };
        }
    }
}

#[cfg(test)]
pub(crate) fn test_buffer(len: u64) -> Buffer {
    let raw = std::ptr::NonNull::<KestrelBuffer>::dangling().as_ptr();
    Buffer::new(ContextInner::for_test(), raw, len)
}
