// SPDX-License-Identifier: Apache-2.0

use std::ptr::null_mut;
use std::sync::Arc;

use kestrel_backend_abi::KestrelGraph;

use crate::error::BackendError;
use crate::ffi::{check_status, require_optional_fn};
use crate::handles::{Context, Stream, ensure_same_context};
use crate::inner::ContextInner;

/// Plugin-owned captured graph handle returned by [`Context::stream_end_capture`].
///
/// The handle is destroyed on drop (or explicitly with [`Graph::destroy`]) via
/// the optional graph entries. It must not outlive its context.
#[derive(Debug)]
pub struct Graph {
    inner: Arc<ContextInner>,
    raw: *mut KestrelGraph,
}

impl Graph {
    pub(crate) fn new(inner: Arc<ContextInner>, raw: *mut KestrelGraph) -> Self {
        Self { inner, raw }
    }

    /// Returns whether this graph was captured on `context`.
    pub fn belongs_to_context(&self, context: &Context) -> bool {
        Arc::ptr_eq(&self.inner, &context.inner)
    }

    /// Returns the raw plugin graph handle.
    ///
    /// Extension callers must only pass it to operations on the owning context
    /// while the graph is alive.
    pub fn raw_handle(&self) -> *mut KestrelGraph {
        self.raw
    }

    pub(crate) fn raw(&self) -> *mut KestrelGraph {
        self.raw
    }

    pub(crate) fn context_inner(&self) -> &Arc<ContextInner> {
        &self.inner
    }

    /// Destroys the graph and surfaces the plugin status.
    ///
    /// Consumes the handle so the drop implementation does not release it twice.
    pub fn destroy(mut self) -> Result<(), BackendError> {
        let raw = std::mem::replace(&mut self.raw, null_mut());
        destroy_graph(&self.inner, raw)
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = destroy_graph(&self.inner, self.raw);
        }
    }
}

fn destroy_graph(inner: &ContextInner, raw: *mut KestrelGraph) -> Result<(), BackendError> {
    let destroy = require_optional_fn(inner.api().graph_destroy, "graph_destroy")?;
    // SAFETY: raw was returned by stream_end_capture on this context and is released once
    // while the retained context Arc keeps the context alive.
    let status = unsafe { destroy(raw) };
    check_status("graph_destroy", status)
}

impl Context {
    /// Begins recording subsequent operations on `stream` into a graph instead
    /// of executing them.
    pub fn stream_begin_capture(&self, stream: &Stream) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        let begin = require_optional_fn(
            self.inner.api().stream_begin_capture,
            "stream_begin_capture",
        )?;
        // SAFETY: context and stream are live handles belonging to the same context.
        let status = unsafe { begin(self.inner.raw(), stream.raw()) };
        check_status("stream_begin_capture", status)
    }

    /// Ends capture on `stream` and returns a replayable RAII graph handle.
    pub fn stream_end_capture(&self, stream: &Stream) -> Result<Graph, BackendError> {
        self.validate_stream(stream)?;
        let end = require_optional_fn(self.inner.api().stream_end_capture, "stream_end_capture")?;
        let mut raw = null_mut();
        // SAFETY: context and stream are live same-context handles and raw is a valid out
        // pointer; the plugin writes NULL on failure.
        let status = unsafe { end(self.inner.raw(), stream.raw(), &mut raw) };
        check_status("stream_end_capture", status)?;
        if raw.is_null() {
            return Err(BackendError::abi(
                "stream_end_capture returned a null graph",
            ));
        }
        Ok(Graph::new(Arc::clone(&self.inner), raw))
    }

    /// Replays `graph` asynchronously on `stream`.
    pub fn graph_launch(&self, stream: &Stream, graph: &Graph) -> Result<(), BackendError> {
        self.validate_stream(stream)?;
        ensure_same_context(&self.inner, graph.context_inner(), "graph")?;
        let launch = require_optional_fn(self.inner.api().graph_launch, "graph_launch")?;
        // SAFETY: stream and graph are live handles verified to belong to this context.
        let status = unsafe { launch(self.inner.raw(), stream.raw(), graph.raw()) };
        check_status("graph_launch", status)
    }

    /// Destroys `graph`, returning an error if it belongs to another context or
    /// the plugin reports a destroy failure.
    pub fn graph_destroy(&self, graph: Graph) -> Result<(), BackendError> {
        ensure_same_context(&self.inner, graph.context_inner(), "graph")?;
        graph.destroy()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::ptr::NonNull;
    use std::sync::Arc;

    use kestrel_backend_abi::{
        KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_OK, KestrelBackendApi,
        KestrelContext, KestrelGraph, KestrelStatus, KestrelStream,
    };

    use super::Graph;
    use crate::error::BackendError;
    use crate::handles::{Context, Stream};
    use crate::inner::ContextInner;

    thread_local! {
        static BEGIN_CALLS: Cell<u32> = const { Cell::new(0) };
        static END_CALLS: Cell<u32> = const { Cell::new(0) };
        static LAUNCH_CALLS: Cell<u32> = const { Cell::new(0) };
        static DESTROY_CALLS: Cell<u32> = const { Cell::new(0) };
        static LAST_STREAM: Cell<usize> = const { Cell::new(0) };
        static LAST_GRAPH: Cell<usize> = const { Cell::new(0) };
        static END_RESULT: Cell<KestrelStatus> = const { Cell::new(KESTREL_OK) };
        static END_GRAPH: Cell<usize> = const { Cell::new(0) };
        static DESTROY_RESULT: Cell<KestrelStatus> = const { Cell::new(KESTREL_OK) };
    }

    fn reset_state() {
        BEGIN_CALLS.with(|value| value.set(0));
        END_CALLS.with(|value| value.set(0));
        LAUNCH_CALLS.with(|value| value.set(0));
        DESTROY_CALLS.with(|value| value.set(0));
        LAST_STREAM.with(|value| value.set(0));
        LAST_GRAPH.with(|value| value.set(0));
        END_RESULT.with(|value| value.set(KESTREL_OK));
        END_GRAPH.with(|value| value.set(0));
        DESTROY_RESULT.with(|value| value.set(KESTREL_OK));
    }

    fn fake_graph() -> *mut KestrelGraph {
        NonNull::<KestrelGraph>::dangling().as_ptr()
    }

    unsafe extern "C" fn stub_begin(
        _context: *mut KestrelContext,
        stream: *mut KestrelStream,
    ) -> KestrelStatus {
        BEGIN_CALLS.with(|value| value.set(value.get() + 1));
        LAST_STREAM.with(|value| value.set(stream as usize));
        KESTREL_OK
    }

    unsafe extern "C" fn stub_end(
        _context: *mut KestrelContext,
        stream: *mut KestrelStream,
        out: *mut *mut KestrelGraph,
    ) -> KestrelStatus {
        END_CALLS.with(|value| value.set(value.get() + 1));
        LAST_STREAM.with(|value| value.set(stream as usize));
        if out.is_null() {
            return KESTREL_ERR_INVALID_ARG;
        }
        // SAFETY: callers pass a valid out pointer.
        unsafe {
            *out = END_GRAPH.with(|value| value.get()) as *mut KestrelGraph;
        }
        END_RESULT.with(|value| value.get())
    }

    unsafe extern "C" fn stub_launch(
        _context: *mut KestrelContext,
        stream: *mut KestrelStream,
        graph: *mut KestrelGraph,
    ) -> KestrelStatus {
        LAUNCH_CALLS.with(|value| value.set(value.get() + 1));
        LAST_STREAM.with(|value| value.set(stream as usize));
        LAST_GRAPH.with(|value| value.set(graph as usize));
        KESTREL_OK
    }

    unsafe extern "C" fn stub_destroy(graph: *mut KestrelGraph) -> KestrelStatus {
        DESTROY_CALLS.with(|value| value.set(value.get() + 1));
        LAST_GRAPH.with(|value| value.set(graph as usize));
        DESTROY_RESULT.with(|value| value.get())
    }

    fn graph_api() -> KestrelBackendApi {
        let mut api = KestrelBackendApi::new();
        api.stream_begin_capture = Some(stub_begin);
        api.stream_end_capture = Some(stub_end);
        api.graph_launch = Some(stub_launch);
        api.graph_destroy = Some(stub_destroy);
        api
    }

    fn fixture(api: KestrelBackendApi) -> (Context, Stream) {
        let inner = ContextInner::for_test_with_api(api);
        let stream = Stream::new(
            Arc::clone(&inner),
            NonNull::<KestrelStream>::dangling().as_ptr(),
        );
        (Context { inner }, stream)
    }

    fn assert_status(
        result: Result<(), BackendError>,
        expected_operation: &'static str,
        expected_code: KestrelStatus,
    ) {
        match result.expect_err("expected ABI status error") {
            BackendError::Status {
                operation,
                code,
                name,
            } => {
                assert_eq!(operation, expected_operation);
                assert_eq!(code, expected_code);
                if expected_code == KESTREL_ERR_UNSUPPORTED {
                    assert_eq!(name, "KESTREL_ERR_UNSUPPORTED");
                }
            }
            other => panic!("expected Status {expected_code}, got {other:?}"),
        }
    }

    #[test]
    fn missing_graph_entries_report_unsupported() {
        reset_state();
        let (context, stream) = fixture(KestrelBackendApi::new());
        assert_status(
            context.stream_begin_capture(&stream),
            "stream_begin_capture",
            KESTREL_ERR_UNSUPPORTED,
        );
        assert_status(
            context.stream_end_capture(&stream).map(|_| ()),
            "stream_end_capture",
            KESTREL_ERR_UNSUPPORTED,
        );
        let graph = Graph::new(Arc::clone(&context.inner), fake_graph());
        assert_status(
            context.graph_launch(&stream, &graph),
            "graph_launch",
            KESTREL_ERR_UNSUPPORTED,
        );
        drop(graph);
        let graph = Graph::new(Arc::clone(&context.inner), fake_graph());
        assert_status(
            context.graph_destroy(graph),
            "graph_destroy",
            KESTREL_ERR_UNSUPPORTED,
        );
        assert_eq!(DESTROY_CALLS.with(|value| value.get()), 0);
    }

    #[test]
    fn capture_end_launch_and_destroy_flow_through_graph_entries() {
        reset_state();
        END_GRAPH.with(|value| value.set(fake_graph() as usize));
        let (context, stream) = fixture(graph_api());
        context
            .stream_begin_capture(&stream)
            .expect("begin capture");
        assert_eq!(BEGIN_CALLS.with(|value| value.get()), 1);
        assert_eq!(
            LAST_STREAM.with(|value| value.get()),
            stream.raw_handle() as usize
        );

        let graph = context.stream_end_capture(&stream).expect("end capture");
        assert_eq!(END_CALLS.with(|value| value.get()), 1);
        assert_eq!(graph.raw_handle(), fake_graph());
        assert!(graph.belongs_to_context(&context));

        context.graph_launch(&stream, &graph).expect("graph launch");
        assert_eq!(LAUNCH_CALLS.with(|value| value.get()), 1);
        assert_eq!(LAST_GRAPH.with(|value| value.get()), fake_graph() as usize);

        context.graph_destroy(graph).expect("graph destroy");
        assert_eq!(DESTROY_CALLS.with(|value| value.get()), 1);
        assert_eq!(LAST_GRAPH.with(|value| value.get()), fake_graph() as usize);
    }

    #[test]
    fn capture_launch_and_destroy_validate_context_ownership() {
        reset_state();
        END_GRAPH.with(|value| value.set(fake_graph() as usize));
        let (context, stream) = fixture(graph_api());
        let (foreign_context, foreign_stream) = fixture(graph_api());

        let result = context.stream_begin_capture(&foreign_stream);
        assert!(matches!(result, Err(BackendError::InvalidArgument { .. })));
        assert_eq!(BEGIN_CALLS.with(|value| value.get()), 0);

        let result = context.stream_end_capture(&foreign_stream).map(|_| ());
        assert!(matches!(result, Err(BackendError::InvalidArgument { .. })));
        assert_eq!(END_CALLS.with(|value| value.get()), 0);

        let foreign_graph = Graph::new(Arc::clone(&foreign_context.inner), fake_graph());
        let result = context.graph_launch(&stream, &foreign_graph);
        assert!(matches!(result, Err(BackendError::InvalidArgument { .. })));
        assert_eq!(LAUNCH_CALLS.with(|value| value.get()), 0);
        let result = context.graph_destroy(foreign_graph);
        assert!(matches!(result, Err(BackendError::InvalidArgument { .. })));
        assert_eq!(DESTROY_CALLS.with(|value| value.get()), 1);

        let graph = context.stream_end_capture(&stream).expect("end capture");
        assert_eq!(END_CALLS.with(|value| value.get()), 1);
        drop(graph);
        assert_eq!(DESTROY_CALLS.with(|value| value.get()), 2);
    }

    #[test]
    fn end_capture_rejects_null_graph_handle_and_propagates_errors() {
        reset_state();
        let (context, stream) = fixture(graph_api());
        let error = context
            .stream_end_capture(&stream)
            .expect_err("null graph handle");
        assert!(matches!(error, BackendError::Abi { .. }), "{error:?}");
        assert!(error.to_string().contains("null graph"), "{error}");

        END_GRAPH.with(|value| value.set(fake_graph() as usize));
        END_RESULT.with(|value| value.set(KESTREL_ERR_INVALID_ARG));
        assert_status(
            context.stream_end_capture(&stream).map(|_| ()),
            "stream_end_capture",
            KESTREL_ERR_INVALID_ARG,
        );
    }

    #[test]
    fn explicit_destroy_propagates_status_and_drop_destroys_once() {
        reset_state();
        let (context, _stream) = fixture(graph_api());
        let graph = Graph::new(Arc::clone(&context.inner), fake_graph());
        DESTROY_RESULT.with(|value| value.set(KESTREL_ERR_INVALID_ARG));
        assert_status(graph.destroy(), "graph_destroy", KESTREL_ERR_INVALID_ARG);
        assert_eq!(DESTROY_CALLS.with(|value| value.get()), 1);

        DESTROY_RESULT.with(|value| value.set(KESTREL_OK));
        {
            let _graph = Graph::new(Arc::clone(&context.inner), fake_graph());
        }
        assert_eq!(DESTROY_CALLS.with(|value| value.get()), 2);
    }
}
