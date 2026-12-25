// SPDX-License-Identifier: Apache-2.0

//! Shared decode-graph warm-up/capture/replay policy and runtime.
//!
//! Model packages keep their forward-call glue; the bounded
//! [`DecodeGraphRuntime`] owns the capture policy (one eager warm-up, capture on
//! the next matching decode geometry, replay afterwards) and the failure
//! fallback used by every model engine.

use std::collections::HashMap;

use kestrel_backend::{BackendError, Context, Graph, Stream};
use kestrel_backend_abi::KESTREL_ERR_UNSUPPORTED;

use crate::types::EngineError;

const MAX_DECODE_GRAPHS: usize = 4;
const MAX_WARMED_GEOMETRIES: usize = 8;
const MAX_GRAPH_FAILURES: u32 = 2;

/// Geometry key for a single-token decode batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DecodeGraphGeometry {
    pub tokens: usize,
    pub num_seqs: usize,
    /// Highest block count per sequence; models without a block table use 0.
    pub max_blocks_per_seq: usize,
}

impl DecodeGraphGeometry {
    pub const fn new(tokens: usize, num_seqs: usize, max_blocks_per_seq: usize) -> Self {
        Self {
            tokens,
            num_seqs,
            max_blocks_per_seq,
        }
    }
}

/// Decision for one decode step under the cached graph policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeGraphStep {
    Eager,
    Capture,
    Replay,
}

/// Decode geometry and model error prefix for one shared decode step.
#[derive(Debug, Clone, Copy)]
pub struct DecodeGraphStepSpec<'a> {
    /// Decode geometry when the step is graph-eligible.
    pub key: Option<DecodeGraphGeometry>,
    /// Model name prefixed to backend error messages.
    pub model_name: &'a str,
}

#[derive(Debug)]
struct GraphPolicy {
    enabled: bool,
    backend_supported: bool,
    failures: u32,
    warmed: Vec<DecodeGraphGeometry>,
    ready: Vec<DecodeGraphGeometry>,
    workspace_generation: Option<u64>,
}

impl GraphPolicy {
    fn new() -> Self {
        Self {
            enabled: true,
            backend_supported: true,
            failures: 0,
            warmed: Vec::new(),
            ready: Vec::new(),
            workspace_generation: None,
        }
    }

    fn active(&self) -> bool {
        self.enabled && self.backend_supported && self.failures < MAX_GRAPH_FAILURES
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.warmed.clear();
            self.ready.clear();
        }
    }

    fn invalidate(&mut self) {
        self.warmed.clear();
        self.ready.clear();
        self.workspace_generation = None;
    }

    fn observe_workspace(&mut self, generation: u64) -> bool {
        if self.workspace_generation == Some(generation) {
            return false;
        }
        self.warmed.clear();
        self.ready.clear();
        self.workspace_generation = Some(generation);
        true
    }

    fn decide(&self, key: DecodeGraphGeometry) -> DecodeGraphStep {
        if !self.active() {
            return DecodeGraphStep::Eager;
        }
        if self.ready.contains(&key) {
            DecodeGraphStep::Replay
        } else if self.warmed.contains(&key) {
            DecodeGraphStep::Capture
        } else {
            DecodeGraphStep::Eager
        }
    }

    fn note_warm(&mut self, key: DecodeGraphGeometry) {
        if !self.active() || self.warmed.contains(&key) {
            return;
        }
        self.warmed.push(key);
        if self.warmed.len() > MAX_WARMED_GEOMETRIES {
            self.warmed.remove(0);
        }
    }

    fn note_capture_success(&mut self, key: DecodeGraphGeometry) -> Option<DecodeGraphGeometry> {
        self.failures = 0;
        if let Some(index) = self.ready.iter().position(|ready| *ready == key) {
            self.ready.remove(index);
        }
        self.ready.push(key);
        if self.ready.len() > MAX_DECODE_GRAPHS {
            Some(self.ready.remove(0))
        } else {
            None
        }
    }

    fn note_replay_success(&mut self) {
        self.failures = 0;
    }

    fn remove_ready(&mut self, key: DecodeGraphGeometry) {
        self.ready.retain(|ready| *ready != key);
    }

    fn note_failure(&mut self) -> bool {
        self.failures = self.failures.saturating_add(1);
        if self.failures >= MAX_GRAPH_FAILURES {
            self.warmed.clear();
            self.ready.clear();
            true
        } else {
            false
        }
    }

    fn mark_unsupported(&mut self) {
        self.backend_supported = false;
        self.warmed.clear();
        self.ready.clear();
    }
}

/// Bounded cache of captured decode graphs with warm-up, replay and failure
/// fallback. Reused by every model package engine.
pub struct DecodeGraphRuntime {
    policy: GraphPolicy,
    graphs: HashMap<DecodeGraphGeometry, Graph>,
    captures: u64,
    replays: u64,
}

impl DecodeGraphRuntime {
    pub fn new() -> Self {
        Self {
            policy: GraphPolicy::new(),
            graphs: HashMap::new(),
            captures: 0,
            replays: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.policy.enabled
    }

    pub fn is_active(&self) -> bool {
        self.policy.active()
    }

    pub fn captures(&self) -> u64 {
        self.captures
    }

    pub fn replays(&self) -> u64 {
        self.replays
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.policy.set_enabled(enabled);
        if !enabled {
            self.graphs.clear();
        }
    }

    pub fn invalidate(&mut self) {
        self.policy.invalidate();
        self.graphs.clear();
    }

    pub fn observe_workspace(&mut self, generation: u64) {
        if self.policy.observe_workspace(generation) {
            self.graphs.clear();
        }
    }

    pub fn decide(&self, key: DecodeGraphGeometry) -> DecodeGraphStep {
        self.policy.decide(key)
    }

    pub fn graph(&self, key: &DecodeGraphGeometry) -> Option<&Graph> {
        self.graphs.get(key)
    }

    pub fn note_warm(&mut self, key: DecodeGraphGeometry) {
        self.policy.note_warm(key);
    }

    pub fn note_capture_success(&mut self, key: DecodeGraphGeometry, graph: Graph) {
        self.captures = self.captures.saturating_add(1);
        let evicted = self.policy.note_capture_success(key);
        if let Some(previous) = self.graphs.insert(key, graph) {
            drop(previous);
        }
        if let Some(evicted) = evicted {
            let _ = self.graphs.remove(&evicted);
        }
    }

    pub fn note_replay_success(&mut self) {
        self.replays = self.replays.saturating_add(1);
        self.policy.note_replay_success();
    }

    pub fn note_replay_failure(&mut self, key: DecodeGraphGeometry) {
        let _ = self.graphs.remove(&key);
        self.policy.remove_ready(key);
        if self.policy.note_failure() {
            self.graphs.clear();
        }
    }

    pub fn note_capture_failure(&mut self) {
        if self.policy.note_failure() {
            self.graphs.clear();
        }
    }

    pub fn note_unsupported(&mut self) {
        self.policy.mark_unsupported();
        self.graphs.clear();
    }
}

impl Default for DecodeGraphRuntime {
    fn default() -> Self {
        Self::new()
    }
}

fn is_unsupported(error: &BackendError) -> bool {
    matches!(error, BackendError::Status { code, .. } if *code == KESTREL_ERR_UNSUPPORTED)
}

/// Runs one graph-captured decode step: begins capture, computes through
/// `compute`, ends capture, launches the captured graph once, and records
/// success or failure in `runtime`.
///
/// Returns `Ok(None)` when the backend does not support graph capture or the
/// capture fails; the caller then falls back to an eager compute.
pub fn capture_decode_step<T, F>(
    runtime: &mut DecodeGraphRuntime,
    context: &Context,
    stream: &Stream,
    key: DecodeGraphGeometry,
    compute: F,
) -> Result<Option<T>, EngineError>
where
    F: FnOnce(&Context, &Stream) -> Result<T, EngineError>,
{
    if let Err(error) = context.stream_begin_capture(stream) {
        record_capture_start_failure(runtime, &error);
        return Ok(None);
    }
    let computed = compute(context, stream);
    finish_capture_step(runtime, context, stream, key, computed)
}

fn record_capture_start_failure(runtime: &mut DecodeGraphRuntime, error: &BackendError) {
    if is_unsupported(error) {
        runtime.note_unsupported();
    } else {
        runtime.note_capture_failure();
    }
}

fn finish_capture_step<T>(
    runtime: &mut DecodeGraphRuntime,
    context: &Context,
    stream: &Stream,
    key: DecodeGraphGeometry,
    computed: Result<T, EngineError>,
) -> Result<Option<T>, EngineError> {
    let output = match computed {
        Ok(output) => output,
        Err(_) => {
            discard_failed_capture(runtime, context, stream);
            return Ok(None);
        }
    };
    let Some(graph) = end_capture(runtime, context, stream) else {
        return Ok(None);
    };
    match context.graph_launch(stream, &graph) {
        Ok(()) => {
            runtime.note_capture_success(key, graph);
            Ok(Some(output))
        }
        Err(_) => {
            drop(graph);
            runtime.note_capture_failure();
            Ok(None)
        }
    }
}

fn discard_failed_capture(runtime: &mut DecodeGraphRuntime, context: &Context, stream: &Stream) {
    match context.stream_end_capture(stream) {
        Ok(graph) => {
            let _ = context.graph_destroy(graph);
        }
        Err(_) => {
            let _ = stream.sync();
        }
    }
    runtime.note_capture_failure();
}

fn end_capture(
    runtime: &mut DecodeGraphRuntime,
    context: &Context,
    stream: &Stream,
) -> Option<Graph> {
    match context.stream_end_capture(stream) {
        Ok(graph) => Some(graph),
        Err(_) => {
            let _ = stream.sync();
            runtime.note_capture_failure();
            None
        }
    }
}

fn plan_decode_step(
    key: Option<DecodeGraphGeometry>,
    decide: impl FnOnce(DecodeGraphGeometry) -> DecodeGraphStep,
) -> DecodeGraphStep {
    key.map_or(DecodeGraphStep::Eager, decide)
}

fn missing_geometry_error(model_name: &str, phase: &str) -> EngineError {
    EngineError::Backend(format!(
        "{model_name} decode graph {phase} requires decode geometry"
    ))
}

fn inconsistent_cache_error(model_name: &str) -> EngineError {
    EngineError::Backend(format!("{model_name} decode graph cache is inconsistent"))
}

fn missing_logits_error(model_name: &str) -> EngineError {
    EngineError::Backend(format!("{model_name} decode produced no logits"))
}

/// Runs one decode step under the shared warm-up/capture/replay policy.
///
/// `spec` carries the decode geometry when the step is graph-eligible and the
/// model name prefixed to backend error messages. `replay_metadata` builds the
/// model's logits metadata on replay success, and `compute` runs the capture
/// or eager computation (it may run twice when capture falls back to eager).
pub fn run_decode_step<T, F, R>(
    runtime: &mut DecodeGraphRuntime,
    context: &Context,
    stream: &Stream,
    spec: DecodeGraphStepSpec<'_>,
    mut compute: F,
    replay_metadata: R,
) -> Result<T, EngineError>
where
    F: FnMut(&Context, &Stream) -> Result<T, EngineError>,
    R: FnOnce() -> T,
{
    let DecodeGraphStepSpec { key, model_name } = spec;
    let step = plan_decode_step(key, |key| runtime.decide(key));
    let mut output = match step {
        DecodeGraphStep::Replay => {
            replay_step(runtime, context, stream, key, model_name, replay_metadata)?
        }
        DecodeGraphStep::Capture => {
            capture_step(runtime, context, stream, key, model_name, &mut compute)?
        }
        DecodeGraphStep::Eager => None,
    };
    if output.is_none() {
        let computed = compute(context, stream)?;
        if let Some(key) = key {
            runtime.note_warm(key);
        }
        output = Some(computed);
    }
    output.ok_or_else(|| missing_logits_error(model_name))
}

fn replay_step<T, R>(
    runtime: &mut DecodeGraphRuntime,
    context: &Context,
    stream: &Stream,
    key: Option<DecodeGraphGeometry>,
    model_name: &str,
    replay_metadata: R,
) -> Result<Option<T>, EngineError>
where
    R: FnOnce() -> T,
{
    let Some(key) = key else {
        return Err(missing_geometry_error(model_name, "replay"));
    };
    let launched = {
        let Some(graph) = runtime.graph(&key) else {
            return Err(inconsistent_cache_error(model_name));
        };
        context.graph_launch(stream, graph)
    };
    match launched {
        Ok(()) => {
            runtime.note_replay_success();
            Ok(Some(replay_metadata()))
        }
        Err(_) => {
            runtime.note_replay_failure(key);
            Ok(None)
        }
    }
}

fn capture_step<T, F>(
    runtime: &mut DecodeGraphRuntime,
    context: &Context,
    stream: &Stream,
    key: Option<DecodeGraphGeometry>,
    model_name: &str,
    compute: &mut F,
) -> Result<Option<T>, EngineError>
where
    F: FnMut(&Context, &Stream) -> Result<T, EngineError>,
{
    let Some(key) = key else {
        return Err(missing_geometry_error(model_name, "capture"));
    };
    capture_decode_step(runtime, context, stream, key, |context, stream| {
        compute(context, stream)
    })
}

#[cfg(test)]
mod tests {
    use super::{
        DecodeGraphGeometry, DecodeGraphRuntime, DecodeGraphStep, GraphPolicy, MAX_DECODE_GRAPHS,
        inconsistent_cache_error, missing_geometry_error, missing_logits_error, plan_decode_step,
    };
    use crate::types::EngineError;

    fn geometry(tokens: usize, num_seqs: usize, blocks: usize) -> DecodeGraphGeometry {
        DecodeGraphGeometry::new(tokens, num_seqs, blocks)
    }

    #[test]
    fn policy_requires_warmup_before_capture_and_replays_thereafter() {
        let mut policy = GraphPolicy::new();
        let key = geometry(1, 1, 4);
        assert_eq!(policy.decide(key), DecodeGraphStep::Eager);
        policy.observe_workspace(1);
        policy.note_warm(key);
        assert_eq!(policy.decide(key), DecodeGraphStep::Capture);
        assert_eq!(policy.note_capture_success(key), None);
        assert_eq!(policy.decide(key), DecodeGraphStep::Replay);
    }

    #[test]
    fn policy_evicts_oldest_graph_beyond_limit() {
        let mut policy = GraphPolicy::new();
        policy.observe_workspace(1);
        let mut keys = Vec::new();
        for num_seqs in 1..=MAX_DECODE_GRAPHS {
            let key = geometry(num_seqs, num_seqs, 4);
            policy.note_warm(key);
            assert_eq!(policy.note_capture_success(key), None);
            keys.push(key);
        }
        let overflow = geometry(MAX_DECODE_GRAPHS + 1, MAX_DECODE_GRAPHS + 1, 4);
        policy.note_warm(overflow);
        assert_eq!(policy.note_capture_success(overflow), Some(keys[0]));
        assert_eq!(policy.decide(keys[0]), DecodeGraphStep::Capture);
        assert_eq!(policy.decide(overflow), DecodeGraphStep::Replay);
    }

    #[test]
    fn policy_workspace_reset_and_disable_clear_capture_state() {
        let mut policy = GraphPolicy::new();
        let key = geometry(1, 1, 4);
        policy.observe_workspace(1);
        policy.note_warm(key);
        policy.note_capture_success(key);
        assert!(!policy.observe_workspace(1));
        assert!(policy.observe_workspace(2));
        assert_eq!(policy.decide(key), DecodeGraphStep::Eager);
        policy.note_warm(key);
        policy.set_enabled(false);
        assert_eq!(policy.decide(key), DecodeGraphStep::Eager);
        policy.set_enabled(true);
        policy.note_warm(key);
        assert_eq!(policy.decide(key), DecodeGraphStep::Capture);
    }

    #[test]
    fn policy_disables_after_repeated_failures_or_unsupported_backend() {
        let mut policy = GraphPolicy::new();
        let key = geometry(1, 1, 4);
        policy.observe_workspace(1);
        policy.note_warm(key);
        assert!(!policy.note_failure());
        assert_eq!(policy.decide(key), DecodeGraphStep::Capture);
        assert!(policy.note_failure());
        assert_eq!(policy.decide(key), DecodeGraphStep::Eager);
        assert!(!policy.active());

        let mut unsupported = GraphPolicy::new();
        unsupported.observe_workspace(1);
        unsupported.note_warm(key);
        unsupported.mark_unsupported();
        assert_eq!(unsupported.decide(key), DecodeGraphStep::Eager);
        assert!(!unsupported.active());
    }

    #[test]
    fn policy_replay_failure_removes_only_that_geometry() {
        let mut policy = GraphPolicy::new();
        policy.observe_workspace(1);
        let first = geometry(1, 1, 4);
        let second = geometry(2, 2, 4);
        policy.note_warm(first);
        policy.note_warm(second);
        policy.note_capture_success(first);
        policy.note_capture_success(second);
        policy.remove_ready(first);
        assert!(!policy.note_failure());
        assert_eq!(policy.decide(first), DecodeGraphStep::Capture);
        assert_eq!(policy.decide(second), DecodeGraphStep::Replay);
        policy.mark_unsupported();
        assert_eq!(policy.decide(second), DecodeGraphStep::Eager);
    }

    #[test]
    fn driver_plan_uses_eager_without_geometry_and_delegates_decisions() {
        let mut runtime = DecodeGraphRuntime::new();
        let key = geometry(1, 1, 4);
        assert_eq!(
            plan_decode_step(None, |key| runtime.decide(key)),
            DecodeGraphStep::Eager
        );
        assert_eq!(
            plan_decode_step(Some(key), |key| runtime.decide(key)),
            DecodeGraphStep::Eager
        );
        runtime.observe_workspace(1);
        runtime.note_warm(key);
        assert_eq!(
            plan_decode_step(Some(key), |key| runtime.decide(key)),
            DecodeGraphStep::Capture
        );
    }

    #[test]
    fn driver_errors_preserve_model_prefix_and_message() {
        assert!(matches!(
            missing_geometry_error("TestModel", "replay"),
            EngineError::Backend(message)
                if message == "TestModel decode graph replay requires decode geometry"
        ));
        assert!(matches!(
            missing_geometry_error("TestModel", "capture"),
            EngineError::Backend(message)
                if message == "TestModel decode graph capture requires decode geometry"
        ));
        assert!(matches!(
            inconsistent_cache_error("TestModel"),
            EngineError::Backend(message)
                if message == "TestModel decode graph cache is inconsistent"
        ));
        assert!(matches!(
            missing_logits_error("TestModel"),
            EngineError::Backend(message)
                if message == "TestModel decode produced no logits"
        ));
    }
}
