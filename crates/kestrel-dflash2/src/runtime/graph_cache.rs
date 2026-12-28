// SPDX-License-Identifier: Apache-2.0

//! Small caches of captured graphs for fixed-shape DFlash2 draft passes.
//! Metadata and context-row updates are uploaded before each replay so captured
//! kernels read fresh device data.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use kestrel_backend::{Context, Graph, Stream};

use super::DraftRuntimeError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DraftGraphKey {
    pub(super) rows_total: usize,
    pub(super) ring_offset: u64,
    pub(super) rope_generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DraftGraphDecision {
    /// Capture/replay disabled or geometry not registered.
    Eager,
    /// Run one eager pass and remember the geometry as warmed.
    Warm,
    /// Capture this geometry now.
    Capture,
    /// Replay an already captured graph.
    Replay,
}

struct Entry {
    key: DraftGraphKey,
    warmed: bool,
    graph: Option<Graph>,
}

pub(super) struct DraftGraphCache {
    enabled: bool,
    entries: Vec<Entry>,
}

impl DraftGraphCache {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            entries: Vec::new(),
        }
    }

    fn find(&self, key: DraftGraphKey) -> Option<usize> {
        self.entries.iter().position(|entry| entry.key == key)
    }

    pub(super) fn decide(&mut self, key: DraftGraphKey) -> DraftGraphDecision {
        if !self.enabled {
            return DraftGraphDecision::Eager;
        }
        match self.find(key) {
            Some(index) => {
                if self.entries[index].graph.is_some() {
                    DraftGraphDecision::Replay
                } else if self.entries[index].warmed {
                    DraftGraphDecision::Capture
                } else {
                    DraftGraphDecision::Warm
                }
            }
            None => {
                self.entries.push(Entry {
                    key,
                    warmed: false,
                    graph: None,
                });
                DraftGraphDecision::Warm
            }
        }
    }

    pub(super) fn set_warmed(&mut self, key: DraftGraphKey) {
        if let Some(index) = self.find(key) {
            self.entries[index].warmed = true;
        }
    }

    pub(super) fn store_graph(&mut self, key: DraftGraphKey, graph: Graph) {
        if let Some(index) = self.find(key) {
            if let Some(previous) = self.entries[index].graph.take() {
                let _ = previous.destroy();
            }
            self.entries[index].graph = Some(graph);
        }
    }

    pub(super) fn graph(&self, key: DraftGraphKey) -> Option<&Graph> {
        let index = self.find(key)?;
        self.entries[index].graph.as_ref()
    }

    /// Permanently disables graph capture/replay for this runtime.
    pub(super) fn disable(&mut self) {
        self.enabled = false;
        self.entries.clear();
    }
}

/// Graph key for appending accepted target taps into the draft context ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct AppendGraphKey {
    pub(super) rows: usize,
    pub(super) taps_rows: usize,
    pub(super) row_offset: usize,
    pub(super) ring_offset: u64,
    pub(super) rope_generation: u64,
    pub(super) taps_generation: u64,
}

struct AppendGraphState {
    enabled: bool,
    failures: u32,
    /// Identity of the target tap storage the cached graphs were captured
    /// against: host buffer handle plus producer generation.
    tap_identity: Option<(usize, u64)>,
    warmed: HashSet<AppendGraphKey>,
    graphs: HashMap<AppendGraphKey, Graph>,
}

/// Lazily captured graphs for the small decode context-append pass. The graph
/// is warmed eagerly once, captured on the second call for the same geometry,
/// and replayed thereafter; metadata uploads stay outside the graph.
///
/// Captured kernels embed the target tap buffer address, so the cache drops
/// its graphs whenever the caller reports different tap storage.
pub(super) struct AppendGraphCache {
    state: RefCell<AppendGraphState>,
}

impl AppendGraphCache {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            state: RefCell::new(AppendGraphState {
                enabled,
                failures: 0,
                tap_identity: None,
                warmed: HashSet::new(),
                graphs: HashMap::new(),
            }),
        }
    }

    /// Drops cached graphs when the target tap storage identity changed.
    pub(super) fn bind_tap_storage(&self, buffer: usize, generation: u64) {
        let mut state = self.state.borrow_mut();
        let identity = (buffer, generation);
        if state.tap_identity == Some(identity) {
            return;
        }
        state.graphs.clear();
        state.warmed.clear();
        state.tap_identity = Some(identity);
    }

    fn note_failure(state: &mut AppendGraphState) {
        state.failures = state.failures.saturating_add(1);
        if state.failures >= 2 {
            state.enabled = false;
            state.warmed.clear();
            state.graphs.clear();
        }
    }

    pub(super) fn run<F>(
        &self,
        ctx: &Context,
        stream: &Stream,
        key: AppendGraphKey,
        mut eager: F,
    ) -> Result<(), DraftRuntimeError>
    where
        F: FnMut() -> Result<(), DraftRuntimeError>,
    {
        let replay = {
            let state = self.state.borrow();
            state
                .graphs
                .get(&key)
                .map(|graph| ctx.graph_launch(stream, graph).is_ok())
        };
        match replay {
            Some(true) => return Ok(()),
            Some(false) => {
                let mut state = self.state.borrow_mut();
                state.graphs.remove(&key);
                Self::note_failure(&mut state);
            }
            None => {}
        }
        let capture = {
            let mut state = self.state.borrow_mut();
            if !state.enabled {
                false
            } else if state.warmed.contains(&key) {
                true
            } else {
                state.warmed.insert(key);
                false
            }
        };
        if !capture {
            return eager();
        }
        if ctx.stream_begin_capture(stream).is_err() {
            let mut state = self.state.borrow_mut();
            Self::note_failure(&mut state);
            return eager();
        }
        match eager() {
            Ok(()) => match ctx.stream_end_capture(stream) {
                Ok(graph) => match ctx.graph_launch(stream, &graph) {
                    Ok(()) => {
                        let mut state = self.state.borrow_mut();
                        state.failures = 0;
                        if let Some(previous) = state.graphs.insert(key, graph) {
                            let _ = previous.destroy();
                        }
                        Ok(())
                    }
                    Err(_) => {
                        let _ = graph.destroy();
                        let mut state = self.state.borrow_mut();
                        Self::note_failure(&mut state);
                        eager()
                    }
                },
                Err(_) => {
                    let _ = stream.sync();
                    let mut state = self.state.borrow_mut();
                    Self::note_failure(&mut state);
                    eager()
                }
            },
            Err(error) => {
                match ctx.stream_end_capture(stream) {
                    Ok(graph) => {
                        let _ = graph.destroy();
                    }
                    Err(_) => {
                        let _ = stream.sync();
                    }
                }
                let mut state = self.state.borrow_mut();
                Self::note_failure(&mut state);
                match eager() {
                    Ok(()) => Ok(()),
                    Err(_) => Err(error),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AppendGraphCache, AppendGraphKey, DraftGraphCache, DraftGraphDecision, DraftGraphKey,
    };

    fn key(rows: usize) -> DraftGraphKey {
        DraftGraphKey {
            rows_total: rows,
            ring_offset: 0,
            rope_generation: 1,
        }
    }

    #[test]
    fn geometry_warm_capture_replay_order() {
        let mut cache = DraftGraphCache::new(true);
        assert_eq!(cache.decide(key(8)), DraftGraphDecision::Warm);
        cache.set_warmed(key(8));
        assert_eq!(cache.decide(key(8)), DraftGraphDecision::Capture);
        assert_eq!(cache.decide(key(4)), DraftGraphDecision::Warm);
        cache.disable();
        assert_eq!(cache.decide(key(8)), DraftGraphDecision::Eager);
    }

    #[test]
    fn append_graph_cache_is_shaped_by_all_dynamic_fields() {
        let key = AppendGraphKey {
            rows: 2,
            taps_rows: 4,
            row_offset: 0,
            ring_offset: 0,
            rope_generation: 1,
            taps_generation: 1,
        };
        let cache = AppendGraphCache::new(false);
        assert!(cache.state.borrow().warmed.is_empty());
        let mut state = cache.state.borrow_mut();
        state.warmed.insert(key);
        assert!(state.warmed.contains(&key));
        assert_ne!(
            key,
            AppendGraphKey {
                rows: 2,
                taps_rows: 5,
                ..key
            }
        );
        assert_ne!(
            key,
            AppendGraphKey {
                rows: 2,
                taps_rows: 4,
                taps_generation: 2,
                ..key
            }
        );
    }

    #[test]
    fn append_graph_cache_drops_graphs_when_tap_storage_changes() {
        let cache = AppendGraphCache::new(false);
        let key = AppendGraphKey {
            rows: 1,
            taps_rows: 4,
            row_offset: 0,
            ring_offset: 0,
            rope_generation: 1,
            taps_generation: 1,
        };
        cache.bind_tap_storage(0x1000, 1);
        cache.state.borrow_mut().warmed.insert(key);
        cache.bind_tap_storage(0x1000, 1);
        assert!(cache.state.borrow().warmed.contains(&key));
        assert_eq!(cache.state.borrow().warmed.len(), 1);
        cache.bind_tap_storage(0x2000, 1);
        assert!(cache.state.borrow().warmed.is_empty());
        assert_eq!(cache.state.borrow().tap_identity, Some((0x2000, 1)));
        cache.state.borrow_mut().warmed.insert(key);
        cache.bind_tap_storage(0x2000, 2);
        assert!(cache.state.borrow().warmed.is_empty());
        assert_eq!(cache.state.borrow().tap_identity, Some((0x2000, 2)));
    }
}
