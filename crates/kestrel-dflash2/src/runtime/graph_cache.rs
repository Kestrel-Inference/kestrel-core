// SPDX-License-Identifier: Apache-2.0

//! Small cache of captured graphs for the fixed-shape DFlash2 draft prefix
//! (embedding lookup plus all draft layers). Metadata and context-row updates
//! are uploaded before each replay so captured kernels read fresh device data.

use kestrel_backend::Graph;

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

#[cfg(test)]
mod tests {
    use super::{DraftGraphCache, DraftGraphDecision, DraftGraphKey};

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
}
