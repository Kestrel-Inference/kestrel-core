// SPDX-License-Identifier: Apache-2.0

//! Bounded host-memory LRU cache of session prefix snapshots.
//!
//! Model packages own the snapshot payloads (device-state bytes plus token
//! ids); this module owns the byte-bounded LRU bookkeeping, exact-prefix
//! matching and telemetry shared by every model engine.

use kestrel_models::ModelError;

/// Cumulative telemetry for an enabled prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    /// Tokens skipped by forward because a cached prefix matched.
    pub saved_tokens: u64,
    /// Tokens restored from host snapshot state (equal to matched prefix len).
    pub restored_tokens: u64,
    /// Snapshots successfully written to host memory.
    pub snapshots: u64,
    /// Snapshots skipped because they exceed the configured byte budget.
    pub skipped_snapshots: u64,
    /// Session snapshots evicted by LRU capacity pressure.
    pub evictions: u64,
    pub cached_sessions: usize,
    pub cached_bytes: u64,
    pub capacity_bytes: u64,
}

/// Reads the load-time prefix-cache environment fallback
/// `KESTREL_PREFIX_CACHE_MB` (non-negative integer MiB). Unset returns `None`;
/// explicit `0` yields `Some(0)` (disabled). Malformed, negative, non-integer
/// or overflowing values fail closed.
pub fn prefix_cache_bytes_from_env_entries(
    entry: Option<(&'static str, std::ffi::OsString)>,
) -> Result<Option<u64>, ModelError> {
    let Some((env_name, raw)) = entry else {
        return Ok(None);
    };
    let text = raw
        .to_str()
        .ok_or_else(|| ModelError::Config(format!("{env_name} is not valid UTF-8")))?;
    let mb: u64 = text.trim().parse().map_err(|_| {
        ModelError::Config(format!(
            "{env_name} must be a non-negative integer number of MiB, got '{text}'"
        ))
    })?;
    let bytes = mb.checked_mul(1024 * 1024).ok_or_else(|| {
        ModelError::Config(format!("{env_name} value {mb} MiB overflows u64 bytes"))
    })?;
    Ok(Some(bytes))
}

/// Resolves the effective host prefix-cache byte budget from an explicit
/// option (`Some(0)` disables the env fallback) and the env fallback entry.
pub fn resolve_prefix_cache_bytes_with(
    explicit: Option<u64>,
    env_entry: Option<(&'static str, std::ffi::OsString)>,
) -> Result<u64, ModelError> {
    match explicit {
        Some(bytes) => Ok(bytes),
        None => Ok(prefix_cache_bytes_from_env_entries(env_entry)?.unwrap_or(0)),
    }
}

/// Per-session snapshot payload stored in the cache.
pub trait PrefixSnapshot {
    /// Processed token sequence used for exact-prefix matching.
    fn tokens(&self) -> &[u32];
    /// Host bytes charged against the cache budget.
    fn bytes(&self) -> u64;
}

#[derive(Debug)]
struct PrefixEntry<S> {
    session_id: u64,
    snapshot: S,
}

/// Length-bounded LRU cache of host-memory session snapshots.
#[derive(Debug)]
pub struct SnapshotPrefixCache<S> {
    budget_bytes: u64,
    /// Oldest (least recently used) entry first, most recently used last.
    entries: Vec<PrefixEntry<S>>,
    used_bytes: u64,
    stats: PrefixCacheStats,
}

impl<S: PrefixSnapshot> SnapshotPrefixCache<S> {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            entries: Vec::new(),
            used_bytes: 0,
            stats: PrefixCacheStats::default(),
        }
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn stats(&self) -> PrefixCacheStats {
        let mut stats = self.stats;
        stats.cached_sessions = self.entries.len();
        stats.cached_bytes = self.used_bytes;
        stats.capacity_bytes = self.budget_bytes;
        stats
    }

    pub fn record_skipped_snapshot(&mut self) {
        self.stats.skipped_snapshots = self.stats.skipped_snapshots.saturating_add(1);
    }

    /// Looks up a session snapshot whose processed token sequence is an exact
    /// prefix of `prompt`. On a hit the entry becomes most recently used and
    /// hit/restore counters update; returns the matched token count. Any
    /// non-matching lookup counts as a miss.
    pub fn lookup(&mut self, session_id: u64, prompt: &[u32]) -> Option<usize> {
        debug_assert!(session_id != 0, "session id 0 bypasses the prefix cache");
        let Some(position) = self
            .entries
            .iter()
            .position(|entry| entry.session_id == session_id)
        else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        };
        let tokens_len = self.entries[position].snapshot.tokens().len();
        if prompt.len() < tokens_len
            || prompt[..tokens_len] != self.entries[position].snapshot.tokens()[..]
        {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        }
        let matched = tokens_len;
        let entry = self.entries.remove(position);
        self.entries.push(entry);
        let matched_u64 = u64::try_from(matched).unwrap_or(u64::MAX);
        self.stats.hits = self.stats.hits.saturating_add(1);
        self.stats.saved_tokens = self.stats.saved_tokens.saturating_add(matched_u64);
        self.stats.restored_tokens = self.stats.restored_tokens.saturating_add(matched_u64);
        Some(matched)
    }

    pub fn snapshot(&self, session_id: u64) -> Option<&S> {
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.session_id == session_id)
            .map(|entry| &entry.snapshot)
    }

    /// Reserves room for a snapshot of `bytes` host bytes before capture:
    /// removes an existing same-session snapshot and evicts least-recently-used
    /// entries until `used_bytes + bytes <= budget_bytes`. Returns `false` (and
    /// records a skipped snapshot) when the snapshot alone exceeds the budget.
    /// Replacing the same session does not count as an eviction.
    pub fn prepare_room(&mut self, session_id: u64, bytes: u64) -> bool {
        if session_id == 0 || bytes == 0 || bytes > self.budget_bytes {
            self.record_skipped_snapshot();
            return false;
        }
        if let Some(position) = self
            .entries
            .iter()
            .position(|entry| entry.session_id == session_id)
        {
            let replaced = self.entries.remove(position);
            self.used_bytes = self.used_bytes.saturating_sub(replaced.snapshot.bytes());
        }
        while self.used_bytes.saturating_add(bytes) > self.budget_bytes {
            if self.entries.is_empty() {
                self.record_skipped_snapshot();
                return false;
            }
            let evicted = self.entries.remove(0);
            self.used_bytes = self.used_bytes.saturating_sub(evicted.snapshot.bytes());
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        true
    }

    /// Commits a captured snapshot after [`Self::prepare_room`] reserved its
    /// host bytes. Fails closed (recording a skipped snapshot) if the snapshot
    /// does not fit the reserved budget.
    pub fn commit(&mut self, session_id: u64, snapshot: S) -> bool {
        let bytes = snapshot.bytes();
        if session_id == 0
            || snapshot.tokens().is_empty()
            || bytes == 0
            || bytes > self.budget_bytes
            || self.used_bytes.saturating_add(bytes) > self.budget_bytes
        {
            self.record_skipped_snapshot();
            return false;
        }
        debug_assert!(
            !self
                .entries
                .iter()
                .any(|entry| entry.session_id == session_id),
            "prepare_room must remove an existing same-session entry"
        );
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.push(PrefixEntry {
            session_id,
            snapshot,
        });
        self.stats.snapshots = self.stats.snapshots.saturating_add(1);
        true
    }

    /// Inserts or replaces a session snapshot, evicting least-recently-used
    /// entries until it fits. Returns `false` (and records a skipped snapshot)
    /// when the snapshot alone exceeds the configured budget.
    pub fn insert(&mut self, session_id: u64, snapshot: S) -> bool {
        if snapshot.tokens().is_empty() {
            self.record_skipped_snapshot();
            return false;
        }
        let bytes = snapshot.bytes();
        if !self.prepare_room(session_id, bytes) {
            return false;
        }
        self.commit(session_id, snapshot)
    }
}

#[cfg(test)]
mod tests {
    use super::{PrefixSnapshot, SnapshotPrefixCache};

    #[derive(Debug, Clone)]
    struct TestSnapshot {
        tokens: Vec<u32>,
        bytes: u64,
    }

    impl PrefixSnapshot for TestSnapshot {
        fn tokens(&self) -> &[u32] {
            &self.tokens
        }

        fn bytes(&self) -> u64 {
            self.bytes
        }
    }

    fn snapshot(tokens: &[u32], bytes: u64) -> TestSnapshot {
        TestSnapshot {
            tokens: tokens.to_vec(),
            bytes,
        }
    }

    #[test]
    fn lookup_requires_exact_token_prefix() {
        let mut cache = SnapshotPrefixCache::new(1024);
        assert!(cache.insert(1, snapshot(&[1, 2, 3], 100)));
        assert_eq!(cache.lookup(1, &[1, 2, 3, 4]), Some(3));
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.lookup(1, &[1, 2]), None);
        assert_eq!(cache.lookup(1, &[1, 2, 4, 5]), None);
        assert_eq!(cache.lookup(2, &[1, 2, 3]), None);
        assert_eq!(cache.stats().misses, 3);
    }

    #[test]
    fn lru_eviction_replacement_and_oversized_skip() {
        let mut cache = SnapshotPrefixCache::new(250);
        assert!(cache.insert(1, snapshot(&[1], 100)));
        assert!(cache.insert(2, snapshot(&[2], 100)));
        assert!(cache.insert(3, snapshot(&[3], 100)));
        // Session 1 was least recently used and was evicted.
        assert!(cache.snapshot(1).is_none());
        assert!(cache.snapshot(2).is_some());
        assert_eq!(cache.stats().evictions, 1);
        // Replacing session 2 does not count as an eviction.
        assert!(cache.insert(2, snapshot(&[2, 3], 100)));
        assert_eq!(cache.stats().evictions, 1);
        // Oversized snapshot is skipped and counted.
        assert!(!cache.insert(4, snapshot(&[4], 300)));
        assert_eq!(cache.stats().skipped_snapshots, 1);
        assert!(cache.snapshot(4).is_none());
    }

    #[test]
    fn commit_requires_reserved_room() {
        let mut cache = SnapshotPrefixCache::new(100);
        assert!(cache.prepare_room(5, 100));
        assert!(cache.commit(5, snapshot(&[5], 100)));
        assert_eq!(cache.stats().snapshots, 1);
        assert_eq!(cache.stats().cached_bytes, 100);
        assert!(!cache.commit(6, snapshot(&[6], 100)));
        assert_eq!(cache.stats().skipped_snapshots, 1);
    }
}
