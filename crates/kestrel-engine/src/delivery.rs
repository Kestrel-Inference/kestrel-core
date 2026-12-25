// SPDX-License-Identifier: Apache-2.0

//! Shared token delivery timing and telemetry helpers for model package
//! profile events.

use std::time::Duration;

use serde_json::{Value, json};

use crate::types::SpecDecodeStats;

/// Writes one JSON telemetry record to stderr.
///
/// A closed diagnostics stream must not panic.
pub fn emit_event(record: &Value) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "{record}");
}

/// Per-request spec decode deltas between two cumulative snapshots.
pub fn spec_delta(before: SpecDecodeStats, after: SpecDecodeStats) -> Value {
    json!({
        "rounds": after.draft_rounds.saturating_sub(before.draft_rounds),
        "proposed": after.draft_proposed.saturating_sub(before.draft_proposed),
        "accepted": after.draft_accepted.saturating_sub(before.draft_accepted),
        "verified": after.verified_tokens.saturating_sub(before.verified_tokens),
        "trimmed": after.trimmed_tokens.saturating_sub(before.trimmed_tokens),
    })
}

/// Token delivery timestamps and callback overhead for one request.
///
/// The first pushed elapsed time is the time-to-first-token (TTFT); later
/// pushes record decode intervals relative to the previous token. Progress
/// updates are signalled at most once per second.
#[derive(Default)]
pub struct TokenDelivery {
    first: Option<Duration>,
    last: Duration,
    last_update: Duration,
    callback: Duration,
    intervals: Vec<Duration>,
}

impl TokenDelivery {
    /// Records one delivered token at `elapsed` since request start.
    ///
    /// Returns `true` for the first token and whenever at least one second has
    /// elapsed since the last signalled update.
    pub fn push(&mut self, elapsed: Duration) -> bool {
        let first = self.first.is_none();
        if first {
            self.first = Some(elapsed);
        } else {
            self.intervals.push(elapsed.saturating_sub(self.last));
        }
        self.last = elapsed;
        let update = first || elapsed.saturating_sub(self.last_update) >= Duration::from_secs(1);
        if update {
            self.last_update = elapsed;
        }
        update
    }

    /// Adds one token callback's elapsed time to the accumulated callback cost.
    pub fn add_callback(&mut self, elapsed: Duration) {
        self.callback += elapsed;
    }

    /// Number of delivered tokens recorded so far.
    pub fn count(&self) -> usize {
        self.intervals.len() + usize::from(self.first.is_some())
    }

    /// Progress snapshot for periodic decode events.
    pub fn progress(&self) -> Value {
        let span = self.last.saturating_sub(self.first.unwrap_or_default());
        let intervals = self.intervals.len();
        let rate = (!span.is_zero()).then(|| intervals as f64 / span.as_secs_f64());
        json!({
            "ttft_us": self.first.map(|v| v.as_micros()),
            "decode_us": span.as_micros(),
            "decode_tps": rate,
            "intervals": intervals,
        })
    }

    /// Final summary with sorted interval percentiles and callback overhead.
    pub fn report(&mut self) -> Value {
        self.intervals.sort_unstable();
        let mut report = self.progress();
        let percentile = |p: usize| {
            let rank = self.intervals.len().saturating_mul(p).div_ceil(100);
            self.intervals
                .get(rank.saturating_sub(1))
                .map(Duration::as_micros)
        };
        report["p50_us"] = json!(percentile(50));
        report["p95_us"] = json!(percentile(95));
        report["max_us"] = json!(percentile(100));
        report["callback_us"] = json!(self.callback.as_micros());
        report
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::Value;

    use super::{TokenDelivery, spec_delta};
    use crate::types::SpecDecodeStats;

    #[test]
    fn spec_delta_uses_saturating_request_deltas() {
        let previous = SpecDecodeStats {
            draft_rounds: 4,
            draft_proposed: 100,
            draft_accepted: 28,
            verified_tokens: 40,
            delivered_tokens: 35,
            trimmed_tokens: 3,
        };
        let current = SpecDecodeStats {
            draft_rounds: 7,
            draft_proposed: 112,
            draft_accepted: 34,
            verified_tokens: 46,
            delivered_tokens: 41,
            trimmed_tokens: 5,
        };
        let report = spec_delta(previous, current);
        assert_eq!(report["rounds"], 3);
        assert_eq!(report["proposed"], 12);
        assert_eq!(report["accepted"], 6);
        assert_eq!(report["verified"], 6);
        assert_eq!(report["trimmed"], 2);

        let regressed = spec_delta(current, previous);
        assert_eq!(regressed["rounds"], 0);
        assert_eq!(regressed["proposed"], 0);
        assert_eq!(regressed["accepted"], 0);
        assert_eq!(regressed["verified"], 0);
        assert_eq!(regressed["trimmed"], 0);

        let mixed = spec_delta(
            SpecDecodeStats {
                draft_rounds: 10,
                draft_proposed: 5,
                ..Default::default()
            },
            SpecDecodeStats {
                draft_rounds: 8,
                draft_proposed: 9,
                ..Default::default()
            },
        );
        assert_eq!(mixed["rounds"], 0);
        assert_eq!(mixed["proposed"], 4);
    }

    #[test]
    fn delivery_updates_start_with_first_token_and_exclude_ttft_from_decode() {
        let mut delivery = TokenDelivery::default();
        assert_eq!(delivery.count(), 0);
        assert_eq!(delivery.report()["ttft_us"], Value::Null);
        assert!(delivery.push(Duration::from_millis(500)));
        assert_eq!(delivery.progress()["decode_tps"], Value::Null);
        assert!(!delivery.push(Duration::from_millis(600)));
        assert!(delivery.push(Duration::from_millis(1500)));
        assert!(!delivery.push(Duration::from_millis(1500)));
        let summary = delivery.report();
        assert_eq!(summary["ttft_us"], 500_000);
        assert_eq!(summary["decode_tps"], 3.0);
        assert_eq!(summary["intervals"], 3);
        assert_eq!(summary["p50_us"], 100_000);
        assert_eq!(summary["p95_us"], 900_000);
        assert_eq!(delivery.count(), 4);
    }

    #[test]
    fn first_token_and_intervals_use_independent_clocks() {
        let mut delivery = TokenDelivery::default();
        assert!(delivery.report()["ttft_us"].is_null());
        delivery.push(Duration::from_millis(150));
        assert!(delivery.report()["decode_tps"].is_null());
        for ms in [160, 180, 210] {
            delivery.push(Duration::from_millis(ms));
        }
        let report = delivery.report();
        assert_eq!(report["ttft_us"], 150000);
        assert_eq!(report["p50_us"], 20000);
        assert_eq!(report["p95_us"], 30000);
        assert_eq!(report["decode_tps"], 50.0);
    }

    #[test]
    fn push_updates_at_one_second_cadence_from_last_update() {
        let mut delivery = TokenDelivery::default();
        assert!(delivery.push(Duration::from_millis(100)));
        assert!(!delivery.push(Duration::from_millis(600)));
        assert!(!delivery.push(Duration::from_millis(1_099)));
        assert!(delivery.push(Duration::from_millis(1_100)));
        assert!(!delivery.push(Duration::from_millis(2_000)));
        assert!(delivery.push(Duration::from_millis(2_100)));
        assert_eq!(delivery.count(), 6);
    }

    #[test]
    fn callback_time_accumulates_into_final_report() {
        let mut delivery = TokenDelivery::default();
        delivery.push(Duration::from_millis(200));
        delivery.add_callback(Duration::from_micros(120));
        delivery.push(Duration::from_millis(400));
        delivery.add_callback(Duration::from_micros(80));
        let report = delivery.report();
        assert_eq!(report["decode_us"], 200_000);
        assert_eq!(report["max_us"], 200_000);
        assert_eq!(report["callback_us"], 200);
    }
}
