// SPDX-License-Identifier: Apache-2.0

use crate::error::DraftError;
use crate::ops::linear;

#[derive(Debug, Clone)]
pub struct SelectorInput<'a> {
    pub hidden_rows: &'a [f32],
    pub topk_ids: &'a [i64],
    pub topk_logits: &'a [f32],
    pub anchor_token_id: i64,
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams<'a> {
    pub temperature: f32,
    pub uniforms: &'a [f32],
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelectorOutput {
    pub hidden_projection: Vec<f32>,
    pub lattice: Vec<f32>,
    pub proposals_greedy: Vec<i64>,
    pub proposals_sampled: Vec<i64>,
    pub q_rows_sampled: Vec<f32>,
}

pub(crate) struct SelectorSpec {
    pub hidden_size: usize,
    pub rank: usize,
    pub top_k: usize,
    pub vocab_size: usize,
    pub output_multiplier: f32,
}

pub(crate) struct SelectorWeights<'a> {
    pub hidden_projection: &'a [f32],
    pub predecessor_codebook: &'a [f32],
    pub successor_codebook: &'a [f32],
}

pub(crate) fn select(
    weights: &SelectorWeights<'_>,
    spec: &SelectorSpec,
    input: &SelectorInput<'_>,
    sampling: &SamplingParams<'_>,
) -> Result<SelectorOutput, DraftError> {
    let hidden = spec.hidden_size;
    if input.hidden_rows.is_empty() || !input.hidden_rows.len().is_multiple_of(hidden) {
        return Err(DraftError::Selector(format!(
            "hidden_rows length {} is not a positive multiple of hidden_size {hidden}",
            input.hidden_rows.len()
        )));
    }
    let rows = input.hidden_rows.len() / hidden;
    let top_k = spec.top_k;
    if top_k == 0 {
        return Err(DraftError::Selector("top_k must be positive".into()));
    }
    let expected_topk = rows
        .checked_mul(top_k)
        .ok_or_else(|| DraftError::Selector("top-k size overflows".into()))?;
    if input.topk_ids.len() != expected_topk {
        return Err(DraftError::Selector(format!(
            "topk_ids length {} does not match {rows} rows * top_k {top_k}",
            input.topk_ids.len()
        )));
    }
    if input.topk_logits.len() != expected_topk {
        return Err(DraftError::Selector(format!(
            "topk_logits length {} does not match {rows} rows * top_k {top_k}",
            input.topk_logits.len()
        )));
    }
    if sampling.uniforms.len() != rows {
        return Err(DraftError::Selector(format!(
            "uniforms length {} does not match {rows} selector rows",
            sampling.uniforms.len()
        )));
    }
    if !sampling.temperature.is_finite() || sampling.temperature <= 0.0 {
        return Err(DraftError::Selector(format!(
            "sampling temperature must be finite and positive, got {}",
            sampling.temperature
        )));
    }
    for (index, &uniform) in sampling.uniforms.iter().enumerate() {
        if !uniform.is_finite() || !(0.0..1.0).contains(&uniform) {
            return Err(DraftError::Selector(format!(
                "uniform[{index}]={uniform} must be in [0, 1)"
            )));
        }
    }
    let anchor = token_index("anchor_token_id", input.anchor_token_id, spec.vocab_size)?;
    let candidates = input
        .topk_ids
        .iter()
        .enumerate()
        .map(|(index, &id)| {
            token_index("topk_ids", id, spec.vocab_size)
                .map_err(|error| DraftError::Selector(format!("{error} at index {index}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let tokens = TokenIndices {
        anchor,
        candidates: &candidates,
    };

    let hidden_projection = linear(
        input.hidden_rows,
        rows,
        hidden,
        weights.hidden_projection,
        spec.rank,
    );
    let lattice = build_lattice(weights, spec, input.topk_logits, tokens, &hidden_projection)?;
    let (proposals_greedy, _) = greedy_walk(&lattice, input.topk_ids, rows, top_k);
    let (proposals_sampled, q_rows_sampled, _) =
        sampled_walk(&lattice, input.topk_ids, rows, top_k, sampling);
    Ok(SelectorOutput {
        hidden_projection,
        lattice,
        proposals_greedy,
        proposals_sampled,
        q_rows_sampled,
    })
}

struct TokenIndices<'a> {
    anchor: usize,
    candidates: &'a [usize],
}

fn token_index(name: &str, token_id: i64, vocab_size: usize) -> Result<usize, DraftError> {
    usize::try_from(token_id)
        .ok()
        .filter(|&id| id < vocab_size)
        .ok_or_else(|| {
            DraftError::Selector(format!(
                "{name}={token_id} is outside vocab_size {vocab_size}"
            ))
        })
}

fn build_lattice(
    weights: &SelectorWeights<'_>,
    spec: &SelectorSpec,
    logits: &[f32],
    tokens: TokenIndices<'_>,
    hidden_projection: &[f32],
) -> Result<Vec<f32>, DraftError> {
    let rank = spec.rank;
    let top_k = spec.top_k;
    let rows = logits.len() / top_k;
    let len = logits
        .len()
        .checked_mul(top_k)
        .ok_or_else(|| DraftError::Selector("lattice size overflows".into()))?;
    let mut lattice = vec![0.0f32; len];
    let mut unary = vec![0.0f32; top_k];
    let mut context = vec![0.0f32; rank];
    for e in 0..rows {
        let hidden_row = &hidden_projection[e * rank..(e + 1) * rank];
        for (c, unary_value) in unary.iter_mut().enumerate() {
            *unary_value = logits[e * top_k + c] * spec.output_multiplier;
        }
        for p in 0..top_k {
            let predecessor_id = if e == 0 {
                tokens.anchor
            } else {
                tokens.candidates[(e - 1) * top_k + p]
            };
            let predecessor_row =
                &weights.predecessor_codebook[predecessor_id * rank..(predecessor_id + 1) * rank];
            for r in 0..rank {
                context[r] = predecessor_row[r] * hidden_row[r];
            }
            for c in 0..top_k {
                let candidate_id = tokens.candidates[e * top_k + c];
                let successor_row =
                    &weights.successor_codebook[candidate_id * rank..(candidate_id + 1) * rank];
                let mut transition = 0.0f32;
                for r in 0..rank {
                    transition += context[r] * successor_row[r];
                }
                lattice[(e * top_k + p) * top_k + c] = unary[c] + transition;
            }
        }
    }
    Ok(lattice)
}

fn greedy_walk(
    lattice: &[f32],
    topk_ids: &[i64],
    rows: usize,
    top_k: usize,
) -> (Vec<i64>, Vec<usize>) {
    let mut indices = vec![0usize; rows];
    let mut proposals = vec![0i64; rows];
    for e in 0..rows {
        let predecessor_index = if e == 0 { 0 } else { indices[e - 1] };
        let row_start = (e * top_k + predecessor_index) * top_k;
        let row = &lattice[row_start..row_start + top_k];
        let mut best_index = 0usize;
        let mut best_value = row[0];
        for (candidate_index, &value) in row.iter().enumerate().skip(1) {
            if value > best_value {
                best_value = value;
                best_index = candidate_index;
            }
        }
        indices[e] = best_index;
        proposals[e] = topk_ids[e * top_k + best_index];
    }
    (proposals, indices)
}

fn sampled_walk(
    lattice: &[f32],
    topk_ids: &[i64],
    rows: usize,
    top_k: usize,
    sampling: &SamplingParams<'_>,
) -> (Vec<i64>, Vec<f32>, Vec<usize>) {
    let mut indices = vec![0usize; rows];
    let mut proposals = vec![0i64; rows];
    let mut q_rows = vec![0.0f32; rows * top_k];
    let mut probabilities = vec![0.0f32; top_k];
    for e in 0..rows {
        let predecessor_index = if e == 0 { 0 } else { indices[e - 1] };
        let row_start = (e * top_k + predecessor_index) * top_k;
        let row = &lattice[row_start..row_start + top_k];
        softmax_with_temperature(row, sampling.temperature, &mut probabilities);
        q_rows[e * top_k..(e + 1) * top_k].copy_from_slice(&probabilities);
        let uniform = sampling.uniforms[e];
        let mut cumulative = 0.0f32;
        let mut chosen = top_k - 1;
        for (candidate_index, &probability) in probabilities.iter().enumerate() {
            cumulative += probability;
            if uniform < cumulative {
                chosen = candidate_index;
                break;
            }
        }
        indices[e] = chosen;
        proposals[e] = topk_ids[e * top_k + chosen];
    }
    (proposals, q_rows, indices)
}

fn softmax_with_temperature(logits: &[f32], temperature: f32, output: &mut [f32]) {
    let mut max_logit = f32::NEG_INFINITY;
    for (output_value, &logit) in output.iter_mut().zip(logits.iter()) {
        let scaled = logit / temperature;
        *output_value = scaled;
        if scaled > max_logit {
            max_logit = scaled;
        }
    }
    let mut sum = 0.0f32;
    for value in output.iter_mut() {
        *value = (*value - max_logit).exp();
        sum += *value;
    }
    let inverse_sum = 1.0 / sum;
    for value in output.iter_mut() {
        *value *= inverse_sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static HIDDEN_PROJECTION: [f32; 4] = [0.5, -0.25, 0.75, 0.1];
    static PREDECESSOR_CODEBOOK: [f32; 10] = [0.2, 0.4, 0.1, -0.3, -0.5, 0.6, 0.7, -0.2, -0.1, 0.3];
    static SUCCESSOR_CODEBOOK: [f32; 10] = [0.3, 0.1, -0.2, 0.5, 0.4, -0.6, -0.3, 0.2, 0.6, 0.7];

    struct Fixture {
        spec: SelectorSpec,
        weights: SelectorWeights<'static>,
    }

    fn fixture() -> Fixture {
        Fixture {
            spec: SelectorSpec {
                hidden_size: 2,
                rank: 2,
                top_k: 3,
                vocab_size: 5,
                output_multiplier: 1.0,
            },
            weights: SelectorWeights {
                hidden_projection: &HIDDEN_PROJECTION,
                predecessor_codebook: &PREDECESSOR_CODEBOOK,
                successor_codebook: &SUCCESSOR_CODEBOOK,
            },
        }
    }

    fn input() -> SelectorInput<'static> {
        SelectorInput {
            hidden_rows: &[1.0, 2.0, 0.5, -1.0],
            topk_ids: &[0, 1, 2, 2, 3, 4],
            topk_logits: &[1.0, 2.0, 3.0, 0.5, 0.25, 0.0],
            anchor_token_id: 1,
        }
    }

    fn sampling() -> SamplingParams<'static> {
        SamplingParams {
            temperature: 1.0,
            uniforms: &[0.31, 0.72],
        }
    }

    #[test]
    fn selector_builds_lattice_greedy_and_sampled_paths() {
        let fixture = fixture();
        let output =
            select(&fixture.weights, &fixture.spec, &input(), &sampling()).expect("select");
        assert_eq!(output.hidden_projection.len(), 2 * 2);
        assert!((output.hidden_projection[0] - 0.0).abs() < 1e-6);
        assert!((output.hidden_projection[1] - 0.95).abs() < 1e-6);
        assert!((output.hidden_projection[2] - 0.5).abs() < 1e-6);
        assert!((output.hidden_projection[3] - 0.275).abs() < 1e-6);
        assert_eq!(output.lattice.len(), 2 * 3 * 3);
        assert_eq!(output.proposals_greedy.len(), 2);
        assert_eq!(output.proposals_sampled.len(), 2);
        assert_eq!(output.q_rows_sampled.len(), 2 * 3);
        for row in output.q_rows_sampled.as_chunks::<3>().0 {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
        let input_ids = input().topk_ids;
        for row in 0..2usize {
            let proposal = output.proposals_sampled[row];
            let candidates = &input_ids[row * 3..(row + 1) * 3];
            assert!(
                candidates.contains(&proposal),
                "proposal {proposal} must lie in q candidate support {candidates:?}"
            );
        }
        assert!((output.lattice[0] - 0.9715).abs() < 1e-5);
    }

    #[test]
    fn greedy_walk_uses_previous_choice_and_breaks_ties_to_first() {
        let lattice = vec![
            0.1, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 9.0, 9.0, 0.2, 0.1, 0.25, 9.0, 9.0,
            9.0,
        ];
        let topk_ids = [10, 11, 12, 20, 21, 22];
        let (proposals, indices) = greedy_walk(&lattice, &topk_ids, 2, 3);
        assert_eq!(indices, vec![1, 2]);
        assert_eq!(proposals, vec![11, 22]);
    }

    #[test]
    fn sampled_walk_matches_inverse_cdf_and_uses_previous_choice() {
        let lattice = vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 100.0, -1.0, 0.0, 0.0,
            0.0,
        ];
        let topk_ids = [10, 11, 12, 20, 21, 22];
        let params = SamplingParams {
            temperature: 1.0,
            uniforms: &[0.5, 0.72],
        };
        let (proposals, q_rows, indices) = sampled_walk(&lattice, &topk_ids, 2, 3, &params);
        assert_eq!(indices, vec![1, 1]);
        assert_eq!(proposals, vec![11, 21]);
        for &probability in &q_rows[..3] {
            assert!((probability - 1.0 / 3.0).abs() < 1e-6);
        }
        assert!(q_rows[3] < 1e-6);
        assert!(q_rows[4] > 0.999);
        assert!(q_rows[5] < 1e-6);
    }

    #[test]
    fn temperature_scales_probabilities() {
        let mut cold = [0.0f32; 3];
        let mut hot = [0.0f32; 3];
        let logits = [1.0, 2.0, 3.0];
        softmax_with_temperature(&logits, 0.5, &mut cold);
        softmax_with_temperature(&logits, 2.0, &mut hot);
        assert!(cold[2] > hot[2]);
        assert!(cold[0] < hot[0]);
    }

    #[test]
    fn rejects_invalid_selector_inputs() {
        let fixture = fixture();
        let valid_input = input();
        let valid_sampling = sampling();

        let bad = SelectorInput {
            hidden_rows: &[],
            ..valid_input.clone()
        };
        assert!(matches!(
            select(&fixture.weights, &fixture.spec, &bad, &valid_sampling),
            Err(DraftError::Selector(_))
        ));

        let bad = SelectorInput {
            hidden_rows: &[1.0, 2.0],
            ..valid_input.clone()
        };
        assert!(matches!(
            select(&fixture.weights, &fixture.spec, &bad, &valid_sampling),
            Err(DraftError::Selector(_))
        ));

        let bad = SelectorInput {
            topk_ids: &[0, 1, 2, 2, 3, 5],
            ..valid_input.clone()
        };
        assert!(matches!(
            select(&fixture.weights, &fixture.spec, &bad, &valid_sampling),
            Err(DraftError::Selector(_))
        ));

        let bad = SelectorInput {
            anchor_token_id: -1,
            ..valid_input.clone()
        };
        assert!(matches!(
            select(&fixture.weights, &fixture.spec, &bad, &valid_sampling),
            Err(DraftError::Selector(_))
        ));

        let bad = SelectorInput {
            topk_logits: &[1.0, 2.0, 3.0],
            ..valid_input.clone()
        };
        assert!(matches!(
            select(&fixture.weights, &fixture.spec, &bad, &valid_sampling),
            Err(DraftError::Selector(_))
        ));

        let bad_sampling = SamplingParams {
            temperature: 0.0,
            uniforms: &[0.5, 0.5],
        };
        assert!(matches!(
            select(&fixture.weights, &fixture.spec, &valid_input, &bad_sampling),
            Err(DraftError::Selector(_))
        ));

        let bad_sampling = SamplingParams {
            temperature: 1.0,
            uniforms: &[0.5, 1.0],
        };
        assert!(matches!(
            select(&fixture.weights, &fixture.spec, &valid_input, &bad_sampling),
            Err(DraftError::Selector(_))
        ));

        let bad_sampling = SamplingParams {
            temperature: 1.0,
            uniforms: &[0.5],
        };
        assert!(matches!(
            select(&fixture.weights, &fixture.spec, &valid_input, &bad_sampling),
            Err(DraftError::Selector(_))
        ));
    }
}
