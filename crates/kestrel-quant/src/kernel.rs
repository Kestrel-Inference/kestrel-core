// SPDX-License-Identifier: Apache-2.0

use rayon::prelude::*;

use crate::silu_f32;

/// Minimum combined row-dot work (`gate_up.rows * cols + down.rows * down.cols`)
/// before the parallel expert kernel engages Rayon row parallelism.
pub(crate) const PARALLEL_ROW_WORK_THRESHOLD: usize = 64 * 1024;

/// Rows handled per Rayon chunk in parallel expert kernels. Rows are
/// independent, so chunking never changes per-row accumulation order.
pub(crate) const PARALLEL_ROW_CHUNK: usize = 8;

#[inline]
pub(crate) fn compute_expert_forward<G, D, E>(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up_dot: G,
    down_dot: D,
    mid: &mut [f32],
) -> Result<(), E>
where
    G: Fn(usize, &[f32]) -> Result<f32, E>,
    D: Fn(usize, &[f32]) -> Result<f32, E>,
{
    let intermediate = mid.len();
    for (d, mid_value) in mid.iter_mut().enumerate() {
        let gate = gate_up_dot(d, x)?;
        let up = gate_up_dot(intermediate + d, x)?;
        *mid_value = silu_f32(gate) * up;
    }
    let mid_slice: &[f32] = mid;
    for (h, out_value) in out.iter_mut().enumerate() {
        let acc = down_dot(h, mid_slice)?;
        *out_value += prob * acc;
    }
    Ok(())
}

#[inline]
pub(crate) fn compute_expert_forward_parallel<G, D, E>(
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up_dot: G,
    down_dot: D,
    mid: &mut [f32],
) -> Result<(), E>
where
    G: Fn(usize, &[f32]) -> Result<f32, E> + Sync,
    D: Fn(usize, &[f32]) -> Result<f32, E> + Sync,
    E: Send,
{
    let intermediate = mid.len();
    mid.par_chunks_mut(PARALLEL_ROW_CHUNK)
        .enumerate()
        .try_for_each(|(chunk_index, chunk)| -> Result<(), E> {
            let base = chunk_index * PARALLEL_ROW_CHUNK;
            for (offset, mid_value) in chunk.iter_mut().enumerate() {
                let d = base + offset;
                let gate = gate_up_dot(d, x)?;
                let up = gate_up_dot(intermediate + d, x)?;
                *mid_value = silu_f32(gate) * up;
            }
            Ok(())
        })?;
    let mid_slice: &[f32] = mid;
    out.par_chunks_mut(PARALLEL_ROW_CHUNK)
        .enumerate()
        .try_for_each(|(chunk_index, chunk)| -> Result<(), E> {
            let base = chunk_index * PARALLEL_ROW_CHUNK;
            for (offset, out_value) in chunk.iter_mut().enumerate() {
                let h = base + offset;
                let acc = down_dot(h, mid_slice)?;
                *out_value += prob * acc;
            }
            Ok(())
        })
}
