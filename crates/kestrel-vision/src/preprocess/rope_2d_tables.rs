// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context, Result, bail};
/// Precomputed FP32 2D RoPE frequency tables and cumulative sequence boundaries.
#[derive(Debug, Clone)]
pub struct Rope2DTables {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub cu_seqlens: Vec<i32>,
    pub total_tokens: usize,
    pub half_dim: usize,
}

/// Builds exact FP64-evaluated 2D `(h_idx, w_idx)` RoPE `(cos, sin)` tables `[total_tokens, D/2]`
/// for an arbitrary multi-image list of `(grid_h, grid_w)`.
pub fn build_rope_2d_tables(
    grids: &[(usize, usize)],
    head_dim: usize,
    merge_size: usize,
    rope_theta: f64,
    merge_grouped: bool,
) -> Result<Rope2DTables> {
    if head_dim < 4
        || !head_dim.is_multiple_of(4)
        || merge_size == 0
        || !(rope_theta > 0.0 && rope_theta.is_finite())
    {
        bail!(
            "build_rope_2d_tables: invalid head_dim={head_dim}, merge_size={merge_size}, theta={rope_theta}"
        );
    }
    let half_dim = head_dim / 2;
    let quarter_dim = half_dim / 2;
    let mut cu_seqlens = Vec::with_capacity(grids.len() + 1);
    cu_seqlens.push(0i32);
    let mut total_tokens: usize = 0;
    for &(gh, gw) in grids {
        if merge_grouped && (gh % merge_size != 0 || gw % merge_size != 0) {
            bail!("build_rope_2d_tables: grid {gh}x{gw} not divisible by merge_size {merge_size}");
        }
        let n = gh.checked_mul(gw).context("grid token count overflow")?;
        total_tokens = total_tokens
            .checked_add(n)
            .context("total_tokens overflow")?;
        cu_seqlens.push(i32::try_from(total_tokens).context("total_tokens exceeds i32")?);
    }

    let entries = total_tokens
        .checked_mul(half_dim)
        .context("RoPE table size overflow")?;
    let mut cos = Vec::new();
    let mut sin = Vec::new();
    cos.try_reserve_exact(entries)
        .context("allocating RoPE cosine table")?;
    sin.try_reserve_exact(entries)
        .context("allocating RoPE sine table")?;
    let mut inv_freq = Vec::new();
    inv_freq
        .try_reserve_exact(quarter_dim)
        .context("allocating RoPE frequencies")?;
    inv_freq.extend(
        (0..quarter_dim).map(|j| 1.0 / rope_theta.powf((2 * j) as f64 / (half_dim as f64))),
    );
    let push_coord = |h_idx: usize, w_idx: usize, cos: &mut Vec<f32>, sin: &mut Vec<f32>| {
        for index in [h_idx, w_idx] {
            for &freq in &inv_freq {
                // Evaluate phases in FP64 before storing the backend's FP32 tables.
                let (s, c) = ((index as f64) * freq).sin_cos();
                let [c, s] = [c, s].map(|v| v as f32);
                cos.push(c);
                sin.push(s);
            }
        }
    };

    for &(gh, gw) in grids {
        if merge_grouped {
            for bh in 0..(gh / merge_size) {
                for bw in 0..(gw / merge_size) {
                    for mh in 0..merge_size {
                        for mw in 0..merge_size {
                            push_coord(
                                bh * merge_size + mh,
                                bw * merge_size + mw,
                                &mut cos,
                                &mut sin,
                            );
                        }
                    }
                }
            }
        } else {
            for h_idx in 0..gh {
                for w_idx in 0..gw {
                    push_coord(h_idx, w_idx, &mut cos, &mut sin);
                }
            }
        }
    }
    Ok(Rope2DTables {
        cos,
        sin,
        cu_seqlens,
        total_tokens,
        half_dim,
    })
}
