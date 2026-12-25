// SPDX-License-Identifier: Apache-2.0

//! Generic planned device-memory estimators for the DFlash2 draft runtime.
//!
//! Estimates cover prepared weights, per-slot ring KV state, and the fixed
//! draft forward workspace allocations. They are conservative load-time
//! charges for host planners; post-load VRAM guards remain enabled.

use kestrel_weights::W4_GROUP_SIZE;

use super::DraftRuntimeError;
use super::common::compute_elem_size;
use super::options::DraftDenseQuant;
use super::workspace::{DraftMetadataLayout, SelectorOutputLayout};
use crate::DraftConfig;

const F32_BYTES: u64 = 4;
const F16_BYTES: u64 = 2;

fn to_u64(value: usize, what: &str) -> Result<u64, DraftRuntimeError> {
    u64::try_from(value).map_err(|_| DraftRuntimeError::Weights(format!("{what} exceeds u64")))
}

fn checked_add(left: u64, right: u64, what: &str) -> Result<u64, DraftRuntimeError> {
    left.checked_add(right)
        .ok_or_else(|| DraftRuntimeError::Weights(format!("{what} overflows u64")))
}

fn checked_add_many(values: &[u64], what: &str) -> Result<u64, DraftRuntimeError> {
    values
        .iter()
        .try_fold(0u64, |total, &value| checked_add(total, value, what))
}

fn product(parts: &[u64], what: &str) -> Result<u64, DraftRuntimeError> {
    parts
        .iter()
        .try_fold(1u64, |total, &value| total.checked_mul(value))
        .ok_or_else(|| DraftRuntimeError::Weights(format!("{what} overflows u64")))
}

fn validate_draft_config(config: &DraftConfig) -> Result<(), DraftRuntimeError> {
    config.validate().map_err(DraftRuntimeError::from)
}

fn prepared_matrix_bytes(
    rows: u64,
    cols: u64,
    mode: DraftDenseQuant,
) -> Result<u64, DraftRuntimeError> {
    match mode {
        // Prepared dense matrices follow the compute dtype layout in
        // `WeightView::host`; charge F32 conservatively because device plugins
        // may keep dense float weights expanded.
        DraftDenseQuant::Native => product(&[rows, cols, F32_BYTES], "dense weight"),
        DraftDenseQuant::W8 => {
            if rows == 0 || cols == 0 {
                return Err(DraftRuntimeError::Weights(
                    "W8 weight dimensions must be positive".to_string(),
                ));
            }
            let data = product(&[rows, cols], "W8 data")?;
            let scales = product(&[rows, F16_BYTES], "W8 scales")?;
            checked_add(data, scales, "W8 weight bytes")
        }
        DraftDenseQuant::W4 => {
            if cols == 0 || !cols.is_multiple_of(W4_GROUP_SIZE) {
                return Err(DraftRuntimeError::Unsupported(format!(
                    "INT4 group-32 weight columns {cols} must be positive and divisible by {W4_GROUP_SIZE}"
                )));
            }
            let data = product(&[rows, cols], "W4 elements")? / 2;
            let groups = cols / W4_GROUP_SIZE;
            let scales = product(&[rows, groups, F16_BYTES], "W4 scales")?;
            checked_add(data, scales, "W4 weight bytes")
        }
        DraftDenseQuant::Nvfp4 => {
            if rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
                return Err(DraftRuntimeError::Unsupported(format!(
                    "NVFP4 weight columns {cols} must be positive and divisible by 16"
                )));
            }
            let data = product(&[rows, cols], "NVFP4 elements")? / 2;
            let groups = cols / 16;
            let scales = product(&[rows, groups], "NVFP4 scales")?;
            let scales = scales
                .checked_add(4)
                .ok_or_else(|| DraftRuntimeError::Weights("NVFP4 scales overflow".into()))?;
            checked_add(data, scales, "NVFP4 weight bytes")
        }
    }
}

/// Estimator for prepared draft matrix and buffer weight bytes.
pub fn estimate_weight_bytes(
    config: &DraftConfig,
    compute_dtype: u32,
    options: super::DraftLoadOptions,
) -> Result<u64, DraftRuntimeError> {
    validate_draft_config(config)?;
    let elem_size = compute_elem_size(compute_dtype)?;
    let hidden = to_u64(config.hidden_size, "hidden_size")?;
    let vocab = to_u64(config.vocab_size, "vocab_size")?;
    let layers = to_u64(config.num_hidden_layers, "num_hidden_layers")?;
    let q_dim = to_u64(config.q_dim(), "q_dim")?;
    let kv_dim = to_u64(config.kv_dim(), "kv_dim")?;
    let head_dim = to_u64(config.head_dim, "head_dim")?;
    let intermediate = to_u64(config.intermediate_size, "intermediate_size")?;
    let two_intermediate = checked_add(intermediate, intermediate, "dflash2 2*intermediate")?;
    let rank = to_u64(config.selector_rank, "selector_rank")?;
    let taps = to_u64(config.num_taps(), "num_taps")?;
    let kernel = to_u64(config.conv_kernel_size, "conv_kernel_size")?;
    let groups = to_u64(config.num_conv_groups(), "num_conv_groups")?;
    let conv_width = product(&[kernel, 2, groups], "dflash2 conv width")?;
    let mode = options.dense;
    let mlp_mode = options.mlp;

    let projection = |rows, cols: u64, mode: DraftDenseQuant| {
        if !config.nvfp4 {
            return prepared_matrix_bytes(rows, cols, mode);
        }
        if !cols.is_multiple_of(16) {
            return Err(DraftRuntimeError::Weights(
                "NVFP4 columns must be divisible by 16".into(),
            ));
        }
        checked_add(
            product(&[rows, cols / 16, 9], "NVFP4 groups")?,
            F32_BYTES,
            "NVFP4 global",
        )
    };
    let fc_tap_bytes = projection(hidden, hidden, mode)?;
    let mut matrix_bytes = product(&[fc_tap_bytes, taps], "dflash2 fc bytes")?;
    matrix_bytes = checked_add(
        matrix_bytes,
        prepared_matrix_bytes(rank, hidden, mode)?,
        "dflash2 weight bytes",
    )?;
    let codebook_bytes =
        prepared_matrix_bytes(vocab, rank, options.codebook_mode(config.nvfp4, rank))?;
    matrix_bytes = checked_add(
        matrix_bytes,
        product(&[2, codebook_bytes], "dflash2 codebook bytes")?,
        "dflash2 weight bytes",
    )?;
    let per_layer_matrix = checked_add_many(
        &[
            projection(q_dim, hidden, mode)?,
            projection(kv_dim, hidden, mode)?,
            projection(kv_dim, hidden, mode)?,
            projection(hidden, q_dim, mode)?,
            prepared_matrix_bytes(conv_width, hidden, mode)?,
            projection(two_intermediate, hidden, mlp_mode)?,
            projection(hidden, intermediate, mlp_mode)?,
            prepared_matrix_bytes(conv_width, hidden, mode)?,
        ],
        "dflash2 layer weight bytes",
    )?;
    matrix_bytes = checked_add(
        matrix_bytes,
        product(&[per_layer_matrix, layers], "dflash2 layer bytes")?,
        "dflash2 weight bytes",
    )?;

    let mut buffer_elems = checked_add(
        0,
        product(&[hidden, 2], "dflash2 top norms")?,
        "dflash2 buffer elements",
    )?;
    let per_layer_buffers = checked_add_many(
        &[
            product(&[hidden, 2], "dflash2 layer norms")?,
            product(&[head_dim, 2], "dflash2 attention norms")?,
            product(&[2, kernel, hidden, 2], "dflash2 conv base kernels")?,
        ],
        "dflash2 layer buffers",
    )?;
    buffer_elems = checked_add(
        buffer_elems,
        product(&[per_layer_buffers, layers], "dflash2 buffer total")?,
        "dflash2 buffer elements",
    )?;
    let buffer_bytes = buffer_elems.checked_mul(elem_size).ok_or_else(|| {
        DraftRuntimeError::Weights("dflash2 buffer bytes overflow u64".to_string())
    })?;
    checked_add(matrix_bytes, buffer_bytes, "dflash2 weight bytes")
}

/// Total per-slot ring KV state bytes for one DFlash2 state slot across all
/// draft layers (`layers * 2 * ring_size * kv_heads * head_dim * elem_size`),
/// where `ring_size = align16(sliding_window + block_size)`.
pub fn estimate_state_slot_bytes(
    config: &DraftConfig,
    compute_dtype: u32,
) -> Result<u64, DraftRuntimeError> {
    validate_draft_config(config)?;
    let elem_size = compute_elem_size(compute_dtype)?;
    let sliding = to_u64(config.sliding_window, "sliding_window")?;
    let block = to_u64(config.block_size, "block_size")?;
    let raw_span = checked_add(sliding, block, "dflash2 ring span")?;
    let align = super::RING_ALIGN as u64;
    let ring_size = raw_span
        .checked_add(align - 1)
        .ok_or_else(|| DraftRuntimeError::Weights("dflash2 ring size overflows u64".to_string()))?
        / align
        * align;
    let layers = to_u64(config.num_hidden_layers, "num_hidden_layers")?;
    let kv_heads = to_u64(config.num_key_value_heads, "num_key_value_heads")?;
    let head_dim = to_u64(config.head_dim, "head_dim")?;
    let elems_per_slot = product(
        &[layers, 2, ring_size, kv_heads, head_dim],
        "dflash2 ring slot",
    )?;
    elems_per_slot.checked_mul(elem_size).ok_or_else(|| {
        DraftRuntimeError::Weights("dflash2 state slot bytes overflow u64".to_string())
    })
}

/// Total ring state bytes for `total_state_slots` DFlash2 slots.
pub fn estimate_state_bytes(
    config: &DraftConfig,
    compute_dtype: u32,
    total_state_slots: usize,
) -> Result<u64, DraftRuntimeError> {
    let slot_bytes = estimate_state_slot_bytes(config, compute_dtype)?;
    let slots = to_u64(total_state_slots, "total_state_slots")?;
    slot_bytes
        .checked_mul(slots)
        .ok_or_else(|| DraftRuntimeError::Weights("dflash2 state bytes overflow u64".to_string()))
}

/// Planned bytes for the persistent draft forward workspace (all activation,
/// projection and metadata buffers, plus the full rotary-cache ceiling even
/// when the device table is still small). Ring KV state is counted separately.
pub fn estimate_workspace_bytes(
    config: &DraftConfig,
    compute_dtype: u32,
    max_context: usize,
) -> Result<u64, DraftRuntimeError> {
    validate_draft_config(config)?;
    if max_context == 0 {
        return Err(DraftRuntimeError::Config(
            "max_context must be positive for draft workspace planning".to_string(),
        ));
    }
    let block = config.block_size;
    let rows = block - 1;
    let chunk = super::workspace::CONTEXT_CHUNK.max(block);
    let meta_capacity = chunk.max(block);
    let hidden = to_u64(config.hidden_size, "hidden_size")?;
    let q_dim = to_u64(config.q_dim(), "q_dim")?;
    let kv_dim = to_u64(config.kv_dim(), "kv_dim")?;
    let intermediate = to_u64(config.intermediate_size, "intermediate_size")?;
    let rank = to_u64(config.selector_rank, "selector_rank")?;
    let top_k = to_u64(config.selector_top_k, "selector_top_k")?;
    let vocab = to_u64(config.vocab_size, "vocab_size")?;
    let conv_width = product(
        &[
            to_u64(config.conv_kernel_size, "conv_kernel_size")?,
            2,
            to_u64(config.num_conv_groups(), "num_conv_groups")?,
        ],
        "dflash2 conv width",
    )?;
    let b = to_u64(block, "block_size")?;
    let r = to_u64(rows, "block proposal rows")?;
    let c = to_u64(chunk, "context chunk capacity")?;
    let elem_size = compute_elem_size(compute_dtype)?;

    let mut total = 0u64;
    let mut add = |bytes: u64| -> Result<(), DraftRuntimeError> {
        total = checked_add(total, bytes, "dflash2 workspace bytes")?;
        Ok(())
    };
    let elem_bytes =
        |elements: u64, bytes_per: u64, what: &str| -> Result<u64, DraftRuntimeError> {
            elements
                .checked_mul(bytes_per)
                .ok_or_else(|| DraftRuntimeError::Weights(format!("{what} bytes overflow u64")))
        };

    // Block workspace activations.
    for (name, shape) in [
        ("hidden_a", &[b, hidden][..]),
        ("hidden_b", &[b, hidden][..]),
        ("norm", &[b, hidden][..]),
        ("conv_in", &[b, hidden][..]),
        ("conv_finish", &[b, hidden][..]),
        ("linear_out", &[b, hidden][..]),
        ("delta", &[b, conv_width][..]),
        ("q_raw", &[b, q_dim][..]),
        ("q", &[b, q_dim][..]),
        ("k_raw", &[b, kv_dim][..]),
        ("k", &[b, kv_dim][..]),
        ("v", &[b, kv_dim][..]),
        ("attn_out", &[b, q_dim][..]),
        ("gate_up", &[b, 2, intermediate][..]),
        ("mlp_hidden", &[b, intermediate][..]),
        ("final_hidden", &[b, hidden][..]),
        ("hidden_proj", &[r, rank][..]),
        ("logits", &[r, vocab][..]),
    ] {
        add(elem_bytes(product(shape, name)?, elem_size, name)?)?;
    }
    add(elem_bytes(
        product(&[r, top_k], "topk_logits")?,
        4,
        "topk_logits",
    )?)?;
    add(SelectorOutputLayout::new(rows, config.selector_top_k)?.total_bytes)?;
    for (name, shape) in [
        ("ctx_proj", &[c, hidden][..]),
        ("ctx_norm", &[c, hidden][..]),
        ("ctx_dummy_q", &[c, q_dim][..]),
        ("ctx_k_raw", &[c, kv_dim][..]),
        ("ctx_k", &[c, kv_dim][..]),
        ("ctx_v", &[c, kv_dim][..]),
    ] {
        add(elem_bytes(product(shape, name)?, elem_size, name)?)?;
    } // Rotary cache: [max_context + block_size, head_dim] F32.
    let rope_positions = max_context
        .checked_add(block)
        .ok_or_else(|| DraftRuntimeError::Weights("dflash2 rope positions overflow".to_string()))?;
    add(elem_bytes(
        product(
            &[
                to_u64(rope_positions, "rope_max_positions")?,
                to_u64(config.head_dim, "head_dim")?,
            ],
            "rope cache",
        )?,
        F32_BYTES,
        "rope cache",
    )?)?;

    // Persistent upload metadata buffer.
    add(DraftMetadataLayout::new(meta_capacity, rows)?.total_bytes)?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use kestrel_backend_abi::KESTREL_DTYPE_F32;

    use super::{
        estimate_state_bytes, estimate_state_slot_bytes, estimate_weight_bytes,
        estimate_workspace_bytes,
    };
    use crate::DraftConfig;
    use crate::runtime::{DraftDenseQuant, DraftLoadOptions};

    fn tiny_config() -> DraftConfig {
        DraftConfig {
            is_causal: true,
            nvfp4: false,
            hidden_size: 32,
            vocab_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            sliding_window: 40,
            block_size: 8,
            target_layer_ids: vec![0, 1],
            mask_token_id: 7,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 8,
            selector_top_k: 4,
            output_multiplier: 1.0,
        }
    }

    #[test]
    #[ignore = "requires a built CPU backend in KESTREL_REF_PLUGIN_PATH"]
    fn draft_rope_capacity_tracks_absolute_positions() {
        let path = std::env::var_os("KESTREL_REF_PLUGIN_PATH").expect("CPU backend");
        let plugin = kestrel_backend::Plugin::load(std::path::Path::new(&path)).expect("plugin");
        let ctx = plugin.open_context(0).expect("context");
        let stream = ctx.create_stream().expect("stream");
        let config = tiny_config();
        let mut ws = crate::runtime::workspace::allocate(&ctx, &stream, &config, 4, 1_048_584)
            .expect("workspace");
        let cache = &mut ws.rope_cache;
        assert_eq!(
            cache.view(8).expect("initial").buffer().len(),
            16_392 * 8 * 4
        );
        cache
            .ensure(&ctx, &stream, &config, 48_100)
            .expect("offset");
        cache.ensure(&ctx, &stream, &config, 8).expect("reuse");
        assert!(cache.ensure(&ctx, &stream, &config, 1_048_585).is_err());
        let table = cache.view(8).expect("grown");
        assert_eq!(table.shape(), &[65_544, 8]);
        let mut last_row = [0; 32];
        ctx.copy_d2h(&stream, table.buffer(), 65_543 * 32, &mut last_row)
            .expect("row");
        stream.sync().expect("sync");
        assert_eq!(last_row[..4], (65_543.0f64.cos() as f32).to_ne_bytes());
        assert_eq!(last_row[16..20], (65_543.0f64.sin() as f32).to_ne_bytes());
    }

    #[test]
    fn weight_estimates_are_ordered_native_w8_w4_and_validate_w4() {
        let config = tiny_config();
        let native = estimate_weight_bytes(
            &config,
            KESTREL_DTYPE_F32,
            DraftLoadOptions::new(DraftDenseQuant::Native),
        )
        .expect("native");
        let w8 = estimate_weight_bytes(
            &config,
            KESTREL_DTYPE_F32,
            DraftLoadOptions::new(DraftDenseQuant::W8),
        )
        .expect("w8");
        let w4 = estimate_weight_bytes(
            &config,
            KESTREL_DTYPE_F32,
            DraftLoadOptions::new(DraftDenseQuant::W4),
        )
        .expect("w4");
        assert!(w4 < w8 && w8 < native, "w4={w4} w8={w8} native={native}");
        let mut bad = config;
        bad.intermediate_size = 30;
        assert!(
            estimate_weight_bytes(
                &bad,
                KESTREL_DTYPE_F32,
                DraftLoadOptions::new(DraftDenseQuant::W4)
            )
            .is_err()
        );
    }

    #[test]
    fn state_and_workspace_estimates_are_positive_and_scale() {
        let config = tiny_config();
        let slot = estimate_state_slot_bytes(&config, KESTREL_DTYPE_F32).expect("slot");
        let ring_size = 48u64; // align16(40 + 8)
        assert_eq!(slot, 2 * 2 * ring_size * 2 * 8 * 4);
        assert_eq!(
            estimate_state_bytes(&config, KESTREL_DTYPE_F32, 3).expect("slots"),
            slot * 3
        );
        let workspace =
            estimate_workspace_bytes(&config, KESTREL_DTYPE_F32, 256).expect("workspace");
        let larger =
            estimate_workspace_bytes(&config, KESTREL_DTYPE_F32, 512).expect("larger workspace");
        assert!(workspace > 0);
        assert!(larger >= workspace);
    }
}
