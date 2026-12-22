// SPDX-License-Identifier: Apache-2.0

//! RoPE positions are absolute even when draft KV wraps around the ring.
use kestrel_backend::{Buffer, Context, Stream, TensorView};
use kestrel_backend_abi::KESTREL_DTYPE_F32;

use super::DraftRuntimeError as ModelError;
use super::common::{alloc_shape, backend_error, f32s_to_ne_bytes, to_u64, view};
use crate::DraftConfig;

const INITIAL_CONTEXT: usize = 16 * 1024;
const STAGING_FLOATS: usize = 1024 * 1024 / size_of::<f32>();

pub(super) struct RopeCache {
    limit: usize,
    table: Option<Table>,
    generation: u64,
}

struct Table {
    positions: usize,
    buffer: Buffer,
}

fn table_positions(needed: usize, block: usize, limit: usize) -> Result<usize, ModelError> {
    if needed > limit {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 positions {needed} exceed rope capacity {limit}"
        )));
    }
    // Leave room for a whole proposal at an exact context boundary.
    let context = needed.saturating_sub(block).max(INITIAL_CONTEXT);
    Ok(context
        .checked_next_power_of_two()
        .and_then(|n| n.checked_add(block))
        .unwrap_or(limit)
        .min(limit))
}

impl RopeCache {
    pub(super) fn new(
        ctx: &Context,
        stream: &Stream,
        config: &DraftConfig,
        limit: usize,
    ) -> Result<Self, ModelError> {
        let mut cache = Self {
            limit,
            table: None,
            generation: 0,
        };
        cache.ensure(ctx, stream, config, 0)?;
        Ok(cache)
    }

    pub(super) fn ensure(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        config: &DraftConfig,
        needed: usize,
    ) -> Result<(), ModelError> {
        if self.table.as_ref().is_some_and(|t| t.positions >= needed) {
            return Ok(());
        }
        let positions = table_positions(needed, config.block_size, self.limit)?;
        let values = kestrel_weights::rotary_cache_values(
            positions,
            config.head_dim,
            f64::from(config.rope_theta),
        )
        .map_err(|error| ModelError::Backend(error.to_string()))?;

        // Drain all reads before releasing the old device table. Planning
        // budgets one table. A failed upload leaves no stale view and the next
        // request can rebuild from its own absolute position.
        if self.table.is_some() {
            stream.sync().map_err(backend_error)?;
            self.table = None;
        }
        let buffer = alloc_shape(ctx, &[to_u64(values.len(), "rope values")?], 4)?;
        let mut offset = 0;
        for chunk in values.chunks(STAGING_FLOATS) {
            let bytes = f32s_to_ne_bytes(chunk);
            ctx.copy_h2d(stream, &bytes, &buffer, offset)
                .map_err(backend_error)?;
            offset += to_u64(bytes.len(), "rope upload bytes")?;
        }
        self.table = Some(Table { positions, buffer });
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    pub(super) fn generation(&self) -> u64 {
        self.generation
    }

    pub(super) fn view(&self, head_dim: u64) -> Result<TensorView<'_>, ModelError> {
        let table = self
            .table
            .as_ref()
            .ok_or_else(|| ModelError::Backend("dflash2 rotary table unavailable".into()))?;
        view(
            &table.buffer,
            KESTREL_DTYPE_F32,
            &[table.positions as u64, head_dim],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::table_positions;

    #[test]
    fn table_includes_the_last_block_and_clips_to_the_exact_limit() {
        for (needed, expected) in [
            (0, 16_400),
            (16_400, 16_400),
            (16_401, 32_784),
            (32_785, 65_552),
            (98_000, 100_016),
            (100_016, 100_016),
        ] {
            assert_eq!(
                table_positions(needed, 16, 100_016).expect("capacity"),
                expected
            );
        }
        assert!(table_positions(100_017, 16, 100_016).is_err());
        assert_eq!(table_positions(0, 8, 264).expect("small model"), 264);
        assert_eq!(
            table_positions(usize::MAX, 8, usize::MAX).expect("rounding"),
            usize::MAX
        );
    }
}
