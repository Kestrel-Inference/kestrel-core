// SPDX-License-Identifier: Apache-2.0

use crate::WeightError;

/// Generates the split-half RoPE tensor used by dense and draft weights.
/// Each row stores all cosines followed by all sines, rounded after evaluating
/// the phase in binary64.
pub fn rotary_cache_values(
    positions: usize,
    width: usize,
    theta: f64,
) -> Result<Vec<f32>, WeightError> {
    if positions == 0 || width == 0 || !width.is_multiple_of(2) {
        return Err(WeightError::Shape(format!(
            "invalid rotary cache shape [{positions}, {width}]"
        )));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(WeightError::Conversion(
            "rotary theta must be finite and positive".into(),
        ));
    }
    let count = positions
        .checked_mul(width)
        .ok_or_else(|| WeightError::Shape("rotary cache size overflows".into()))?;
    let half = width / 2;
    let mut table = Vec::new();
    table
        .try_reserve_exact(count)
        .map_err(|e| WeightError::Shape(format!("rotary cache: {e}")))?;
    let mut frequencies = Vec::new();
    frequencies
        .try_reserve_exact(half)
        .map_err(|e| WeightError::Shape(format!("rotary frequencies: {e}")))?;
    frequencies.extend((0..half).map(|index| theta.powf(-2.0 * index as f64 / width as f64)));
    table.resize(count, 0.0);
    for (position, row) in table.chunks_exact_mut(width).enumerate() {
        let (cosines, sines) = row.split_at_mut(half);
        for (i, &frequency) in frequencies.iter().enumerate() {
            let angle = position as f64 * frequency;
            [cosines[i], sines[i]] = [angle.cos(), angle.sin()].map(|v| v as f32);
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::rotary_cache_values;

    #[test]
    fn split_half_tables_round_after_phase_evaluation() {
        let values = rotary_cache_values(3, 4, 100.0).expect("table");
        assert_eq!(&values[..4], &[1.0, 1.0, 0.0, 0.0]);
        assert_eq!(
            &values[8..],
            &[
                2.0f64.cos() as f32,
                0.2f64.cos() as f32,
                2.0f64.sin() as f32,
                0.2f64.sin() as f32
            ]
        );
        for (n, width, theta) in [
            (0, 4, 1.0),
            (1, 0, 1.0),
            (1, 3, 1.0),
            (1, 2, f64::NAN),
            (usize::MAX, 2, 1.0),
        ] {
            assert!(rotary_cache_values(n, width, theta).is_err());
        }
    }
}
