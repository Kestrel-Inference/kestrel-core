// SPDX-License-Identifier: Apache-2.0

/// Generic default for [`resolve_mrope_config`]: M-RoPE axes use contiguous
/// per-axis sections unless config explicitly requests interleaving.
pub const DEFAULT_MROPE_INTERLEAVED: bool = false;

/// Returns the generic symmetric 3-axis M-RoPE half-dimension split `[sec_t, sec_h, sec_w]`
/// summing to `rotary_dim / 2`.
///
/// The remainder of `(rotary_dim / 2) / 3` is assigned to the leading axes so the split is
/// balanced (`rotary_dim = 64 -> [11, 11, 10]`, `rotary_dim = 128 -> [22, 21, 21]`).
#[inline]
pub fn default_mrope_section(rotary_dim: usize) -> [i32; 3] {
    let half = (rotary_dim / 2) as i32;
    let base = half / 3;
    let remainder = half - base * 3;
    match remainder {
        0 => [base, base, base],
        1 => [base + 1, base, base],
        _ => [base + 1, base + 1, base],
    }
}

/// Resolves `(mrope_section, mrope_interleaved)` from `rotary_dim` and optional explicit
/// values supplied by HuggingFace `config.json`.
///
/// A valid explicit section (three non-negative values summing to `rotary_dim / 2`) is
/// used verbatim; otherwise the generic [`default_mrope_section`] split is returned.
/// `explicit_interleaved` overrides [`DEFAULT_MROPE_INTERLEAVED`] when present.
pub fn resolve_mrope_config(
    rotary_dim: usize,
    explicit_section: Option<[i32; 3]>,
    explicit_interleaved: Option<bool>,
) -> ([i32; 3], bool) {
    let section = explicit_section
        .filter(|values| {
            values.iter().try_fold(0usize, |sum, &value| {
                sum.checked_add(usize::try_from(value).ok()?)
            }) == Some(rotary_dim / 2)
        })
        .unwrap_or_else(|| default_mrope_section(rotary_dim));
    let interleaved = explicit_interleaved.unwrap_or(DEFAULT_MROPE_INTERLEAVED);
    (section, interleaved)
}

/// Builds exact 3D M-RoPE `[T, H, W]` coordinates for every token in a prompt of
/// length `total_len` containing `media_spans` `(token_offset, [grid_t, grid_h, grid_w])`.
///
/// - Text tokens receive `[p, p, p]` with `p` incrementing by 1 per text token.
/// - Image/video tokens at `token_offset` with post-merge grid `[grid_t, grid_h, grid_w]`
///   receive `[p + t, p + h, p + w]` for `t in 0..grid_t, h in 0..grid_h, w in 0..grid_w`,
///   and advance the subsequent text position counter by `max(grid_t, grid_h, grid_w)`.
/// - Returns `(positions_3d, mrope_position_delta)` where
///   `mrope_position_delta = next_decode_pos - (total_len as i32)` so decode tokens at
///   logical 1D position `pos` map to RoPE position `pos + mrope_position_delta`.
pub fn build_mrope_3d_positions(
    total_len: usize,
    media_spans: &[(usize, [i32; 3])],
) -> (Vec<[i32; 3]>, i32) {
    let mut positions = Vec::with_capacity(total_len);
    if total_len == 0 {
        return (positions, 0);
    }

    let mut spans: Vec<(usize, [i32; 3])> = media_spans.to_vec();
    spans.sort_by_key(|&(offset, _)| offset);

    let mut cursor: usize = 0;
    let mut next_pos: i32 = 0;

    for (offset, [gt, gh, gw]) in spans {
        let clamped_off = offset.min(total_len);
        while cursor < clamped_off {
            positions.push([next_pos, next_pos, next_pos]);
            next_pos += 1;
            cursor += 1;
        }
        if cursor >= total_len {
            break;
        }
        let t_dim = gt.max(0);
        let h_dim = gh.max(0);
        let w_dim = gw.max(0);
        let base = next_pos;
        'span: for t in 0..t_dim {
            for h in 0..h_dim {
                for w in 0..w_dim {
                    if cursor >= total_len {
                        break 'span;
                    }
                    positions.push([base + t, base + h, base + w]);
                    cursor += 1;
                }
            }
        }
        let max_dim = t_dim.max(h_dim).max(w_dim);
        next_pos = base + max_dim;
    }

    while cursor < total_len {
        positions.push([next_pos, next_pos, next_pos]);
        next_pos += 1;
        cursor += 1;
    }

    let delta = next_pos - (total_len as i32);
    (positions, delta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mrope_pure_text_identity() {
        let (pos, delta) = build_mrope_3d_positions(5, &[]);
        assert_eq!(
            pos,
            vec![[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]]
        );
        assert_eq!(delta, 0);
    }

    #[test]
    fn test_mrope_single_image_2x2() {
        // 3 text tokens [0..3), 1x2x2 image [3..7), 3 trailing text tokens [7..10).
        let (pos, delta) = build_mrope_3d_positions(10, &[(3, [1, 2, 2])]);
        assert_eq!(
            pos,
            vec![
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [3, 3, 3],
                [3, 3, 4],
                [3, 4, 3],
                [3, 4, 4],
                [5, 5, 5],
                [6, 6, 6],
                [7, 7, 7],
            ]
        );
        // next_pos = 8, total_len = 10 -> delta = -2
        assert_eq!(delta, -2);
    }

    #[test]
    fn test_mrope_multi_image_unsorted_spans() {
        // Text [0..2), img1 1x2x3 [2..8), text [8..10), img2 1x2x2 [10..14), text [14..16).
        let (pos, delta) = build_mrope_3d_positions(16, &[(10, [1, 2, 2]), (2, [1, 2, 3])]);
        assert_eq!(pos.len(), 16);
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[1], [1, 1, 1]);
        // img1 base=2, dims=(1,2,3) -> max_dim=3 -> next_pos=5
        assert_eq!(pos[2], [2, 2, 2]);
        assert_eq!(pos[4], [2, 2, 4]);
        assert_eq!(pos[7], [2, 3, 4]);
        // text [8..10) -> 5, 6
        assert_eq!(pos[8], [5, 5, 5]);
        assert_eq!(pos[9], [6, 6, 6]);
        // img2 base=7, dims=(1,2,2) -> max_dim=2 -> next_pos=9
        assert_eq!(pos[10], [7, 7, 7]);
        assert_eq!(pos[13], [7, 8, 8]);
        // trailing text [14..16) -> 9, 10; next_pos = 11
        assert_eq!(pos[14], [9, 9, 9]);
        assert_eq!(pos[15], [10, 10, 10]);
        assert_eq!(delta, 11 - 16);
    }

    #[test]
    fn test_mrope_multi_frame_video() {
        // Text [0..2), video 3x2x2=12 tokens [2..14), trailing text [14..16).
        let (pos, delta) = build_mrope_3d_positions(16, &[(2, [3, 2, 2])]);
        assert_eq!(pos.len(), 16);
        // Frame group t=0..3, h=0..2, w=0..2 with base=2
        assert_eq!(pos[2], [2, 2, 2]); // (0, 0, 0)
        assert_eq!(pos[5], [2, 3, 3]); // (0, 1, 1)
        assert_eq!(pos[6], [3, 2, 2]); // (1, 0, 0)
        assert_eq!(pos[10], [4, 2, 2]); // (2, 0, 0)
        assert_eq!(pos[13], [4, 3, 3]); // (2, 1, 1)
        // max(3, 2, 2) = 3 -> trailing text starts at 2 + 3 = 5
        assert_eq!(pos[14], [5, 5, 5]);
        assert_eq!(pos[15], [6, 6, 6]);
        assert_eq!(delta, 7 - 16);
    }

    #[test]
    fn test_default_mrope_sections_generic_symmetric_split() {
        assert_eq!(default_mrope_section(64), [11, 11, 10]);
        assert_eq!(default_mrope_section(128), [22, 21, 21]);
        assert_eq!(default_mrope_section(96), [16, 16, 16]);
        assert_eq!(default_mrope_section(0), [0, 0, 0]);
        for rotary_dim in [2, 16, 32, 64, 96, 128, 256] {
            let section = default_mrope_section(rotary_dim);
            assert_eq!(
                section.iter().map(|&v| v as usize).sum::<usize>(),
                rotary_dim / 2
            );
            assert!(section[0] >= section[1] && section[1] >= section[2]);
            assert!(section[0] - section[2] <= 1);
        }
    }

    #[test]
    fn overflowing_explicit_sections_cannot_match_by_saturation() {
        let dim = i32::MAX as usize * 2;
        let (section, _) = resolve_mrope_config(dim, Some([i32::MAX, 1, 0]), None);
        assert_eq!(section, default_mrope_section(dim));
    }

    #[test]
    fn test_resolve_mrope_config_explicit_and_generic_fallback() {
        // Explicit valid section and interleaving are used verbatim.
        assert_eq!(
            resolve_mrope_config(128, Some([16, 24, 24]), Some(true)),
            ([16, 24, 24], true)
        );
        assert_eq!(
            resolve_mrope_config(64, Some([10, 11, 11]), Some(false)),
            ([10, 11, 11], false)
        );
        // Missing explicit values fall back to the generic section split and default layout.
        assert_eq!(
            resolve_mrope_config(128, None, None),
            ([22, 21, 21], DEFAULT_MROPE_INTERLEAVED)
        );
        assert_eq!(
            resolve_mrope_config(64, None, Some(true)),
            ([11, 11, 10], true)
        );
        // Invalid explicit sections (negative or wrong sum) fall back to the generic split.
        assert_eq!(
            resolve_mrope_config(128, Some([10, 10, 10]), Some(false)),
            ([22, 21, 21], false)
        );
        assert_eq!(
            resolve_mrope_config(64, Some([-1, 17, 16]), None),
            ([11, 11, 10], DEFAULT_MROPE_INTERLEAVED)
        );
    }
}
