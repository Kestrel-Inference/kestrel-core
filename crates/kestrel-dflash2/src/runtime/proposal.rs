// SPDX-License-Identifier: Apache-2.0

//! Host parsing for the combined DFlash2 selector output buffer.

use super::{DraftBlockProposal, DraftRuntimeError as ModelError};

pub(super) fn parse_proposal(
    bytes: &[u8],
    layout: super::workspace::SelectorOutputLayout,
    proposal_rows: usize,
    top_k: usize,
) -> Result<DraftBlockProposal, ModelError> {
    let q_elements = proposal_rows.checked_mul(top_k).ok_or_else(|| {
        ModelError::Backend("dflash2 selector q element count overflows usize".into())
    })?;
    let proposals = read_selector_u32(bytes, layout.proposals_offset, proposal_rows, "proposals")?;
    let candidate_ids = read_selector_u32(
        bytes,
        layout.candidate_ids_offset,
        q_elements,
        "candidate ids",
    )?;
    let q_probs = read_selector_f32(bytes, layout.q_offset, q_elements, "q probs")?;
    Ok(DraftBlockProposal {
        proposals,
        candidate_ids,
        q_probs,
        top_k,
    })
}

fn selector_host_slice<'a>(
    bytes: &'a [u8],
    offset: u64,
    count: usize,
    what: &str,
) -> Result<&'a [[u8; 4]], ModelError> {
    let start = usize::try_from(offset).map_err(|_| {
        ModelError::Backend(format!("dflash2 selector {what} offset exceeds usize"))
    })?;
    let len = count
        .checked_mul(4)
        .ok_or_else(|| ModelError::Backend(format!("dflash2 selector {what} length overflows")))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| ModelError::Backend(format!("dflash2 selector {what} range overflows")))?;
    let slice = bytes.get(start..end).ok_or_else(|| {
        ModelError::Backend(format!(
            "dflash2 selector {what} host range is out of bounds"
        ))
    })?;
    let (chunks, remainder) = slice.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(ModelError::Backend(format!(
            "dflash2 selector {what} is not 4-byte aligned"
        )));
    }
    Ok(chunks)
}

fn read_selector_u32(
    bytes: &[u8],
    offset: u64,
    count: usize,
    what: &str,
) -> Result<Vec<u32>, ModelError> {
    let chunks = selector_host_slice(bytes, offset, count, what)?;
    Ok(chunks
        .iter()
        .map(|&word| u32::from_ne_bytes(word))
        .collect())
}

fn read_selector_f32(
    bytes: &[u8],
    offset: u64,
    count: usize,
    what: &str,
) -> Result<Vec<f32>, ModelError> {
    let chunks = selector_host_slice(bytes, offset, count, what)?;
    Ok(chunks
        .iter()
        .map(|&word| f32::from_ne_bytes(word))
        .collect())
}
