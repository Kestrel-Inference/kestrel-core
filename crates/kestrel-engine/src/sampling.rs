// SPDX-License-Identifier: Apache-2.0

use std::mem::size_of;

use kestrel_backend::{BackendError, Buffer, Context, HostBuffer, SampleArgs, Stream, TensorView};
use kestrel_backend_abi::KESTREL_DTYPE_UINT32;
use kestrel_weights::dtype_size_bytes;

use crate::batch::ActiveSequence;
use crate::types::{EngineError, SamplingParams};

struct SampleOutput<'a> {
    tokens_buffer: &'a mut Option<Buffer>,
    host_bytes: &'a mut Vec<u8>,
    host_pinned: &'a mut Option<HostBuffer>,
    tokens: &'a mut Vec<u32>,
}

/// A `[rows, vocab]` window into a wider logits buffer.
#[derive(Clone, Copy)]
pub struct LogitWindow<'a> {
    pub logits: &'a Buffer,
    pub dtype: u32,
    pub row_offset: usize,
    pub rows: usize,
    pub vocab: usize,
}

struct RowParameters<'a> {
    temperatures: &'a [f32],
    top_p: &'a [f32],
    top_k: &'a [u32],
    seeds: &'a [u64],
    min_p: &'a [f32],
}

/// Inputs for sampling one token from a single row of logits.
pub struct SingleTokenSampleArgs<'a> {
    pub context: &'a Context,
    pub stream: &'a Stream,
    pub logits: &'a Buffer,
    pub dtype: u32,
    pub vocab: usize,
    pub sampling: &'a SamplingParams,
    pub seed: u64,
}

/// Validates the sampling parameters accepted by the sequential token stream:
/// a finite non-negative temperature and a finite top_p in `(0, 1]`.
pub fn validate_sampling(sampling: &SamplingParams) -> Result<(), EngineError> {
    if !sampling.temperature.is_finite() || sampling.temperature < 0.0 {
        return Err(EngineError::InvalidArgument(format!(
            "temperature {} must be finite and non-negative",
            sampling.temperature
        )));
    }
    if !sampling.top_p.is_finite() || sampling.top_p <= 0.0 || sampling.top_p > 1.0 {
        return Err(EngineError::InvalidArgument(format!(
            "top_p {} must be within (0, 1]",
            sampling.top_p
        )));
    }
    Ok(())
}

const STACK_TOKEN_BYTES: usize = size_of::<[u32; 8]>();

/// Reusable host and device scratch for `sample` calls. The device token
/// buffer is allocated once per engine loop instead of once per token, which
/// matters on backends where buffer allocation and release synchronize.
#[derive(Default)]
pub struct SampleScratch {
    tokens_buffer: Option<Buffer>,
    temperatures: Vec<f32>,
    top_p: Vec<f32>,
    top_k: Vec<u32>,
    seeds: Vec<u64>,
    min_p: Vec<f32>,
    host_bytes: Vec<u8>,
    host_pinned: Option<HostBuffer>,
    tokens: Vec<u32>,
}

impl SampleScratch {
    #[allow(
        clippy::too_many_arguments,
        reason = "Sampling parameters are independent row slices matching the device logits"
    )]
    pub fn sample_rows(
        &mut self,
        context: &Context,
        stream: &Stream,
        logits: &Buffer,
        dtype: u32,
        rows: usize,
        vocab: usize,
        temperatures: &[f32],
        top_p: &[f32],
        top_k: &[u32],
        seeds: &[u64],
        min_p: &[f32],
    ) -> Result<&[u32], EngineError> {
        let Self {
            tokens_buffer,
            host_bytes,
            host_pinned,
            tokens,
            ..
        } = self;
        sample_rows_inner(
            SampleOutput {
                tokens_buffer,
                host_bytes,
                host_pinned,
                tokens,
            },
            context,
            stream,
            LogitWindow {
                logits,
                dtype,
                row_offset: 0,
                rows,
                vocab,
            },
            RowParameters {
                temperatures,
                top_p,
                top_k,
                seeds,
                min_p,
            },
        )?;
        Ok(tokens.as_slice())
    }

    pub fn sample_active(
        &mut self,
        context: &Context,
        stream: &Stream,
        compute_dtype: u32,
        logits: &Buffer,
        active: &[ActiveSequence],
        vocab: usize,
    ) -> Result<&[u32], EngineError> {
        let rows = active.len();
        self.temperatures.clear();
        self.top_p.clear();
        self.top_k.clear();
        self.seeds.clear();
        self.min_p.clear();
        for seq in active {
            self.temperatures.push(seq.sampling.temperature);
            self.top_p.push(seq.sampling.top_p);
            self.top_k.push(seq.sampling.top_k);
            self.seeds
                .push(seq.sampling.seed.wrapping_add(seq.output.len() as u64));
            self.min_p.push(seq.sampling.min_p);
        }
        let Self {
            tokens_buffer,
            host_bytes,
            host_pinned,
            tokens,
            temperatures,
            top_p,
            top_k,
            seeds,
            min_p,
        } = self;
        sample_rows_inner(
            SampleOutput {
                tokens_buffer,
                host_bytes,
                host_pinned,
                tokens,
            },
            context,
            stream,
            LogitWindow {
                logits,
                dtype: compute_dtype,
                row_offset: 0,
                rows,
                vocab,
            },
            RowParameters {
                temperatures: temperatures.as_slice(),
                top_p: top_p.as_slice(),
                top_k: top_k.as_slice(),
                seeds: seeds.as_slice(),
                min_p: min_p.as_slice(),
            },
        )?;
        Ok(tokens.as_slice())
    }

    /// Samples `rows` rows that share temperature/top-p/top-k with seeds
    /// `seed + row`; used by speculative verify where every row is the same
    /// sequence.
    #[allow(
        clippy::too_many_arguments,
        reason = "Repeated rows share thresholds while random draws depend on seed and row"
    )]
    pub fn sample_repeated(
        &mut self,
        context: &Context,
        stream: &Stream,
        logits: &Buffer,
        dtype: u32,
        rows: usize,
        vocab: usize,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        min_p: f32,
        seed: u64,
    ) -> Result<&[u32], EngineError> {
        self.temperatures.clear();
        self.temperatures.resize(rows, temperature);
        self.top_p.clear();
        self.top_p.resize(rows, top_p);
        self.top_k.clear();
        self.top_k.resize(rows, top_k);
        self.seeds.clear();
        self.seeds
            .extend((0..rows).map(|row| seed.wrapping_add(row as u64)));
        self.min_p.clear();
        self.min_p.resize(rows, min_p);
        let Self {
            tokens_buffer,
            host_bytes,
            host_pinned,
            tokens,
            temperatures,
            top_p,
            top_k,
            seeds,
            min_p,
        } = self;
        sample_rows_inner(
            SampleOutput {
                tokens_buffer,
                host_bytes,
                host_pinned,
                tokens,
            },
            context,
            stream,
            LogitWindow {
                logits,
                dtype,
                row_offset: 0,
                rows,
                vocab,
            },
            RowParameters {
                temperatures: temperatures.as_slice(),
                top_p: top_p.as_slice(),
                top_k: top_k.as_slice(),
                seeds: seeds.as_slice(),
                min_p: min_p.as_slice(),
            },
        )?;
        Ok(tokens.as_slice())
    }

    /// Like [`Self::sample_repeated`], reading rows from a logits window
    /// (batch speculative verification).
    pub fn sample_repeated_at(
        &mut self,
        context: &Context,
        stream: &Stream,
        window: LogitWindow<'_>,
        sampling: &SamplingParams,
    ) -> Result<&[u32], EngineError> {
        let rows = window.rows;
        self.temperatures.clear();
        self.temperatures.resize(rows, sampling.temperature);
        self.top_p.clear();
        self.top_p.resize(rows, sampling.top_p);
        self.top_k.clear();
        self.top_k.resize(rows, sampling.top_k);
        self.seeds.clear();
        self.seeds
            .extend((0..rows).map(|row| sampling.seed.wrapping_add(row as u64)));
        self.min_p.clear();
        self.min_p.resize(rows, sampling.min_p);
        let Self {
            tokens_buffer,
            host_bytes,
            host_pinned,
            tokens,
            temperatures,
            top_p,
            top_k,
            seeds,
            min_p,
        } = self;
        sample_rows_inner(
            SampleOutput {
                tokens_buffer,
                host_bytes,
                host_pinned,
                tokens,
            },
            context,
            stream,
            window,
            RowParameters {
                temperatures: temperatures.as_slice(),
                top_p: top_p.as_slice(),
                top_k: top_k.as_slice(),
                seeds: seeds.as_slice(),
                min_p: min_p.as_slice(),
            },
        )?;
        Ok(tokens.as_slice())
    }
}

/// Samples a single token from one logits row using reusable scratch.
pub fn sample_single_token(
    scratch: &mut SampleScratch,
    args: SingleTokenSampleArgs<'_>,
) -> Result<u32, EngineError> {
    let SingleTokenSampleArgs {
        context,
        stream,
        logits,
        dtype,
        vocab,
        sampling,
        seed,
    } = args;
    let temperatures = [sampling.temperature];
    let top_p = [sampling.top_p];
    let top_k = [sampling.top_k];
    let tokens = scratch.sample_rows(
        context,
        stream,
        logits,
        dtype,
        1,
        vocab,
        &temperatures,
        &top_p,
        &top_k,
        &[seed],
        &[sampling.min_p],
    )?;
    first_sampled_token(tokens)
}

fn first_sampled_token(tokens: &[u32]) -> Result<u32, EngineError> {
    tokens
        .first()
        .copied()
        .ok_or_else(|| EngineError::Backend("sample returned no token".to_string()))
}

fn sample_rows_inner(
    output: SampleOutput<'_>,
    context: &Context,
    stream: &Stream,
    input: LogitWindow<'_>,
    params: RowParameters<'_>,
) -> Result<(), EngineError> {
    let SampleOutput {
        tokens_buffer,
        host_bytes,
        host_pinned,
        tokens,
    } = output;
    let LogitWindow {
        logits,
        dtype,
        row_offset,
        rows,
        vocab,
    } = input;
    let RowParameters {
        temperatures,
        top_p,
        top_k,
        seeds,
        min_p,
    } = params;

    tokens.clear();
    if rows == 0 {
        return Ok(());
    }
    let token_bytes = rows.checked_mul(size_of::<u32>()).ok_or_else(|| {
        EngineError::InvalidArgument("sampled token byte size overflows".to_string())
    })?;
    let token_bytes_u64 = u64::try_from(token_bytes).map_err(|_| {
        EngineError::InvalidArgument("sampled token byte size exceeds u64".to_string())
    })?;
    let realloc = tokens_buffer
        .as_ref()
        .is_none_or(|buffer| buffer.len() < token_bytes_u64);
    if realloc {
        let buffer = context
            .alloc_buffer(token_bytes_u64)
            .map_err(backend_error)?;
        *tokens_buffer = Some(buffer);
    }
    let tokens_buffer = tokens_buffer
        .as_ref()
        .ok_or_else(|| EngineError::Backend("sample token buffer is missing".to_string()))?;
    let logits_view = if row_offset == 0 {
        TensorView::dense(logits, dtype, &[rows as u64, vocab as u64]).map_err(backend_error)?
    } else {
        let elem_size = dtype_size_bytes(dtype).ok_or_else(|| {
            EngineError::InvalidArgument(format!("unsupported logits dtype {dtype}"))
        })?;
        let row_bytes = vocab.checked_mul(elem_size).ok_or_else(|| {
            EngineError::InvalidArgument("logits row byte size overflows usize".to_string())
        })?;
        let offset_bytes = row_offset.checked_mul(row_bytes).ok_or_else(|| {
            EngineError::InvalidArgument("logits row offset overflows usize".to_string())
        })?;
        let offset = u64::try_from(offset_bytes).map_err(|_| {
            EngineError::InvalidArgument("logits row offset exceeds u64".to_string())
        })?;
        TensorView::dense_at(logits, dtype, &[rows as u64, vocab as u64], offset)
            .map_err(backend_error)?
    };
    let out_tokens = TensorView::dense(tokens_buffer, KESTREL_DTYPE_UINT32, &[rows as u64])
        .map_err(backend_error)?;
    let args = SampleArgs {
        logits: logits_view,
        out_tokens,
        temperatures,
        top_p,
        top_k,
        seeds,
        min_p,
    };
    context.sample(stream, &args).map_err(backend_error)?;
    // Plugin `copy_d2h` is stream-ordered after the sample kernel and
    // synchronizes before returning, so no extra `stream.sync()` is needed.
    let needs_alloc = host_pinned
        .as_ref()
        .is_none_or(|buffer| buffer.len() < token_bytes_u64);
    if needs_alloc && let Ok(buffer) = context.alloc_pinned_host(token_bytes_u64) {
        *host_pinned = Some(buffer);
    }
    let mut stack = [0u8; STACK_TOKEN_BYTES];
    let bytes: &mut [u8] = if let Some(buffer) = host_pinned.as_mut() {
        &mut buffer.as_mut_slice()[..token_bytes]
    } else if token_bytes <= stack.len() {
        &mut stack[..token_bytes]
    } else {
        host_bytes.clear();
        host_bytes.resize(token_bytes, 0);
        host_bytes.as_mut_slice()
    };
    context
        .copy_d2h(stream, tokens_buffer, 0, bytes)
        .map_err(backend_error)?;
    let (chunks, _remainder) = bytes.as_chunks::<{ size_of::<u32>() }>();
    tokens.extend(chunks.iter().map(|chunk| u32::from_ne_bytes(*chunk)));
    Ok(())
}

fn backend_error(error: BackendError) -> EngineError {
    EngineError::Backend(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::{first_sampled_token, validate_sampling};
    use crate::types::{EngineError, SamplingParams};

    fn params(temperature: f32, top_p: f32) -> SamplingParams {
        SamplingParams {
            temperature,
            top_p,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
        }
    }

    #[test]
    fn first_sampled_token_returns_first_entry() {
        assert_eq!(first_sampled_token(&[42]).expect("single token"), 42);
        assert_eq!(first_sampled_token(&[7, 9]).expect("first token"), 7);
    }

    #[test]
    fn empty_sampled_tokens_report_backend_error() {
        let error = first_sampled_token(&[]).expect_err("empty token slice must fail");
        assert!(matches!(
            error,
            EngineError::Backend(message) if message == "sample returned no token"
        ));
    }

    #[test]
    fn validate_sampling_accepts_valid_parameters() {
        assert!(validate_sampling(&params(0.0, 1.0)).is_ok());
        assert!(validate_sampling(&params(0.7, 0.9)).is_ok());
    }

    #[test]
    fn validate_sampling_rejects_invalid_parameters() {
        for invalid in [
            params(f32::NAN, 1.0),
            params(f32::INFINITY, 1.0),
            params(-0.1, 1.0),
            params(0.7, 0.0),
            params(0.7, 1.1),
            params(0.7, f32::NAN),
        ] {
            let error = validate_sampling(&invalid).expect_err("invalid sampling must fail");
            assert!(matches!(error, EngineError::InvalidArgument(_)));
        }
    }
}
