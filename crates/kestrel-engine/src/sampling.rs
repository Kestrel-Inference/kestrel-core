// SPDX-License-Identifier: Apache-2.0

use std::mem::size_of;

use kestrel_backend::{BackendError, Buffer, Context, SampleArgs, Stream, TensorView};
use kestrel_backend_abi::KESTREL_DTYPE_UINT32;

use crate::batch::ActiveSequence;
use crate::types::{EngineError, SamplingParams};

struct SampleOutput<'a> {
    tokens_buffer: &'a mut Option<Buffer>,
    host_bytes: &'a mut Vec<u8>,
    tokens: &'a mut Vec<u32>,
}

struct LogitRows<'a> {
    logits: &'a Buffer,
    dtype: u32,
    rows: usize,
    vocab: usize,
}

struct RowParameters<'a> {
    temperatures: &'a [f32],
    top_p: &'a [f32],
    top_k: &'a [u32],
    seeds: &'a [u64],
    min_p: &'a [f32],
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
            tokens,
            ..
        } = self;
        sample_rows_inner(
            SampleOutput {
                tokens_buffer,
                host_bytes,
                tokens,
            },
            context,
            stream,
            LogitRows {
                logits,
                dtype,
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
                tokens,
            },
            context,
            stream,
            LogitRows {
                logits,
                dtype: compute_dtype,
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
                tokens,
            },
            context,
            stream,
            LogitRows {
                logits,
                dtype,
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
}

fn sample_rows_inner(
    output: SampleOutput<'_>,
    context: &Context,
    stream: &Stream,
    input: LogitRows<'_>,
    params: RowParameters<'_>,
) -> Result<(), EngineError> {
    let SampleOutput {
        tokens_buffer,
        host_bytes,
        tokens,
    } = output;
    let LogitRows {
        logits,
        dtype,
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
    let logits_view =
        TensorView::dense(logits, dtype, &[rows as u64, vocab as u64]).map_err(backend_error)?;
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
    let mut stack = [0u8; STACK_TOKEN_BYTES];
    let bytes: &mut [u8] = if token_bytes <= stack.len() {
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
