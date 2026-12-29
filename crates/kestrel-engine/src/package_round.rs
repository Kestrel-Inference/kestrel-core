// SPDX-License-Identifier: Apache-2.0

//! Round-admission batch support for model packages (ABI minor 1).
//!
//! A round batch takes a fixed `capacity` of entry slots. Initial requests
//! occupy entries `0..requests.len()`; at each round boundary the engine calls
//! `admit` with a window of free entries that a package has made available,
//! and the caller fills it from its pending queue. Every entry streams tokens
//! through `on_token` and reports its final output through `on_finish`.

use kestrel_backend::{ModelRoundWindow, RoundHandlers};

use crate::package::PackageEngine;
use crate::types::{EngineError, GenerateOutput, GenerateRequest};

/// A contiguous run of free batch entries offered by the package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundAdmitWindow {
    pub index: usize,
    pub max_count: usize,
}

/// Host callback that fills an admission window; see
/// [`PackageEngine::generate_batch_round`].
pub type RoundAdmitFn<'a> =
    &'a mut dyn FnMut(RoundAdmitWindow, &mut Vec<GenerateRequest>) -> Result<(), EngineError>;
/// Host callback that receives streamed tokens.
pub type RoundTokenFn<'a> = &'a mut dyn FnMut(usize, u32);
/// Host callback that receives each entry's final output once.
pub type RoundFinishFn<'a> = &'a mut dyn FnMut(usize, GenerateOutput);

impl From<ModelRoundWindow> for RoundAdmitWindow {
    fn from(window: ModelRoundWindow) -> Self {
        Self {
            index: window.index,
            max_count: window.max_count,
        }
    }
}

impl PackageEngine {
    /// Whether the loaded package implements the round-admission entry.
    pub fn supports_round_admission(&self) -> bool {
        self.engine.round_capable()
    }

    /// Runs a round-admission batch over `capacity` entry slots.
    ///
    /// `requests` start the batch in entries `0..requests.len()`; `admit`
    /// receives each window of free entries the package opens at round
    /// boundaries and appends the requests that should fill it (at most
    /// `window.max_count`); `on_token` streams tokens per entry and `on_finish`
    /// receives each entry's final output exactly once. Packages without the
    /// round entry fall back to one streaming batch (no admission after start).
    pub fn generate_batch_round(
        &mut self,
        capacity: usize,
        requests: &[GenerateRequest],
        admit: RoundAdmitFn<'_>,
        on_token: RoundTokenFn<'_>,
        on_finish: RoundFinishFn<'_>,
    ) -> Result<(), EngineError> {
        let converted = super::package::convert_requests(requests)?;
        let mut converted_admit = |window: ModelRoundWindow,
                                   out: &mut Vec<kestrel_backend::ModelGenerateRequest>|
         -> Result<(), kestrel_backend::BackendError> {
            let mut pending = Vec::new();
            admit(RoundAdmitWindow::from(window), &mut pending).map_err(|error| {
                kestrel_backend::BackendError::invalid_argument(error.to_string())
            })?;
            let admitted = super::package::convert_requests(&pending).map_err(|error| {
                kestrel_backend::BackendError::invalid_argument(error.to_string())
            })?;
            out.extend(admitted);
            Ok(())
        };
        let mut converted_on_token = |entry: usize, token: u32| on_token(entry, token);
        let mut converted_on_finish =
            |entry: usize, output: kestrel_backend::ModelGenerateOutput| {
                on_finish(entry, convert_round_output(output));
            };
        self.engine
            .generate_round(
                capacity,
                &converted,
                RoundHandlers {
                    admit: &mut converted_admit,
                    on_token: &mut converted_on_token,
                    on_finish: &mut converted_on_finish,
                },
            )
            .map_err(|error| EngineError::Backend(error.to_string()))
    }
}

fn convert_round_output(output: kestrel_backend::ModelGenerateOutput) -> GenerateOutput {
    GenerateOutput {
        tokens: output.tokens,
        finish_reason: match output.finish_reason {
            kestrel_backend::ModelFinishReason::Length => crate::types::FinishReason::Length,
            kestrel_backend::ModelFinishReason::StopToken => crate::types::FinishReason::StopToken,
        },
        cached_prompt_tokens: output.cached_prompt_tokens,
    }
}
