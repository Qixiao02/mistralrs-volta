//! Pipeline stages of the GLM-5.3 text model: a layer range per stage, loaded and run on its own tensor-parallel group.

use std::{ops::Range, str::FromStr};

use candle_core::{DType, Tensor};

// Layers below this index are dense MLPs, which weigh next to nothing against a routed-expert layer.
const DENSE_LAYERS: usize = 3;

/// Dtype of the mHC residual streams between layers, and so between stages.
pub const STREAM_DTYPE: DType = DType::F32;

/// The layers a model instance owns, and whether it also owns the embedding table and the final norm + lm_head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm5NextStageSpec {
    pub layers: Range<usize>,
    pub embed: bool,
    pub head: bool,
}

impl Glm5NextStageSpec {
    /// The whole model: every layer, the embedding and the head.
    pub fn whole(num_layers: usize) -> Self {
        Self {
            layers: 0..num_layers,
            embed: true,
            head: true,
        }
    }
}

/// What a stage pass starts from: token ids for the stage that owns the embedding, the previous stage's streams for the
/// others. Streams of another float dtype than [`STREAM_DTYPE`] are converted.
#[derive(Clone, Copy, Debug)]
pub enum Glm5NextStageIn<'a> {
    /// u32 `[b, s]`
    Ids(&'a Tensor),
    /// `[b, s, hidden]` with multimodal spans already scattered in
    Embeds(&'a Tensor),
    /// `[b, s, 4, hidden]`
    Streams(&'a Tensor),
}

/// What the stage that owns the head produces from the last token's streams.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Glm5NextHeadMode {
    /// The full logits, for sampling and for inspecting them.
    #[default]
    Logits,
    /// The greedy token ids, picked on the device from per-rank argmaxes; ties go to the lowest vocabulary index.
    Greedy,
    /// As [`Self::Greedy`], with the ids also stored to pinned host memory that [`Glm5NextTokens::read`] polls.
    GreedyHost,
}

impl FromStr for Glm5NextHeadMode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "logits" => Ok(Self::Logits),
            "greedy" => Ok(Self::Greedy),
            "greedy-host" => Ok(Self::GreedyHost),
            other => Err(format!(
                "head mode {other:?} must be logits, greedy or greedy-host"
            )),
        }
    }
}

/// The greedy token ids of one pass, one per row (`b * s`, row-major `[b, s]`) as u32 `[rows]` on the device. A graph
/// replay's ids are overwritten by the next step of its cache.
#[derive(Clone, Debug)]
pub struct Glm5NextTokens {
    ids: Tensor,
    #[cfg(feature = "v100")]
    cell: Option<std::sync::Arc<crate::v100::glm5_embed::HostTokenCell>>,
}

impl Glm5NextTokens {
    #[cfg(feature = "v100")]
    pub(super) fn new(
        ids: Tensor,
        cell: Option<std::sync::Arc<crate::v100::glm5_embed::HostTokenCell>>,
    ) -> Self {
        Self { ids, cell }
    }

    #[cfg(not(feature = "v100"))]
    pub(super) fn from_ids(ids: Tensor) -> Self {
        Self { ids }
    }

    pub fn tensor(&self) -> &Tensor {
        &self.ids
    }

    /// Blocks until the step has produced its ids and returns them.
    pub fn read(&self) -> candle_core::Result<Vec<u32>> {
        #[cfg(feature = "v100")]
        if let Some(cell) = &self.cell {
            return cell.wait(self.ids.dim(0)?, self.ids.device());
        }
        self.ids.to_vec1::<u32>()
    }
}

/// What a stage pass ends with: the combined streams, or the head's output when the stage owns the head.
#[derive(Clone, Debug)]
pub enum Glm5NextStageOut {
    /// [`STREAM_DTYPE`] `[b, s, 4, hidden]`
    Streams(Tensor),
    /// `[b, 1, vocab]`
    Logits(Tensor),
    Tokens(Glm5NextTokens),
}

impl Glm5NextStageOut {
    pub fn tensor(&self) -> &Tensor {
        match self {
            Self::Streams(t) | Self::Logits(t) => t,
            Self::Tokens(t) => t.tensor(),
        }
    }
}

/// The layers of stage `stage` of `stages`: internal cuts deduct one routed layer from the first stage to offset its
/// dense prefix (`0..23` and `23..45` for GLM-5.3 across two stages).
pub const fn stage_layers(num_layers: usize, stages: usize, stage: usize) -> Range<usize> {
    assert!(stages > 0 && stage < stages);
    let dense = if num_layers < DENSE_LAYERS {
        num_layers
    } else {
        DENSE_LAYERS
    };
    let moe = num_layers - dense;
    let bias = if dense > 0 && moe >= stages { 1 } else { 0 };
    let start = if stage == 0 {
        0
    } else {
        dense + (moe * stage - bias) / stages
    };
    let end = if stage + 1 == stages {
        num_layers
    } else {
        dense + (moe * (stage + 1) - bias) / stages
    };
    start..end
}

#[cfg(test)]
mod tests {
    use super::*;

    const GLM53_LAYERS: usize = 45;

    #[test]
    fn two_stage_split_offsets_first_stage_dense_prefix() {
        assert_eq!(stage_layers(GLM53_LAYERS, 2, 0), 0..23);
        assert_eq!(stage_layers(GLM53_LAYERS, 2, 1), 23..45);
    }

    #[test]
    fn splits_tile_the_layers_and_balance_the_routed_ones() {
        for stages in 1..=6 {
            let mut next = 0;
            for stage in 0..stages {
                let layers = stage_layers(GLM53_LAYERS, stages, stage);
                assert_eq!(layers.start, next, "{stages} stages, stage {stage}");
                assert!(!layers.is_empty(), "{stages} stages, stage {stage}");
                next = layers.end;
                let routed = layers.end - layers.start.max(DENSE_LAYERS);
                let share = (GLM53_LAYERS - DENSE_LAYERS) / stages;
                assert!(
                    routed.abs_diff(share) <= 1,
                    "{stages} stages, stage {stage}"
                );
            }
            assert_eq!(next, GLM53_LAYERS);
        }
    }

    #[test]
    fn head_modes_parse_and_default_to_logits() {
        assert_eq!(Glm5NextHeadMode::default(), Glm5NextHeadMode::Logits);
        for (raw, mode) in [
            ("logits", Glm5NextHeadMode::Logits),
            ("greedy", Glm5NextHeadMode::Greedy),
            (" greedy-host ", Glm5NextHeadMode::GreedyHost),
        ] {
            assert_eq!(raw.parse::<Glm5NextHeadMode>(), Ok(mode));
        }
        assert!("argmax".parse::<Glm5NextHeadMode>().is_err());
    }

    #[test]
    fn whole_spec_owns_everything() {
        let spec = Glm5NextStageSpec::whole(GLM53_LAYERS);
        assert_eq!(spec.layers, 0..GLM53_LAYERS);
        assert!(spec.embed && spec.head);
    }
}
