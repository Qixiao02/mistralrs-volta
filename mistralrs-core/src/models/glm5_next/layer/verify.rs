//! Verify rounds of a decoder layer: several consecutive tokens of one sequence in one pass.

use candle_core::{DType, Result, Tensor};

use crate::v100::glm5_kda_verify::KdaVerifyMode;

use super::{
    Glm5NextAttnBlock, Glm5NextBoundaryTarget, Glm5NextDecoderLayer, Glm5NextLayerCache,
    Glm5NextLayerEntry,
};

impl Glm5NextLayerCache {
    /// Keeps the first `accepted_rows` rows of the last verify pass.
    pub fn commit_verified(&mut self, accepted_rows: usize) -> Result<()> {
        match self {
            Self::Kda(c) => c.commit_verified(accepted_rows),
            Self::Mla(c) => c.commit_verified(accepted_rows),
        }
    }

    /// How a KDA layer keeps its verify states; MLA layers have one way only.
    pub fn set_kda_verify_mode(&mut self, mode: KdaVerifyMode) {
        if let Self::Kda(c) = self {
            c.set_verify_mode(mode);
        }
    }

    pub(crate) fn snapshot_kda_verify(
        &self,
    ) -> Option<crate::v100::glm5_kda_verify::KdaVerifyBuffers> {
        match self {
            Self::Kda(c) => c.snapshot_verify_buffers(),
            Self::Mla(_) => None,
        }
    }

    pub(crate) fn restore_replayed_verify(
        &mut self,
        rows: usize,
        saved: Option<&crate::v100::glm5_kda_verify::KdaVerifyBuffers>,
    ) {
        match self {
            Self::Kda(c) => c.restore_replayed_verify(saved),
            Self::Mla(c) => c.set_replayed_verify_rows(rows),
        }
    }
}

impl Glm5NextAttnBlock {
    #[cfg(feature = "v100")]
    pub(super) fn forward_verify_partial(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextLayerCache,
    ) -> Result<Tensor> {
        match (self, cache) {
            (Self::Kda(kda), Glm5NextLayerCache::Kda(c)) => kda.forward_verify_partial(x, c),
            (Self::Mla(mla), Glm5NextLayerCache::Mla(c)) => mla.forward_verify_partial(x, c),
            _ => candle_core::bail!("mismatched GLM5-Next attention block and layer cache variant"),
        }
    }

    /// `x [1, rows, hidden]`: consecutive tokens of one sequence after the cache's committed state.
    pub fn forward_verify(&self, x: &Tensor, cache: &mut Glm5NextLayerCache) -> Result<Tensor> {
        match (self, cache) {
            (Self::Kda(kda), Glm5NextLayerCache::Kda(c)) => kda.forward_verify(x, c),
            (Self::Mla(mla), Glm5NextLayerCache::Mla(c)) => mla.forward_verify(x, c),
            _ => candle_core::bail!("mismatched GLM5-Next attention block and layer cache variant"),
        }
    }
}

impl Glm5NextDecoderLayer {
    /// [`Self::forward_entered`] with the verify attention; every other block sees the rows as a decode batch.
    pub fn forward_entered_verify(
        &self,
        streams: &Tensor,
        entry: Glm5NextLayerEntry,
        cache: &mut Glm5NextLayerCache,
        act_dtype: DType,
        next: Option<&Self>,
    ) -> Result<(Tensor, Option<Glm5NextLayerEntry>)> {
        #[cfg(feature = "v100")]
        if self.can_fuse_mhc_ar(streams, act_dtype) {
            let attn_partial = self.attn.forward_verify_partial(&entry.x, cache)?;
            return self.finish_after_attn_partial(
                streams,
                &attn_partial,
                &entry.state,
                act_dtype,
                next,
            );
        }
        let attn_out = self.attn.forward_verify(&entry.x, cache)?;
        let (streams_mid, ffn_in, ffn_state) = self.hc_attn.combine_and_pre_collapse(
            streams,
            &attn_out,
            &entry.state,
            Glm5NextBoundaryTarget {
                next_hc: &self.hc_ffn,
                next_norm_weight: &self.post_attention_layernorm,
                out_dtype: act_dtype,
            },
        )?;
        let ffn_out = self.ffn.forward(&ffn_in)?;
        let Some(next) = next else {
            let streams = self.hc_ffn.combine(&streams_mid, &ffn_out, &ffn_state)?;
            return Ok((streams, None));
        };
        let (streams, x, state) = self.hc_ffn.combine_and_pre_collapse(
            &streams_mid,
            &ffn_out,
            &ffn_state,
            Glm5NextBoundaryTarget {
                next_hc: &next.hc_attn,
                next_norm_weight: &next.input_layernorm,
                out_dtype: act_dtype,
            },
        )?;
        Ok((streams, Some(Glm5NextLayerEntry { x, state })))
    }
}
