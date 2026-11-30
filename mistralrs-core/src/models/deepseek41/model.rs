//! DeepSeek-V4.1 organized in layer segments: a segment owns a contiguous range of layers, optionally
//! the embedding in front and the output head behind, and exchanges the residual streams with its
//! neighbours.

use std::{ops::Range, sync::Arc};

use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::{distributed::AllGather, QuantMethod};

use super::{
    config::{Deepseek41Config, LayerPlan, SegmentSpec, TpPlan},
    engram::{EngramAssets, DEAD_TOKEN},
    hc::{hc_pre, identity_pre_mix},
    layer::{Block, EngramInput, Reducer, Stream},
    model_fast::ModelFast,
    ops::{quant_forward, rms_norm},
    state::{Frame, SeqState},
};

pub struct Embed {
    pub table: Arc<dyn QuantMethod>,
    pub rows: Range<usize>,
    pub reduce: Arc<Reducer>,
}

impl Embed {
    /// `[n, hidden]` f32: this rank's rows for the ids it owns, the other ranks' summed in.
    pub fn forward(&self, ids: &[u32], device: &Device) -> Result<Tensor> {
        Ok(self.reduce.sum_island(&self.partial(ids, device)?)?)
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_rows(
        &self,
        ids: &[u32],
        device: &Device,
        plan: &super::sequence_parallel::RowPlan,
    ) -> Result<Tensor> {
        Ok(self
            .reduce
            .scatter_rows(&self.partial(ids, device)?, plan)?)
    }

    fn partial(&self, ids: &[u32], device: &Device) -> Result<Tensor> {
        let local: Vec<u32> = ids
            .iter()
            .map(|&id| {
                let id = id as usize;
                if self.rows.contains(&id) {
                    (id - self.rows.start) as u32
                } else {
                    0
                }
            })
            .collect();
        let owned: Vec<f32> = ids
            .iter()
            .map(|&id| f32::from(u8::from(self.rows.contains(&(id as usize)))))
            .collect();
        let n = ids.len();
        let rows = self
            .table
            .embedding_forward(&Tensor::from_vec(local, n, device)?, DType::F32)?
            .broadcast_mul(&Tensor::from_vec(owned, (n, 1), device)?)?;
        Ok(rows)
    }
}

pub struct Head {
    pub norm: Tensor,
    pub proj: Arc<dyn QuantMethod>,
    pub gather: Option<AllGather>,
    pub eps: f64,
}

impl Head {
    /// Logits `[n, vocab]` f32 of collapsed hidden rows `[n, hidden]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let local = quant_forward(&self.proj, &rms_norm(x, &self.norm, self.eps)?)?;
        Ok(match &self.gather {
            Some(gather) => gather.all_gather(&local.contiguous()?)?,
            None => local,
        })
    }
}

pub struct Deepseek41Model {
    pub config: Deepseek41Config,
    pub plans: Vec<LayerPlan>,
    pub spec: SegmentSpec,
    pub tp: TpPlan,
    pub embed: Option<Embed>,
    pub blocks: Vec<Block>,
    pub head: Option<Head>,
    pub engram: Option<EngramAssets>,
    /// Attention norm of the first layer after the segment, so the segment can hand over its input.
    pub next_attn_norm: Option<Tensor>,
    pub device: Device,
    pub reduce: Arc<Reducer>,
    /// Set by `with_ffn_backend`: `forward_probed` then runs the fused chain.
    pub fast: Option<ModelFast>,
}

pub struct SegmentInput<'a> {
    pub start: usize,
    /// Token ids of the chunk: required to embed and to hash Engram n-grams.
    pub tokens: Option<&'a [u32]>,
    /// Streams from the previous segment: required unless the segment embeds.
    pub stream: Option<Stream>,
}

pub(super) struct ForwardInput<'a> {
    pub segment: SegmentInput<'a>,
    pub images: Option<&'a ChunkImages<'a>>,
    pub prefill: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitRows {
    None,
    Last,
    All,
}

#[derive(Clone)]
pub struct SegmentOutput {
    pub stream: Stream,
    /// The next segment's first attention input, `[n, hidden]` f16.
    pub next_input: Option<Tensor>,
    pub logits: Option<Tensor>,
}

/// Image positions of one chunk: their embeddings replace the token embeddings and they stay out of Engram.
pub struct ChunkImages<'a> {
    /// `(offset in the chunk, rows [k, hidden] f32)`.
    pub rows: &'a [(usize, Tensor)],
    /// One flag per chunk position, true inside an image span.
    pub mask: &'a [bool],
}

/// The chunk's compressed ids for the n-gram history, `DEAD_TOKEN` at `dead` positions.
pub(super) fn compress_live(
    assets: &EngramAssets,
    tokens: &[u32],
    dead: Option<&[bool]>,
) -> Result<Vec<u32>> {
    let mut compressed = assets.hasher.compress(tokens)?;
    for (id, &is_dead) in compressed.iter_mut().zip(dead.unwrap_or_default()) {
        if is_dead {
            *id = DEAD_TOKEN;
        }
    }
    Ok(compressed)
}

/// `[n, 1]` f32, 0 at dead positions: the gate's pass-through mask.
pub(super) fn live_mask(dead: &[bool], device: &Device) -> Result<Tensor> {
    let live: Vec<f32> = dead
        .iter()
        .map(|&dead| f32::from(u8::from(!dead)))
        .collect();
    Ok(Tensor::from_vec(live, (dead.len(), 1), device)?)
}

impl Deepseek41Model {
    fn kv_cache_format(&self) -> super::state::KvCacheFormat {
        #[cfg(feature = "v100")]
        if let Some(super::attn::AttnEngine::Fast(attn)) =
            self.blocks.first().map(|block| &block.attn.engine)
        {
            return attn.kv_cache_format();
        }
        super::state::KvCacheFormat::default()
    }

    pub(crate) fn max_positions(&self) -> usize {
        #[cfg(feature = "v100")]
        if let Some(super::attn::AttnEngine::Fast(attn)) =
            self.blocks.first().map(|block| &block.attn.engine)
        {
            return attn.max_positions();
        }
        self.config.max_position_embeddings
    }

    pub fn estimate_state_bytes(&self, capacity_positions: usize) -> usize {
        SeqState::estimate_kv_bytes(
            &self.config,
            &self.plans,
            self.spec.layers(),
            capacity_positions,
            self.kv_cache_format(),
        )
    }

    pub fn new_state(&self, capacity_positions: usize) -> candle_core::Result<SeqState> {
        SeqState::with_kv_format(
            &self.config,
            &self.plans,
            self.spec.layers(),
            capacity_positions,
            &self.device,
            self.kv_cache_format(),
        )
    }

    pub fn grow_state(
        &self,
        state: &mut SeqState,
        new_capacity_positions: usize,
    ) -> candle_core::Result<()> {
        state.clear_decode_graph();
        state.grow_to(
            &self.config,
            &self.plans,
            new_capacity_positions,
            self.kv_cache_format(),
        )
    }

    pub fn block(&self, layer: usize) -> Result<&Block> {
        ensure!(
            self.spec.contains(layer),
            "layer {layer} is not in this segment"
        );
        Ok(&self.blocks[layer - self.spec.layer_start])
    }

    pub(super) fn engram_inputs(
        &self,
        tokens: Option<&[u32]>,
        start: usize,
        state: &mut SeqState,
        dead: Option<&[bool]>,
    ) -> Result<Vec<Option<EngramInput>>> {
        let has_engram = self.blocks.iter().any(|block| block.engram.is_some());
        if !has_engram {
            return Ok(self.blocks.iter().map(|_| None).collect());
        }
        let assets = self
            .engram
            .as_ref()
            .context("this segment has Engram layers but no Engram tables")?;
        let tokens = tokens.context("a segment with Engram layers needs the token ids")?;
        ensure!(
            state.ngram_history.len() == start,
            "Engram history covers {} positions, the chunk starts at {start}",
            state.ngram_history.len()
        );
        state
            .ngram_history
            .extend(compress_live(assets, tokens, dead)?);
        let n = tokens.len();
        let live = dead.map(|dead| live_mask(dead, &self.device)).transpose()?;
        self.blocks
            .iter()
            .map(|block| {
                let Some(slot) = block.plan.engram_slot else {
                    return Ok(None);
                };
                let rows = assets.hasher.rows(slot, &state.ngram_history, start, n);
                let values = assets.rows.read(slot, &rows)?;
                let width = assets.hasher.cols() * assets.rows.row_values();
                Ok(Some(EngramInput {
                    rows: Tensor::from_vec(values, (n, width), &self.device)?,
                    live: live.clone(),
                }))
            })
            .collect()
    }

    pub fn forward(
        &self,
        input: SegmentInput,
        rows: LogitRows,
        state: &mut SeqState,
    ) -> Result<SegmentOutput> {
        #[cfg(feature = "v100")]
        if self
            .fast
            .as_ref()
            .is_some_and(|fast| fast.decode == super::fast::DecodeMode::Graph)
        {
            return self.forward_graph(input, rows, state);
        }
        self.forward_observed(input, rows, state, &mut |_, _| Ok(()))
    }

    pub fn forward_prefill(
        &self,
        input: SegmentInput,
        images: Option<&ChunkImages>,
        rows: LogitRows,
        state: &mut SeqState,
    ) -> Result<SegmentOutput> {
        #[cfg(feature = "v100")]
        if self
            .fast
            .as_ref()
            .is_some_and(|fast| fast.cold_ring_depth > 0 || fast.sequence_parallel)
            && input.tokens.map_or_else(
                || input.stream.as_ref().map_or(0, |s| s.h.dims()[0]),
                <[u32]>::len,
            ) > super::attn_fast::DECODE_ROWS
        {
            return self.forward_inner(
                ForwardInput {
                    segment: input,
                    images,
                    prefill: true,
                },
                rows,
                state,
                &mut |_, _| Ok(()),
                &mut |_, _, _| Ok(()),
            );
        }
        match images {
            Some(images) => self.forward_images(input, images, rows, state),
            None => self.forward(input, rows, state),
        }
    }

    /// Like [`Self::forward`], calling `observe(layer, stream)` after every block.
    pub fn forward_observed(
        &self,
        input: SegmentInput,
        rows: LogitRows,
        state: &mut SeqState,
        observe: &mut dyn FnMut(usize, &Stream) -> Result<()>,
    ) -> Result<SegmentOutput> {
        self.forward_probed(input, rows, state, observe, &mut |_, _, _| Ok(()))
    }

    /// Like [`Self::forward`] for a chunk that holds image spans.
    pub fn forward_images(
        &self,
        input: SegmentInput,
        images: &ChunkImages,
        rows: LogitRows,
        state: &mut SeqState,
    ) -> Result<SegmentOutput> {
        self.forward_inner(
            ForwardInput {
                segment: input,
                images: Some(images),
                prefill: false,
            },
            rows,
            state,
            &mut |_, _| Ok(()),
            &mut |_, _, _| Ok(()),
        )
    }

    /// Like [`Self::forward_observed`], also handing every named intermediate of every block to `probe`.
    pub fn forward_probed(
        &self,
        input: SegmentInput,
        rows: LogitRows,
        state: &mut SeqState,
        observe: &mut dyn FnMut(usize, &Stream) -> Result<()>,
        probe: &mut dyn FnMut(usize, &str, &Tensor) -> candle_core::Result<()>,
    ) -> Result<SegmentOutput> {
        self.forward_inner(
            ForwardInput {
                segment: input,
                images: None,
                prefill: false,
            },
            rows,
            state,
            observe,
            probe,
        )
    }

    pub fn forward_prefill_probed(
        &self,
        input: SegmentInput,
        rows: LogitRows,
        state: &mut SeqState,
        observe: &mut dyn FnMut(usize, &Stream) -> Result<()>,
        probe: &mut dyn FnMut(usize, &str, &Tensor) -> candle_core::Result<()>,
    ) -> Result<SegmentOutput> {
        self.forward_inner(
            ForwardInput {
                segment: input,
                images: None,
                prefill: true,
            },
            rows,
            state,
            observe,
            probe,
        )
    }

    fn forward_inner(
        &self,
        input: ForwardInput<'_>,
        rows: LogitRows,
        state: &mut SeqState,
        observe: &mut dyn FnMut(usize, &Stream) -> Result<()>,
        probe: &mut dyn FnMut(usize, &str, &Tensor) -> candle_core::Result<()>,
    ) -> Result<SegmentOutput> {
        #[cfg(feature = "v100")]
        if self.fast.is_some() {
            return self.forward_fast(input, rows, state, observe, probe);
        }
        let ForwardInput {
            segment: input,
            images,
            prefill: _prefill,
        } = input;
        ensure!(
            input.start == state.position,
            "chunk starts at {} but the sequence is at {}",
            input.start,
            state.position
        );
        let streams = self.config.hc_mult;
        let mut stream = match (&self.embed, input.stream) {
            (Some(embed), None) => {
                let ids = input.tokens.context("the embedding needs token ids")?;
                let mut x = embed.forward(ids, &self.device)?;
                for (offset, rows) in images.map_or(&[][..], |images| images.rows) {
                    x = x.slice_scatter0(rows, *offset)?;
                }
                let h = x
                    .unsqueeze(1)?
                    .broadcast_as((x.dim(0)?, streams, x.dim(1)?))?
                    .contiguous()?;
                Stream {
                    pre_mix: identity_pre_mix(x.dim(0)?, streams, &self.device)?,
                    h,
                }
            }
            (None, Some(stream)) => stream,
            (Some(_), Some(_)) => bail!("a segment that embeds takes no incoming streams"),
            (None, None) => bail!("this segment needs the previous segment's streams"),
        };
        let n = stream.h.dim(0)?;
        if let Some(tokens) = input.tokens {
            ensure!(tokens.len() == n, "{} token ids for {n} rows", tokens.len());
        }
        if let Some(images) = images {
            ensure!(
                images.mask.len() == n,
                "{} image flags for {n} rows",
                images.mask.len()
            );
        }
        let engram = self.engram_inputs(
            input.tokens,
            input.start,
            state,
            images.map(|images| images.mask),
        )?;
        let mut frame = Frame::default();
        for (block, engram) in self.blocks.iter().zip(&engram) {
            let layer = block.plan.index;
            stream = block.forward_probed(
                stream,
                input.start,
                engram.as_ref(),
                &mut frame,
                state,
                &mut |name, tensor| probe(layer, name, tensor),
            )?;
            observe(layer, &stream)?;
        }
        state.position += n;
        let collapsed = hc_pre(&stream.h, &stream.pre_mix)?;
        let next_input = self
            .next_attn_norm
            .as_ref()
            .map(|norm| rms_norm(&collapsed, norm, self.config.rms_norm_eps)?.to_dtype(DType::F16))
            .transpose()?;
        let logits = match (&self.head, rows) {
            (Some(head), LogitRows::Last) => {
                Some(head.forward(&collapsed.narrow(0, n - 1, 1)?)?)
            }
            (Some(head), LogitRows::All) => Some(head.forward(&collapsed)?),
            _ => None,
        };
        Ok(SegmentOutput {
            stream,
            next_input,
            logits,
        })
    }

    /// Feeds `x` (`[n, hidden]`, the input of `layer`'s attention) to the compressor and indexer keys of the
    /// KV source `layer` only, for positions that skip the layers in between.
    pub fn absorb(
        &self,
        layer: usize,
        x: &Tensor,
        start: usize,
        state: &mut SeqState,
    ) -> Result<()> {
        ensure!(
            start == state.position,
            "chunk starts at {start} but the sequence is at {}",
            state.position
        );
        self.block(layer)?
            .attn
            .absorb(&x.to_dtype(DType::F32)?, state)?;
        state.position += x.dim(0)?;
        Ok(())
    }
}
