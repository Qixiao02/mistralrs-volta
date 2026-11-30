//! The fused-chain forward of a segment, and the switch that turns a loaded segment into it.

use std::sync::Mutex;

use anyhow::{bail, ensure, Result};
use candle_core::Tensor;

#[cfg(feature = "v100")]
use super::{
    attn_fast::DECODE_ROWS,
    config::ExpertTpPolicy,
    engram::RowShard,
    engram_fast::{EngramFeed, EngramFetcher, RowSharing, StagedRows, STAGING_TOKENS},
    hc::hc_pre,
    hc_fast::{ChainCtx, Residual, HC_CHUNK_TOKENS},
    layer::{EngramInput, Stream},
    model::{live_mask, ForwardInput as FastInput, LogitRows, SegmentOutput},
    moe_fast::ROUTE_IDS_PROBE,
    ops::rms_norm,
    sequence_parallel::RowPlan,
    state::{Frame, SeqState},
};
#[cfg(any(feature = "v100", test))]
use super::{engram::EngramAssets, model::compress_live};
use super::{
    fast::{FfnBackend, Observe},
    model::Deepseek41Model,
};
#[cfg(feature = "v100")]
use crate::v100::dsv41_mhc::HcWorkspace;
#[cfg(feature = "v100")]
use anyhow::Context;
#[cfg(feature = "v100")]
use candle_core::DType;
#[cfg(feature = "v100")]
use std::sync::Arc;

/// What a segment on the fused chain was asked to report, and its Engram row fetcher.
pub struct ModelFast {
    pub observe: Observe,
    pub decode: super::fast::DecodeMode,
    #[cfg(feature = "v100")]
    pub fetcher: Option<Arc<EngramFetcher>>,
    #[cfg(feature = "v100")]
    pub(super) cold_ring_depth: usize,
    #[cfg(feature = "v100")]
    pub(super) sequence_parallel: bool,
    #[cfg(feature = "v100")]
    isolate_decode_candidates: bool,
    /// Set only while a route trace runs.
    pub routes: Option<RouteSink>,
}

/// `(layer, ids [T, topk])` the fused chain handed out since the last take, in run order.
#[derive(Default)]
pub struct RouteSink(Mutex<Vec<(usize, Tensor)>>);

impl RouteSink {
    pub(super) fn push(&self, layer: usize, ids: &Tensor) {
        self.0
            .lock()
            .expect("route sink")
            .push((layer, ids.clone()));
    }

    /// Graph replays rewrite the captured ids in place, so the capture's handles stand for every replay.
    pub(super) fn extend(&self, routes: &[(usize, Tensor)]) {
        self.0
            .lock()
            .expect("route sink")
            .extend(routes.iter().cloned());
    }

    pub(super) fn len(&self) -> usize {
        self.0.lock().expect("route sink").len()
    }

    /// Copies of the ids pushed after the first `mark`.
    pub(super) fn since(&self, mark: usize) -> Vec<(usize, Tensor)> {
        self.0.lock().expect("route sink")[mark..].to_vec()
    }

    fn take(&self) -> Vec<(usize, Tensor)> {
        std::mem::take(&mut *self.0.lock().expect("route sink"))
    }
}

#[cfg(feature = "v100")]
pub(super) struct FastStep<'a> {
    pub residual: Residual,
    pub engram: &'a [Option<EngramFeed>],
    pub start: usize,
    pub rows: LogitRows,
    pub state: &'a mut SeqState,
    pub frame: &'a mut Frame,
    pub prefill: bool,
    pub row_plan: Option<RowPlan>,
}

#[cfg(feature = "v100")]
pub(super) struct FastBlockOutput {
    pub residual: Residual,
    pub settled: Option<Stream>,
}

#[cfg(feature = "v100")]
pub(super) struct PrefetchedEngram {
    pub start: usize,
    pub len: usize,
    pub compressed: Vec<u32>,
    pub staged: StagedRows,
}

#[cfg(feature = "v100")]
pub(super) fn staged_feed(feeds: &[Option<EngramFeed>]) -> Option<&StagedRows> {
    feeds.iter().find_map(|feed| match feed {
        Some(EngramFeed::Staged(rows)) => Some(rows),
        _ => None,
    })
}

#[cfg(any(feature = "v100", test))]
pub(super) fn prefetch_engram_rows(
    assets: &EngramAssets,
    max_ngram_size: usize,
    slots: usize,
    active_slots: impl Iterator<Item = usize>,
    history_prefix: &[u32],
    next_ids: &[u32],
) -> Result<(Vec<u32>, Vec<Vec<i64>>)> {
    let lookback = max_ngram_size.saturating_sub(1);
    let tail_start = history_prefix.len().saturating_sub(lookback);
    let tail = &history_prefix[tail_start..];
    let compressed = compress_live(assets, next_ids, None)?;
    let mut combined = Vec::with_capacity(tail.len() + compressed.len());
    combined.extend_from_slice(tail);
    combined.extend_from_slice(&compressed);
    let mut rows = vec![Vec::new(); slots];
    for slot in active_slots {
        rows[slot] = assets
            .hasher
            .rows(slot, &combined, tail.len(), next_ids.len());
    }
    Ok((compressed, rows))
}

#[cfg(any(feature = "v100", test))]
const COLD_RING_DEPTH_ENV: &str = "MISTRALRS_V100_DSV41_COLD_RING_DEPTH";
#[cfg(any(feature = "v100", test))]
const SEQUENCE_PARALLEL_ENV: &str = "MISTRALRS_V100_DSV41_SEQUENCE_PARALLEL";
#[cfg(feature = "v100")]
const ISOLATE_DECODE_CANDIDATES_ENV: &str =
    "MISTRALRS_V100_DSV41_BATCHED_DECODE_ISOLATE_CANDIDATES";
#[cfg(feature = "v100")]
const SEQUENCE_PARALLEL_MIN_ROWS: usize = 256;
#[cfg(feature = "v100")]
const SEQUENCE_PARALLEL_MIN_WORLD: usize = 4;
#[cfg(feature = "v100")]
const SEQUENCE_PARALLEL_MAX_WORLD: usize = 8;

#[cfg(any(feature = "v100", test))]
fn cold_ring_depth(value: Option<&str>) -> Result<usize> {
    match value {
        None | Some("0") => Ok(0),
        Some("1") => Ok(1),
        Some("2") => Ok(2),
        Some(value) => bail!("{COLD_RING_DEPTH_ENV} must be 0, 1 or 2, got {value:?}"),
    }
}

#[cfg(any(feature = "v100", test))]
fn sequence_parallel(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(value) => bail!("{SEQUENCE_PARALLEL_ENV} must be 0 or 1, got {value:?}"),
    }
}

#[cfg(test)]
mod cold_ring_tests {
    use super::cold_ring_depth;

    #[test]
    fn depth_accepts_only_disabled_one_or_two() {
        for (value, expected) in [(None, 0), (Some("0"), 0), (Some("1"), 1), (Some("2"), 2)] {
            assert_eq!(cold_ring_depth(value).unwrap(), expected);
        }
        for value in ["", "3", "-1", "true", "01", " 1"] {
            assert!(cold_ring_depth(Some(value)).is_err());
        }
    }
}

impl Deepseek41Model {
    pub fn ffn_backend(&self) -> FfnBackend {
        if self.fast.is_some() {
            FfnBackend::Fast
        } else {
            FfnBackend::Reference
        }
    }

    /// Switches a loaded segment to `backend`; `observe` says what the fast path reports to observers and probes.
    pub fn with_ffn_backend(self, backend: FfnBackend, observe: Observe) -> Result<Self> {
        match backend {
            FfnBackend::Reference => {
                ensure!(
                    self.fast.is_none(),
                    "a segment converted to the fast backend cannot go back to the reference one"
                );
                Ok(self)
            }
            FfnBackend::Fast => {
                ensure!(
                    self.fast.is_none(),
                    "the segment is already on the fast backend"
                );
                self.into_fast(observe)
            }
        }
    }

    /// Has every fused-chain forward keep its route ids for [`Self::take_routes`]; a no-op off the fast backend.
    pub fn keep_routes(&mut self) {
        if let Some(fast) = &mut self.fast {
            fast.routes = Some(RouteSink::default());
        }
    }

    /// The route ids kept since the last call, `(layer, ids [T, topk])` in layer order per forward.
    pub fn take_routes(&self) -> Vec<(usize, Tensor)> {
        self.route_sink().map(RouteSink::take).unwrap_or_default()
    }

    pub(super) fn route_sink(&self) -> Option<&RouteSink> {
        self.fast.as_ref().and_then(|fast| fast.routes.as_ref())
    }

    pub fn with_decode_mode(self, mode: super::fast::DecodeMode) -> Result<Self> {
        if mode == super::fast::DecodeMode::Eager {
            let mut model = self;
            if let Some(fast) = &mut model.fast {
                fast.decode = mode;
            }
            return Ok(model);
        }
        #[cfg(feature = "v100")]
        {
            let mut model = self;
            let fast = model
                .fast
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("graph decode needs the fast FFN backend"))?;
            ensure!(
                fast.observe == Observe::Off,
                "graph decode needs observation off"
            );
            ensure!(model.blocks.iter().all(|block| matches!(&block.attn.engine, super::attn::AttnEngine::Fast(attn) if attn.graph_compatible())), "graph decode needs fast attention without selection observation");
            ensure!(
                !model.blocks.iter().any(|block| block.engram.is_some()) || fast.fetcher.is_some(),
                "graph decode needs raw Engram staging"
            );
            ensure!(
                model
                    .blocks
                    .iter()
                    .all(|block| block.moe.route_replay.is_none()),
                "graph decode does not take fixed expert routing"
            );
            ensure!(
                model
                    .blocks
                    .iter()
                    .all(|block| block.moe.cache_graph_compatible()),
                "graph decode requires device-managed host expert caches"
            );
            fast.decode = mode;
            Ok(model)
        }
        #[cfg(not(feature = "v100"))]
        bail!("graph decode needs the v100 build")
    }

    #[cfg(not(feature = "v100"))]
    fn into_fast(self, _observe: Observe) -> Result<Self> {
        bail!("the fast DeepSeek-V4.1 FFN path needs the v100 build")
    }

    #[cfg(feature = "v100")]
    fn into_fast(mut self, observe: Observe) -> Result<Self> {
        super::moe_fast::configure_cache_quotas(&mut self.blocks, self.tp.rank)?;
        let requested_depth = match std::env::var(COLD_RING_DEPTH_ENV) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => bail!("{COLD_RING_DEPTH_ENV}: {error}"),
        };
        let cold_ring_depth = cold_ring_depth(requested_depth.as_deref())?;
        ensure!(
            cold_ring_depth == 0 || !super::load::mapped_host_experts_requested(),
            "mapped host experts require cross-layer cold staging to be disabled"
        );
        ensure!(
            cold_ring_depth == 0 || self.tp.expert_policy == ExpertTpPolicy::BalancedRows,
            "cross-layer cold staging requires balanced expert TP"
        );
        let requested_sp = match std::env::var(SEQUENCE_PARALLEL_ENV) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => bail!("{SEQUENCE_PARALLEL_ENV}: {error}"),
        };
        let sequence_parallel = sequence_parallel(requested_sp.as_deref())?;
        ensure!(
            !sequence_parallel
                || (cfg!(feature = "nccl")
                    && matches!(
                        self.tp.world,
                        SEQUENCE_PARALLEL_MIN_WORLD | SEQUENCE_PARALLEL_MAX_WORLD
                    )),
            "sequence-parallel prefill requires NCCL and four or eight TP ranks"
        );
        ensure!(
            !sequence_parallel || self.blocks.iter().all(|b| b.plan.compress_ratio <= 2),
            "sequence-parallel prefill supports compression ratios 0, 1 and 2"
        );
        if !crate::v100::dsv41_mhc::hc_supported(HC_CHUNK_TOKENS, self.config.hidden_size) {
            bail!(
                "the fused mHC kernels do not take hidden size {}",
                self.config.hidden_size
            );
        }
        let workspace = match super::attn_fast::shared_hc_workspace(&self)? {
            Some(workspace) => {
                tracing::info!(
                    target: "dsv41_memory",
                    rank = self.tp.rank,
                    device = ?self.device.location(),
                    shared = true,
                    "DeepSeek-V4.1 HC/index scratch sharing activated"
                );
                workspace
            }
            None => Arc::new(HcWorkspace::new(
                HC_CHUNK_TOKENS,
                self.config.hidden_size,
                &self.device,
            )?),
        };
        let rank = self.tp.rank;
        self.blocks = std::mem::take(&mut self.blocks)
            .into_iter()
            .map(|block| block.into_fast(workspace.clone(), rank))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let fetcher = match (&self.engram, &self.config.engram) {
            (Some(assets), Some(engram))
                if assets.rows.row_bytes() > 0
                    && self.blocks.iter().any(|b| b.plan.engram_slot.is_some()) =>
            {
                let sharing = (self.tp.island_world > 1)
                    .then(|| -> Result<RowSharing> {
                        Ok(RowSharing {
                            shard: RowShard::new(self.tp.island_rank, self.tp.island_world)?,
                            gather: self
                                .blocks
                                .iter()
                                .find_map(|b| b.engram.as_ref()?.gather.clone())
                                .context("tensor-parallel Engram layers without an all-gather")?,
                        })
                    })
                    .transpose()?;
                Some(EngramFetcher::new(
                    assets.rows.clone(),
                    engram.layer_ids.len(),
                    engram.hash_cols(),
                    sharing,
                    &self.device,
                )?)
            }
            _ => None,
        };
        self.fast = Some(ModelFast {
            observe,
            decode: super::fast::DecodeMode::Eager,
            fetcher,
            cold_ring_depth,
            sequence_parallel,
            isolate_decode_candidates: std::env::var(ISOLATE_DECODE_CANDIDATES_ENV).as_deref()
                != Ok("0"),
            routes: None,
        });
        Ok(self)
    }
}

#[cfg(feature = "v100")]
impl Deepseek41Model {
    pub(crate) fn decode_batch_compatible(&self) -> bool {
        self.device.is_cuda()
            && self.embed.is_some()
            && self.head.is_some()
            && self.spec.layer_start == 0
            && self.spec.layer_end == self.config.num_hidden_layers
            && self.fast.as_ref().is_some_and(|fast| {
                matches!(
                    fast.decode,
                    super::fast::DecodeMode::Eager | super::fast::DecodeMode::Graph
                ) && fast.observe == Observe::Off
                    && fast.routes.is_none()
            })
            && self.blocks.iter().all(|block| {
                matches!(&block.attn.engine, super::attn::AttnEngine::Fast(attn) if attn.graph_compatible())
                    && block.moe.route_replay.is_none()
            })
    }

    #[cfg(feature = "v100")]
    pub(crate) fn uses_mapped_host_experts(&self) -> bool {
        self.blocks
            .iter()
            .filter_map(|block| block.moe.balanced_experts())
            .any(|experts| experts.uses_mapped_host_experts())
    }

    pub(crate) fn forward_decode_batch(
        &self,
        tokens: &[u32],
        states: &mut [&mut SeqState],
    ) -> Result<Tensor> {
        ensure!(
            self.decode_batch_compatible()
                && (2..=DECODE_ROWS).contains(&tokens.len())
                && tokens.len() == states.len(),
            "invalid DeepSeek-V4.1 decode batch"
        );
        let embed = self
            .embed
            .as_ref()
            .context("decode batch needs embeddings")?;
        let head = self
            .head
            .as_ref()
            .context("decode batch needs a language head")?;
        let x = embed.forward(tokens, &self.device)?;
        let h = x
            .unsqueeze(1)?
            .broadcast_as((tokens.len(), self.config.hc_mult, x.dim(1)?))?
            .contiguous()?;
        let mut residual = Residual::Fresh { h };
        let engram = self.batch_engram(tokens, states)?;
        let isolate_candidates = self
            .fast
            .as_ref()
            .is_some_and(|fast| fast.isolate_decode_candidates);
        let mut frames: Vec<_> = (0..states.len())
            .map(|_| {
                let mut frame = Frame::default();
                frame.fast.isolate_decode_candidates = isolate_candidates;
                frame
            })
            .collect();
        for (block, feed) in self.blocks.iter().zip(&engram) {
            residual = Residual::Pending(block.forward_fast_batch(
                residual,
                feed.as_ref(),
                states,
                &mut frames,
            )?);
        }
        let (Some(last), Residual::Pending(pending)) = (self.blocks.last(), residual) else {
            bail!("decode batch ended without a pending layer output");
        };
        let stream = last.settle(&pending)?;
        let logits = head.forward(&hc_pre(&stream.h, &stream.pre_mix)?)?;
        for state in states {
            state.position += 1;
            // Force recapture if a sequence leaves B=1 batched decode and later returns solo.
            state.decode.clear_graph();
        }
        Ok(logits)
    }

    fn batch_engram(
        &self,
        tokens: &[u32],
        states: &mut [&mut SeqState],
    ) -> Result<Vec<Option<EngramFeed>>> {
        let has_engram = self.blocks.iter().any(|block| block.engram.is_some());
        if !has_engram {
            return Ok(self.blocks.iter().map(|_| None).collect());
        }
        let assets = self
            .engram
            .as_ref()
            .context("this segment has Engram layers but no Engram tables")?;
        let config = self
            .config
            .engram
            .as_ref()
            .context("missing Engram config")?;
        ensure!(
            states
                .iter()
                .all(|state| state.ngram_history.len() == state.position),
            "Engram history and decode positions differ"
        );
        let mut rows = vec![Vec::new(); config.layer_ids.len()];
        for (state, id) in states.iter_mut().zip(assets.hasher.compress(tokens)?) {
            state.ngram_history.push(id);
            for slot in self
                .blocks
                .iter()
                .filter_map(|block| block.plan.engram_slot)
            {
                rows[slot].extend(assets.hasher.rows_at(
                    slot,
                    &state.ngram_history,
                    state.position,
                ));
            }
        }
        if let Some(fetcher) = self.fast.as_ref().and_then(|fast| fast.fetcher.as_ref()) {
            let staged = fetcher.begin(rows)?;
            return Ok(self.wrap_staged_feeds(&staged));
        }
        let width = assets.hasher.cols() * assets.rows.row_values();
        self.blocks
            .iter()
            .map(|block| {
                let Some(slot) = block.plan.engram_slot else {
                    return Ok(None);
                };
                let values = assets.rows.read(slot, &rows[slot])?;
                Ok(Some(EngramFeed::Rows(EngramInput {
                    rows: Tensor::from_vec(values, (tokens.len(), width), &self.device)?,
                    live: None,
                })))
            })
            .collect()
    }

    fn wrap_staged_feeds(&self, staged: &StagedRows) -> Vec<Option<EngramFeed>> {
        self.blocks
            .iter()
            .map(|block| {
                block
                    .plan
                    .engram_slot
                    .map(|_| EngramFeed::Staged(staged.clone()))
            })
            .collect()
    }

    pub(super) fn prefetch_engram_after(
        &self,
        next_start: usize,
        next_ids: &[u32],
        state: &SeqState,
        after: Option<&StagedRows>,
    ) -> Result<Option<PrefetchedEngram>> {
        if next_ids.is_empty() || next_ids.len() > STAGING_TOKENS {
            return Ok(None);
        }
        let Some(fetcher) = self.fast.as_ref().and_then(|fast| fast.fetcher.as_ref()) else {
            return Ok(None);
        };
        let Some(assets) = &self.engram else {
            return Ok(None);
        };
        let engram_cfg = self
            .config
            .engram
            .as_ref()
            .context("Engram rows without an Engram config")?;
        ensure!(
            state.ngram_history.len() == next_start,
            "Engram prefetch history covers {} positions, next chunk starts at {next_start}",
            state.ngram_history.len()
        );
        let (compressed, rows) = prefetch_engram_rows(
            assets,
            engram_cfg.max_ngram_size,
            engram_cfg.layer_ids.len(),
            self.blocks.iter().filter_map(|b| b.plan.engram_slot),
            &state.ngram_history,
            next_ids,
        )?;
        let staged = fetcher.begin_after(rows, after)?;
        Ok(Some(PrefetchedEngram {
            start: next_start,
            len: next_ids.len(),
            compressed,
            staged,
        }))
    }

    pub(super) fn consume_prefetched_engram(
        &self,
        start: usize,
        len: usize,
        state: &mut SeqState,
        prefetched: PrefetchedEngram,
    ) -> Result<Vec<Option<EngramFeed>>> {
        ensure!(
            prefetched.start == start && prefetched.len == len,
            "prefetched Engram chunk ({}..{}) does not match chunk ({}..{})",
            prefetched.start,
            prefetched.start + prefetched.len,
            start,
            start + len
        );
        ensure!(
            state.ngram_history.len() == start,
            "Engram history covers {} positions, the chunk starts at {start}",
            state.ngram_history.len()
        );
        state.ngram_history.extend(prefetched.compressed);
        Ok(self.wrap_staged_feeds(&prefetched.staged))
    }

    /// What each block's Engram layer consumes: rows streaming into staging when the fetcher takes the chunk (image chunks
    /// too, carrying their pass-through mask), else the rows the host reads and decodes.
    pub(super) fn engram_feeds(
        &self,
        tokens: Option<&[u32]>,
        start: usize,
        state: &mut SeqState,
        dead: Option<&[bool]>,
        ring: Option<usize>,
    ) -> Result<Vec<Option<EngramFeed>>> {
        let fetcher = self.fast.as_ref().and_then(|fast| fast.fetcher.as_ref());
        let chunk = tokens.map_or(0, <[u32]>::len);
        let (Some(fetcher), Some(assets), Some(tokens)) = (fetcher, &self.engram, tokens) else {
            return Ok(self
                .engram_inputs(tokens, start, state, dead)?
                .into_iter()
                .map(|input| input.map(EngramFeed::Rows))
                .collect());
        };
        if chunk > STAGING_TOKENS {
            return Ok(self
                .engram_inputs(Some(tokens), start, state, dead)?
                .into_iter()
                .map(|input| input.map(EngramFeed::Rows))
                .collect());
        }
        ensure!(
            state.ngram_history.len() == start,
            "Engram history covers {} positions, the chunk starts at {start}",
            state.ngram_history.len()
        );
        state
            .ngram_history
            .extend(compress_live(assets, tokens, dead)?);
        let slots = self
            .config
            .engram
            .as_ref()
            .context("Engram rows without an Engram config")?
            .layer_ids
            .len();
        let mut rows = vec![Vec::new(); slots];
        for slot in self.blocks.iter().filter_map(|b| b.plan.engram_slot) {
            rows[slot] = assets
                .hasher
                .rows(slot, &state.ngram_history, start, tokens.len());
        }
        let mut staged = match ring {
            Some(ring) => fetcher.begin_in(ring, rows)?,
            None => fetcher.begin(rows)?,
        };
        if let Some(dead) = dead {
            staged = staged.with_live(live_mask(dead, &self.device)?);
        }
        Ok(self.wrap_staged_feeds(&staged))
    }

    /// [`Self::forward_probed`] on the fused chain: the blocks hand each other the residual before their last update, and
    /// the streams are settled once at the end (and per layer when the observe level asks for it).
    pub(super) fn forward_fast(
        &self,
        input: FastInput<'_>,
        rows: LogitRows,
        state: &mut SeqState,
        observe: &mut dyn FnMut(usize, &Stream) -> Result<()>,
        probe: &mut dyn FnMut(usize, &str, &Tensor) -> candle_core::Result<()>,
    ) -> Result<SegmentOutput> {
        let FastInput {
            segment: input,
            images,
            prefill,
        } = input;
        let fast = self
            .fast
            .as_ref()
            .context("this segment is not on the fast backend")?;
        ensure!(
            input.start == state.position,
            "chunk starts at {} but the sequence is at {}",
            input.start,
            state.position
        );
        let n = input.tokens.map_or_else(
            || input.stream.as_ref().map_or(0, |stream| stream.h.dims()[0]),
            <[u32]>::len,
        );
        let row_plan = if prefill && fast.sequence_parallel && n >= SEQUENCE_PARALLEL_MIN_ROWS {
            ensure!(
                images.is_none(),
                "sequence-parallel prefill requires a text chunk"
            );
            self.prefill_row_plan(input.start, n)?
        } else {
            None
        };
        let streams = self.config.hc_mult;
        let residual = match (&self.embed, input.stream) {
            (Some(embed), None) => {
                let ids = input.tokens.context("the embedding needs token ids")?;
                let mut x = match &row_plan {
                    Some(plan) => embed.forward_rows(ids, &self.device, plan)?,
                    None => embed.forward(ids, &self.device)?,
                };
                for (offset, rows) in images.map_or(&[][..], |images| images.rows) {
                    x = x.slice_scatter0(rows, *offset)?;
                }
                let h = x
                    .unsqueeze(1)?
                    .broadcast_as((x.dim(0)?, streams, x.dim(1)?))?
                    .contiguous()?;
                Residual::Fresh { h }
            }
            (None, Some(stream)) => Residual::Settled(match &row_plan {
                Some(plan) => Stream {
                    h: plan.local(&stream.h)?.force_contiguous()?,
                    pre_mix: plan.local(&stream.pre_mix)?.force_contiguous()?,
                },
                None => stream,
            }),
            (Some(_), Some(_)) => bail!("a segment that embeds takes no incoming streams"),
            (None, None) => bail!("this segment needs the previous segment's streams"),
        };
        let n = row_plan.map_or(residual.rows()?, |plan| plan.rows);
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
        let engram = self.engram_feeds(
            input.tokens,
            input.start,
            state,
            images.map(|images| images.mask),
            None,
        )?;
        self.run_fast_layers(
            FastStep {
                residual,
                engram: &engram,
                start: input.start,
                rows,
                state,
                frame: &mut Frame::default(),
                prefill,
                row_plan,
            },
            observe,
            probe,
        )
    }

    pub(super) fn prefill_row_plan(&self, start: usize, rows: usize) -> Result<Option<RowPlan>> {
        if !self
            .fast
            .as_ref()
            .is_some_and(|fast| fast.sequence_parallel)
            || rows < SEQUENCE_PARALLEL_MIN_ROWS
        {
            return Ok(None);
        }
        let stream = self.device.as_cuda_device()?.cuda_stream();
        ensure!(stream.capture_status().map_err(candle_core::Error::wrap)?
                == candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
                "sequence-parallel prefill does not run in a capture");
        let plan = RowPlan::new(start, rows, self.tp.rank, self.tp.world)?;
        tracing::info!(
            rank = self.tp.rank,
            start = start,
            tokens = rows,
            local_rows = plan.local_rows,
            packet_rows = plan.packet_rows,
            "DeepSeek-V4.1 sequence-parallel prefill enabled"
        );
        Ok(Some(plan))
    }

    pub(super) fn run_fast_blocks(
        &self,
        step: FastStep<'_>,
        range: std::ops::Range<usize>,
        observe: &mut dyn FnMut(usize, &Stream) -> Result<()>,
        probe: &mut dyn FnMut(usize, &str, &Tensor) -> candle_core::Result<()>,
    ) -> Result<FastBlockOutput> {
        let FastStep {
            mut residual,
            engram,
            start,
            state,
            frame,
            prefill,
            row_plan,
            ..
        } = step;
        let n = row_plan.map_or(residual.rows()?, |plan| plan.rows);
        let blocks = &self.blocks[range.clone()];
        let fast = self
            .fast
            .as_ref()
            .context("the fused chain is not loaded")?;
        let (level, routes) = (fast.observe, fast.routes.as_ref());
        let mut cold_ring = if prefill && n > DECODE_ROWS && fast.cold_ring_depth > 0 {
            let stream = self.device.as_cuda_device()?.cuda_stream();
            ensure!(stream.capture_status().map_err(candle_core::Error::wrap)?
                == candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
                "cross-layer cold staging does not run in a capture");
            let layers: Vec<_> = blocks
                .iter()
                .filter_map(|block| {
                    block
                        .moe
                        .balanced_experts()
                        .map(|cache| (block.plan.index, cache))
                })
                .collect();
            let device_bytes_upper_bound =
                mistralrs_quant::V100Dsv41ColdRing::planned_device_bytes(
                    layers.iter().copied(),
                    fast.cold_ring_depth,
                )?;
            tracing::info!(
                rank = self.tp.rank,
                start,
                tokens = n,
                depth = fast.cold_ring_depth,
                device_bytes_upper_bound,
                "DeepSeek-V4.1 cross-layer cold prefill ring planned"
            );
            if device_bytes_upper_bound == 0 {
                None
            } else {
                Some(mistralrs_quant::V100Dsv41ColdRing::new(
                    layers,
                    fast.cold_ring_depth,
                )?)
            }
        } else {
            None
        };
        let mut settled = None;
        for (block, engram) in blocks.iter().zip(&engram[range]) {
            let layer = block.plan.index;
            let cold_layer = cold_ring
                .as_mut()
                .map(|ring| ring.take(layer))
                .transpose()?
                .flatten();
            let out = block.forward_fast(
                residual,
                ChainCtx {
                    start,
                    engram: engram.as_ref(),
                    level,
                    frame,
                    seq: &mut *state,
                    probe: &mut |name, tensor| {
                        if let Some(routes) = routes.filter(|_| name == ROUTE_IDS_PROBE) {
                            routes.push(layer, tensor);
                        }
                        #[cfg(test)]
                        if let Some(operator) = match name {
                            ROUTE_IDS_PROBE => Some("route_ids"),
                            "route_weights" => Some("route_weights"),
                            _ => None,
                        } {
                            super::prefill_probe::record(
                                layer,
                                operator,
                                super::prefill_probe::Scope::Replicated,
                                start,
                                tensor,
                            )?;
                        }
                        probe(layer, name, tensor)
                    },
                    cold_layer,
                    row_plan: row_plan.as_ref(),
                },
            )?;
            if let Some(ring) = &mut cold_ring {
                ring.advance()?;
            }
            if let Some(stream) = &out.settled {
                match &row_plan {
                    Some(plan) => observe(
                        layer,
                        &Stream {
                            h: self.reduce.gather_rows(&stream.h, plan)?,
                            pre_mix: self.reduce.gather_rows(&stream.pre_mix, plan)?,
                        },
                    )?,
                    None => observe(layer, stream)?,
                }
            }
            settled = out.settled;
            residual = Residual::Pending(out.pending);
        }
        if let Some(ring) = &mut cold_ring {
            ring.finish()?;
            tracing::info!(rank = self.tp.rank, start, tokens = n,
                ring_device_bytes = ring.actual_device_bytes(), stats = ?ring.stats(),
                "DeepSeek-V4.1 cross-layer cold prefill ring completed");
        }
        Ok(FastBlockOutput { residual, settled })
    }

    pub(super) fn run_fast_layers(
        &self,
        step: FastStep<'_>,
        observe: &mut dyn FnMut(usize, &Stream) -> Result<()>,
        probe: &mut dyn FnMut(usize, &str, &Tensor) -> candle_core::Result<()>,
    ) -> Result<SegmentOutput> {
        let FastStep {
            residual,
            engram,
            start,
            rows,
            state,
            frame,
            prefill,
            row_plan,
        } = step;
        let n = row_plan.map_or(residual.rows()?, |plan| plan.rows);
        let FastBlockOutput { residual, settled } = self.run_fast_blocks(
            FastStep {
                residual,
                engram,
                start,
                rows,
                state: &mut *state,
                frame,
                prefill,
                row_plan,
            },
            0..self.blocks.len(),
            observe,
            probe,
        )?;
        state.position += n;
        let mut stream = match (settled, residual) {
            (Some(stream), _) => stream,
            (None, Residual::Pending(pending)) => self
                .blocks
                .last()
                .context("a segment has at least one layer")?
                .settle(&pending)?,
            (None, _) => bail!("the fused chain ended without a pending update"),
        };
        let collapsed = hc_pre(&stream.h, &stream.pre_mix)?;
        let next_input = self
            .next_attn_norm
            .as_ref()
            .map(|norm| {
                let local =
                    rms_norm(&collapsed, norm, self.config.rms_norm_eps)?.to_dtype(DType::F16)?;
                match &row_plan {
                    Some(plan) => self.reduce.gather_rows(&local, plan),
                    None => Ok(local),
                }
            })
            .transpose()?;
        let logits = match (&self.head, rows) {
            (Some(head), LogitRows::Last) => {
                let last = match &row_plan {
                    Some(plan) => self.reduce.gather_tail(&collapsed, plan)?,
                    None => collapsed.narrow(0, n - 1, 1)?,
                };
                Some(head.forward(&last)?)
            }
            (Some(head), LogitRows::All) => {
                let collapsed = match &row_plan {
                    Some(plan) => self.reduce.gather_rows(&collapsed, plan)?,
                    None => collapsed,
                };
                Some(head.forward(&collapsed)?)
            }
            _ => None,
        };
        let gather_stream = self.next_attn_norm.is_some()
            || self.head.is_none()
            || self
                .fast
                .as_ref()
                .is_some_and(|fast| fast.observe != Observe::Off);
        if let (true, Some(plan)) = (gather_stream, &row_plan) {
            stream = Stream {
                h: self.reduce.gather_rows(&stream.h, plan)?,
                pre_mix: self.reduce.gather_rows(&stream.pre_mix, plan)?,
            };
        }
        Ok(SegmentOutput {
            stream,
            next_input,
            logits,
        })
    }
}

#[cfg(test)]
mod prefetch_tests {
    use std::sync::Arc;

    use anyhow::Result;

    use super::prefetch_engram_rows;
    use crate::models::deepseek41::{
        config::EngramConfig,
        engram::{EngramAssets, EngramHasher, EngramRows, DEAD_TOKEN},
        model::compress_live,
    };

    struct DummyRows {
        width: usize,
    }

    impl EngramRows for DummyRows {
        fn row_values(&self) -> usize {
            self.width
        }

        fn read(&self, _slot: usize, rows: &[i64]) -> Result<Vec<f32>> {
            Ok(vec![0.0; rows.len() * self.width])
        }
    }

    fn test_assets() -> (EngramConfig, EngramAssets) {
        let config = EngramConfig {
            layer_ids: vec![1, 14],
            num_embeddings: vec![660, 864],
            max_ngram_size: 4,
            vocab_size: 100,
            n_heads: 2,
            head_dim: 32,
            pad_id: 2,
            compressed_vocab_size: 50,
            file: String::new(),
        };
        let primes = [
            101i64, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157,
        ];
        let mut offsets = Vec::with_capacity(primes.len());
        for layer in 0..2 {
            let mut acc = 0i64;
            for &p in &primes[layer * 6..(layer + 1) * 6] {
                offsets.push(acc);
                acc += p;
            }
        }
        let layers =
            EngramHasher::split_layers(&primes, &offsets, &[3, 5, 7, 9, 11, 13, 17, 19], &config)
                .unwrap();
        let token_map = (0..config.vocab_size as u32).map(|i| i % 50).collect();
        let assets = EngramAssets {
            hasher: EngramHasher::new(token_map, layers, &config).unwrap(),
            rows: Arc::new(DummyRows {
                width: config.head_dim,
            }),
        };
        (config, assets)
    }

    #[test]
    fn zero_mutation_prefetch_hashing_matches_sequential_across_lookbacks_and_prefix() -> Result<()>
    {
        let (config, assets) = test_assets();
        let next_ids: Vec<u32> = (0..11).map(|i| ((i * 19 + 7) % 99) as u32).collect();

        for next_start in [0usize, 1, 2, 3, 17] {
            let prefix_ids: Vec<u32> = (0..next_start)
                .map(|i| ((i * 13 + 5) % 99) as u32)
                .collect();
            let mut prefetch_history = compress_live(&assets, &prefix_ids, None)?;
            if next_start == 17 {
                // Inject a dead token inside the lookback tail to verify block boundary parity.
                prefetch_history[15] = DEAD_TOKEN;
            }
            let history_snapshot = prefetch_history.clone();

            let (compressed, prefetched_rows) = prefetch_engram_rows(
                &assets,
                config.max_ngram_size,
                config.layer_ids.len(),
                0..config.layer_ids.len(),
                &prefetch_history,
                &next_ids,
            )?;
            assert_eq!(prefetch_history, history_snapshot);

            let mut seq_history = history_snapshot;
            seq_history.extend(compress_live(&assets, &next_ids, None)?);
            prefetch_history.extend(compressed);
            assert_eq!(prefetch_history, seq_history);

            for slot in 0..config.layer_ids.len() {
                let expected = assets
                    .hasher
                    .rows(slot, &seq_history, next_start, next_ids.len());
                assert_eq!(
                    prefetched_rows[slot], expected,
                    "next_start={next_start} slot={slot}"
                );
            }
        }

        // Multi-chunk continuation starting after a cached prefix (prefix_tokens > 0).
        let prefix_tokens = 12usize;
        let prefix_ids: Vec<u32> = (0..prefix_tokens)
            .map(|i| ((i * 7 + 1) % 99) as u32)
            .collect();
        let tail_chunks: [&[u32]; 3] = [&[11, 22, 33, 44], &[55, 66], &[77, 88, 99, 10, 1]];

        let mut seq_history = compress_live(&assets, &prefix_ids, None)?;
        let mut pref_history = seq_history.clone();
        let mut next_start = prefix_tokens;
        for chunk in tail_chunks {
            let before = pref_history.clone();
            let (compressed, pref_rows) = prefetch_engram_rows(
                &assets,
                config.max_ngram_size,
                config.layer_ids.len(),
                0..config.layer_ids.len(),
                &pref_history,
                chunk,
            )?;
            assert_eq!(pref_history, before);

            seq_history.extend(compress_live(&assets, chunk, None)?);
            pref_history.extend(compressed);
            assert_eq!(pref_history, seq_history);

            for slot in 0..config.layer_ids.len() {
                let expected = assets
                    .hasher
                    .rows(slot, &seq_history, next_start, chunk.len());
                assert_eq!(
                    pref_rows[slot], expected,
                    "prefix continuation start={next_start} slot={slot}"
                );
            }
            next_start += chunk.len();
        }
        Ok(())
    }
}
