use std::collections::VecDeque;
#[cfg(feature = "v100")]
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex, MutexGuard, OnceLock,
};

#[cfg(feature = "v100")]
use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode;
use candle_core::{DType, Result, Tensor, D};

use super::{
    drafter::{
        forward::{block_embeds, DrafterOps, Side},
        pack_taps_candle, pad_candidates_for_select, Backend, Drafter, DrafterExec, DrafterState,
        HeadCandidates, SampleDraftSpec, SampledDrafts, SelectSampledArgs, BLOCK_ROWS, CANDIDATES,
        DRAFTS, MAX_CONTEXT_ROWS, TAP_LAYERS,
    },
    hc::Glm5NextBoundaryTarget,
    kda::{Glm5NextKda, Glm5NextKdaCache},
    layer::{Glm5NextAttnBlock, Glm5NextDecoderLayer, Glm5NextLayerCache, Glm5NextLayerEntry},
    mla::{Glm5NextMla, Glm5NextMlaCache},
    model::{Glm5NextCache, Glm5NextModel},
    spec::{accept_prefix, VerifyHead, MAX_VERIFY_ROWS},
    stage::{Glm5NextStageIn, Glm5NextStageOut},
};

#[cfg(feature = "v100")]
use super::{
    drafter::{check_candidates_for_select, sample_lattice_walk},
    mla::verify_graph_bucket,
    model::{
        token_rows,
        verify::{compact_copy, overwrite as overwrite_verify_buf},
    },
    spec::Glm5NextVerifyGraphs,
    stage::STREAM_DTYPE,
};
#[cfg(feature = "v100")]
use crate::{
    pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
    },
    v100::{glm5_kda_verify::KdaVerifyBuffers, glm5_mla::DecodeBucket},
};

pub const ENV_GLM5_SPEC_TREE: &str = "GLM5_SPEC_TREE";
pub const MAX_MULTI_SPEC_SLOTS: usize = 8;
pub const MAX_MULTI_VERIFY_ROWS: usize = 64;
pub const MAX_TREE_VERIFY_ROWS: usize = 16;
pub const SPARSE_VERIFY_TOPK: usize = 128;
pub const MIN_TREE_SPEC_K: usize = 4;
pub const MAX_TREE_FORK_PARENT: usize = 3;
pub const MIN_SECONDARY_LEN: usize = 4;
pub const TREE_WIRE_NO_FORK: u32 = u32::MAX;
pub const TREE_WIRE_WORDS: usize = 2 * DRAFTS + 1;

const _: () = assert!(MAX_MULTI_VERIFY_ROWS >= MAX_VERIFY_ROWS);
#[cfg(feature = "cuda")]
const _: () = assert!(SPARSE_VERIFY_TOPK == crate::ops::CUDA_TOPK_MAX_K);
#[cfg(feature = "v100")]
const _: () = assert!(SPARSE_VERIFY_TOPK == crate::v100::glm5_drafter_select::SPARSE_TOPK);

const SPARSE_MAX_UNIT_UNIFORM: f32 = 0.999_999_94;

const MAX_CACHED_MULTI_VERIFY_GRAPHS: usize = 6;
const MAX_WARMED_MULTI_VERIFY_KEYS: usize = 16;
const MAX_CACHED_BATCHED_DRAFTER_GRAPHS: usize = 8;
#[cfg(feature = "v100")]
const KDA_MULTI_KERNEL_MAX_SLOTS: usize = 8;
#[cfg(feature = "v100")]
const MLA_MULTI_KERNEL_MAX_SLOTS: usize = 8;
#[cfg(feature = "v100")]
const DRAFTER_MULTI_KERNEL_MAX_SLOTS: usize = 8;
#[cfg(feature = "v100")]
const MAX_HEAD_CAND_ROWS: usize = crate::v100::glm5_drafter_select::MAX_TOPK_ROWS;
#[cfg(feature = "v100")]
const MAX_CACHED_TREE_VERIFY_GRAPHS: usize = 1;
#[cfg(feature = "v100")]
const MAX_WARMED_TREE_VERIFY_KEYS: usize = 8;
#[cfg(feature = "v100")]
const TREE_MASK_BYTES: usize = MAX_TREE_VERIFY_ROWS * std::mem::size_of::<u16>();
#[cfg(feature = "v100")]
const TREE_FORK_WORDS: usize = 2;
#[cfg(feature = "v100")]
const TREE_FORK_BYTES: usize = TREE_FORK_WORDS * std::mem::size_of::<i32>();
#[cfg(feature = "v100")]
const TREE_META_WORDS: usize = TREE_MASK_BYTES / std::mem::size_of::<i32>() + TREE_FORK_WORDS;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpecTreeMode {
    Auto,
    #[default]
    Off,
}

pub fn parse_spec_tree_mode(raw: Option<&str>) -> SpecTreeMode {
    match raw.map(str::trim) {
        Some(v)
            if v.eq_ignore_ascii_case("auto")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("tree")
                || v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes") =>
        {
            SpecTreeMode::Auto
        }
        _ => SpecTreeMode::Off,
    }
}

pub fn configured_spec_tree_mode() -> SpecTreeMode {
    parse_spec_tree_mode(std::env::var(ENV_GLM5_SPEC_TREE).ok().as_deref())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecTreePlan {
    pub primary: Vec<u32>,
    pub fork_parent: Option<usize>,
    pub secondary: Vec<u32>,
}

impl SpecTreePlan {
    pub fn linear(primary: Vec<u32>) -> Self {
        Self {
            primary,
            fork_parent: None,
            secondary: Vec::new(),
        }
    }

    pub fn has_secondary(&self) -> bool {
        self.fork_parent.is_some() && !self.secondary.is_empty()
    }

    pub fn total_rows(&self) -> usize {
        1 + self.primary.len() + self.secondary.len()
    }

    pub fn branch_start(&self) -> usize {
        1 + self.primary.len()
    }

    pub fn verify_tokens(&self, last_token: u32) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(self.total_rows());
        tokens.push(last_token);
        tokens.extend_from_slice(&self.primary);
        if self.has_secondary() {
            tokens.extend_from_slice(&self.secondary);
        }
        tokens
    }

    pub fn parents(&self) -> Vec<Option<usize>> {
        let mut parents = Vec::with_capacity(self.total_rows());
        parents.push(None);
        for i in 0..self.primary.len() {
            parents.push(Some(i));
        }
        if let Some(fp) = self.fork_parent.filter(|_| !self.secondary.is_empty()) {
            let bs = self.branch_start();
            for s in 0..self.secondary.len() {
                parents.push(Some(if s == 0 { fp } else { bs + s - 1 }));
            }
        }
        parents
    }

    pub fn tree_mask(&self) -> [u16; MAX_TREE_VERIFY_ROWS] {
        compute_tree_mask(&self.parents())
    }

    pub fn truncate_for_budget(&self, max_depth: usize, max_verify_rows: usize) -> Self {
        let row_cap = max_verify_rows.min(MAX_TREE_VERIFY_ROWS);
        let k_eff = self
            .primary
            .len()
            .min(max_depth)
            .min(row_cap.saturating_sub(1));
        let primary = self.primary[..k_eff].to_vec();
        let rem_rows = row_cap.saturating_sub(1 + k_eff);
        if let Some(fp) = self
            .fork_parent
            .filter(|&fp| fp < k_eff && !self.secondary.is_empty() && rem_rows > 0)
        {
            let sec_keep = self.secondary.len().min(k_eff - fp).min(rem_rows);
            if sec_keep > 0 && self.secondary[0] != primary[fp] {
                return Self {
                    primary,
                    fork_parent: Some(fp),
                    secondary: self.secondary[..sec_keep].to_vec(),
                };
            }
        }
        Self::linear(primary)
    }
}

pub fn compute_tree_mask(parents: &[Option<usize>]) -> [u16; MAX_TREE_VERIFY_ROWS] {
    let mut mask = [0u16; MAX_TREE_VERIFY_ROWS];
    let n = parents.len().min(MAX_TREE_VERIFY_ROWS);
    for q in 0..n {
        let self_bit = 1u16 << q;
        mask[q] = match parents[q] {
            Some(p) if p < q => self_bit | mask[p],
            _ => self_bit,
        };
    }
    mask
}

fn best_candidate(scores: &[f32]) -> Option<(f32, usize)> {
    let mut best: Option<(f32, usize)> = None;
    for (c, &s) in scores.iter().enumerate() {
        if s.is_finite() && best.is_none_or(|(bs, _)| s > bs) {
            best = Some((s, c));
        }
    }
    best
}

pub fn build_top2_tree_from_lattice(
    lattice: &[Vec<Vec<f32>>],
    cand_ids: &[Vec<u32>],
    count: usize,
) -> Result<SpecTreePlan> {
    if !(1..=DRAFTS).contains(&count) || lattice.len() < count || cand_ids.len() < count {
        candle_core::bail!(
            "tree lattice expects count in 1..={DRAFTS}, got count={count} lattice={} ids={}",
            lattice.len(),
            cand_ids.len()
        );
    }
    let (primary_cands, primary) =
        super::drafter::forward::walk(&lattice[..count], &cand_ids[..count]);
    build_top2_tree_with_primary(&primary_cands, primary, lattice, cand_ids, count)
}

pub fn build_top2_tree_with_primary(
    primary_cands: &[usize],
    primary: Vec<u32>,
    lattice: &[Vec<Vec<f32>>],
    cand_ids: &[Vec<u32>],
    count: usize,
) -> Result<SpecTreePlan> {
    if count < MIN_TREE_SPEC_K || primary.len() < count || primary_cands.len() < count {
        return Ok(SpecTreePlan::linear(primary));
    }
    let rem_budget = MAX_TREE_VERIFY_ROWS.saturating_sub(1 + count);
    if rem_budget < MIN_SECONDARY_LEN {
        return Ok(SpecTreePlan::linear(primary));
    }
    let max_fork = MAX_TREE_FORK_PARENT.min(count - MIN_SECONDARY_LEN);
    let mut chosen: Option<(f32, usize, usize)> = None;
    for j in 0..=max_fork {
        let sec_len = (count - j).min(rem_budget);
        if sec_len < MIN_SECONDARY_LEN {
            continue;
        }
        let prev = if j == 0 { 0 } else { primary_cands[j - 1] };
        let Some(row) = lattice[j].get(prev) else {
            continue;
        };
        let c1 = primary_cands[j];
        let Some(&s1) = row.get(c1).filter(|s| s.is_finite()) else {
            continue;
        };
        let tok1 = primary[j];
        let mut runner_up: Option<(f32, usize)> = None;
        for (c, &s) in row.iter().enumerate() {
            if c != c1
                && cand_ids[j].get(c).copied() != Some(tok1)
                && s.is_finite()
                && runner_up.is_none_or(|(bs, _)| s > bs)
            {
                runner_up = Some((s, c));
            }
        }
        if let Some((s2, c2)) = runner_up {
            let margin = (s1 - s2).max(0.0);
            if chosen.is_none_or(|(bm, _, _)| margin < bm) {
                chosen = Some((margin, j, c2));
            }
        }
    }
    let Some((_, fork_parent, first_cand)) = chosen else {
        return Ok(SpecTreePlan::linear(primary));
    };
    let sec_len = (count - fork_parent).min(rem_budget);
    let mut secondary = Vec::with_capacity(sec_len);
    secondary.push(cand_ids[fork_parent][first_cand]);
    let mut cur_cand = first_cand;
    for step in (fork_parent + 1)..(fork_parent + sec_len) {
        let Some(row) = lattice[step].get(cur_cand) else {
            break;
        };
        let c_next = best_candidate(row).map_or(0, |(_, c)| c);
        secondary.push(cand_ids[step][c_next]);
        cur_cand = c_next;
    }
    Ok(SpecTreePlan {
        primary,
        fork_parent: Some(fork_parent),
        secondary,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    pub accepted_nodes: Vec<usize>,
    pub emitted_tokens: Vec<u32>,
    pub used_secondary: bool,
    pub accepted_drafts: usize,
}

pub fn verify_tree_longest_path(
    plan: &SpecTreePlan,
    greedy_rows: &[u32],
) -> Result<TreeVerifyOutcome> {
    let expected = plan.total_rows();
    if greedy_rows.len() != expected {
        candle_core::bail!(
            "verify_tree_longest_path expected {expected} greedy ids, got {}",
            greedy_rows.len()
        );
    }
    let pri_rows = 1 + plan.primary.len();
    let m_pri = accept_prefix(&plan.primary, &greedy_rows[..pri_rows]);
    if let Some(fp) = plan.fork_parent.filter(|_| !plan.secondary.is_empty()) {
        let bs = plan.branch_start();
        let mut sec_nodes = Vec::with_capacity(1 + fp + plan.secondary.len());
        sec_nodes.extend(0..=fp);
        sec_nodes.extend(bs..(bs + plan.secondary.len()));
        let mut m_sec = 0usize;
        for step in 0..(fp + plan.secondary.len()) {
            let draft = if step < fp {
                plan.primary[step]
            } else {
                plan.secondary[step - fp]
            };
            if greedy_rows[sec_nodes[step]] == draft {
                m_sec += 1;
            } else {
                break;
            }
        }
        if m_sec > m_pri {
            let accepted_nodes = sec_nodes[..=m_sec].to_vec();
            let emitted_tokens = accepted_nodes.iter().map(|&idx| greedy_rows[idx]).collect();
            return Ok(TreeVerifyOutcome {
                accepted_nodes,
                emitted_tokens,
                used_secondary: true,
                accepted_drafts: m_sec,
            });
        }
    }
    let accepted_nodes: Vec<usize> = (0..=m_pri).collect();
    let emitted_tokens = accepted_nodes.iter().map(|&idx| greedy_rows[idx]).collect();
    Ok(TreeVerifyOutcome {
        accepted_nodes,
        emitted_tokens,
        used_secondary: false,
        accepted_drafts: m_pri,
    })
}

pub fn encode_tree_wire(plan: &SpecTreePlan) -> [u32; TREE_WIRE_WORDS] {
    let mut out = [0u32; TREE_WIRE_WORDS];
    for (i, &tok) in plan.primary.iter().take(DRAFTS).enumerate() {
        out[i] = tok;
    }
    out[DRAFTS] = match plan.fork_parent.filter(|_| !plan.secondary.is_empty()) {
        Some(fp) => fp as u32,
        None => TREE_WIRE_NO_FORK,
    };
    if plan.has_secondary() {
        for (i, &tok) in plan.secondary.iter().take(DRAFTS).enumerate() {
            out[DRAFTS + 1 + i] = tok;
        }
    }
    out
}

pub fn decode_tree_wire(words: &[u32], count: usize) -> Result<SpecTreePlan> {
    if words.len() < TREE_WIRE_WORDS {
        candle_core::bail!(
            "decode_tree_wire expected at least {TREE_WIRE_WORDS} words, got {}",
            words.len()
        );
    }
    let k = count.min(DRAFTS);
    let primary = words[..k].to_vec();
    let fork_raw = words[DRAFTS];
    if fork_raw == TREE_WIRE_NO_FORK || k == 0 {
        return Ok(SpecTreePlan::linear(primary));
    }
    let fp = fork_raw as usize;
    let rem = MAX_TREE_VERIFY_ROWS.saturating_sub(1 + k);
    if fp >= k || rem == 0 {
        return Ok(SpecTreePlan::linear(primary));
    }
    let sec_len = (k - fp).min(rem).min(DRAFTS);
    let secondary = words[(DRAFTS + 1)..(DRAFTS + 1 + sec_len)].to_vec();
    if secondary.is_empty() || secondary[0] == primary[fp] {
        return Ok(SpecTreePlan::linear(primary));
    }
    Ok(SpecTreePlan {
        primary,
        fork_parent: Some(fp),
        secondary,
    })
}

pub fn compact_tap_rows(tap: &Tensor, path: &[usize]) -> Result<Tensor> {
    if path.is_empty() {
        candle_core::bail!("compact_tap_rows requires at least 1 accepted node");
    }
    let cols = *tap.dims().last().ok_or_else(|| {
        candle_core::Error::Msg("compact_tap_rows expected non-scalar tap".into())
    })?;
    let total = tap.elem_count() / cols;
    let flat = tap.reshape((total, cols))?;
    if path.iter().copied().eq(0..path.len()) {
        return flat
            .narrow(0, 0, path.len())?
            .to_dtype(DType::F16)?
            .contiguous();
    }
    if let Some(split) = (1..path.len()).find(|&i| path[i] != path[i - 1] + 1) {
        let head_ok = path[..split].iter().copied().eq(0..split);
        let tail_start = path[split];
        let tail_len = path.len() - split;
        let tail_ok = path[split..]
            .iter()
            .copied()
            .eq(tail_start..(tail_start + tail_len));
        if head_ok && tail_ok {
            let head = flat.narrow(0, 0, split)?;
            let tail = flat.narrow(0, tail_start, tail_len)?;
            return Tensor::cat(&[&head, &tail], 0)?
                .to_dtype(DType::F16)?
                .contiguous();
        }
    }
    let ids: Vec<u32> = path.iter().map(|&idx| idx as u32).collect();
    let idx_t = Tensor::from_vec(ids, path.len(), tap.device())?;
    flat.index_select(&idx_t, 0)?
        .to_dtype(DType::F16)?
        .contiguous()
}

fn tap_mean_rows(streams: &Tensor) -> Result<Tensor> {
    let (b, s, _n, d) = streams.dims4()?;
    #[cfg(feature = "v100")]
    if crate::v100::enabled() && streams.device().is_cuda() && streams.dtype() == DType::F16 {
        return crate::v100::glm5_next_mhc::hc_mean(streams)?
            .reshape((b * s, d))?
            .contiguous();
    }
    streams
        .to_dtype(DType::F32)?
        .mean(2)?
        .to_dtype(DType::F16)?
        .reshape((b * s, d))?
        .contiguous()
}

#[derive(Clone, Debug)]
pub struct SparseTopKVerifyOut {
    pub top_vals: Tensor,
    pub top_ids: Tensor,
}

#[derive(Clone, Copy, Debug)]
pub struct SparseVerifySlotSpec<'a> {
    pub row_offset: usize,
    pub drafts: &'a [u32],
    pub q_token_ids: Option<&'a [u32]>,
    pub q_probs: Option<&'a [f32]>,
    pub q_width: usize,
    pub inv_temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub accept_uniforms: &'a [f32],
    pub bonus_uniform: f32,
}

impl SparseTopKVerifyOut {
    pub fn reject_and_sample_slots(
        &self,
        slots: &[SparseVerifySlotSpec<'_>],
    ) -> Result<Vec<(usize, u32)>> {
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "v100")]
        if crate::v100::enabled()
            && self.top_vals.device().is_cuda()
            && slots.len() <= crate::v100::glm5_drafter_select::MAX_MULTI_SLOTS
            && slots.iter().all(|s| {
                let has_q = s.q_token_ids.is_some() && s.q_probs.is_some() && s.q_width > 0;
                !has_q || s.q_width <= CANDIDATES
            })
        {
            let gpu_slots: Vec<crate::v100::glm5_drafter_select::SparseRejectSlotParams<'_>> =
                slots
                    .iter()
                    .map(
                        |s| crate::v100::glm5_drafter_select::SparseRejectSlotParams {
                            row_offset: s.row_offset,
                            drafts: s.drafts,
                            q_token_ids: s.q_token_ids,
                            q_probs: s.q_probs,
                            q_width: s.q_width,
                            inv_temperature: s.inv_temperature,
                            top_k: s.top_k,
                            top_p: s.top_p,
                            min_p: s.min_p,
                            accept_uniforms: s.accept_uniforms,
                            bonus_uniform: s.bonus_uniform,
                        },
                    )
                    .collect();
            return crate::v100::glm5_drafter_select::sparse_topk_reject_multi(
                &self.top_vals,
                &self.top_ids,
                &gpu_slots,
            );
        }
        reject_and_sample_slots_host(&self.top_vals, &self.top_ids, slots)
    }
}

fn reject_and_sample_slots_host(
    top_vals: &Tensor,
    top_ids: &Tensor,
    slots: &[SparseVerifySlotSpec<'_>],
) -> Result<Vec<(usize, u32)>> {
    let (total_rows, cols) = top_vals.dims2()?;
    if cols != SPARSE_VERIFY_TOPK || top_ids.dims() != [total_rows, SPARSE_VERIFY_TOPK] {
        candle_core::bail!(
            "SparseTopKVerifyOut expects [{total_rows}, {SPARSE_VERIFY_TOPK}], got {:?} and {:?}",
            top_vals.dims(),
            top_ids.dims()
        );
    }
    let vals_host = top_vals.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let ids_host = top_ids.to_dtype(DType::U32)?.to_vec2::<u32>()?;
    let mut out = Vec::with_capacity(slots.len());
    for (slot_idx, s) in slots.iter().enumerate() {
        let k_eff = s.drafts.len();
        if k_eff > DRAFTS
            || s.accept_uniforms.len() < k_eff
            || s.row_offset.saturating_add(k_eff) >= total_rows
        {
            candle_core::bail!(
                "sparse_topk_reject invalid slot {slot_idx}: row_offset={} drafts={k_eff} total_rows={total_rows}",
                s.row_offset
            );
        }
        let inv_t = f64::from(s.inv_temperature);
        if !(inv_t > 0.0) || !inv_t.is_finite() {
            candle_core::bail!(
                "sparse_topk_reject invalid inv_temperature {} on slot {slot_idx}",
                s.inv_temperature
            );
        }
        let row_k = if s.top_k == 0 {
            SPARSE_VERIFY_TOPK
        } else {
            (s.top_k as usize).clamp(1, SPARSE_VERIFY_TOPK)
        };
        let use_top_p = s.top_p > 0.0 && s.top_p < 1.0;
        let use_min_p = s.min_p > 0.0 && s.min_p < 1.0;
        let has_q = s.q_token_ids.is_some() && s.q_probs.is_some() && s.q_width > 0 && k_eff > 0;
        if has_q {
            let need = k_eff * s.q_width;
            if s.q_token_ids.expect("checked").len() < need
                || s.q_probs.expect("checked").len() < need
            {
                candle_core::bail!(
                    "sparse_topk_reject slot {slot_idx} q slices shorter than {need}"
                );
            }
        }

        let mut rejected: Option<(usize, u32)> = None;
        for t in 0..k_eff {
            let vals = &vals_host[s.row_offset + t];
            let ids = &ids_host[s.row_offset + t];
            if !vals[0].is_finite() {
                candle_core::bail!("sparse_topk_reject non-finite top_val on slot {slot_idx}");
            }
            let max_s = f64::from(vals[0]) * inv_t;
            let mut p_w = [0.0f64; SPARSE_VERIFY_TOPK];
            let mut topk_sum = 0.0f64;
            for i in 0..row_k {
                let v = vals[i];
                if v.is_finite() {
                    let e = (f64::from(v) * inv_t - max_s).exp();
                    if e.is_finite() && e > 0.0 {
                        p_w[i] = e;
                        topk_sum += e;
                    }
                }
            }
            if !(topk_sum > 0.0) || !topk_sum.is_finite() {
                candle_core::bail!("sparse_topk_reject degenerate topk_sum on slot {slot_idx}");
            }
            if use_top_p {
                let cutoff = f64::from(s.top_p) * topk_sum;
                let mut cum = 0.0f64;
                for i in 0..row_k {
                    if i > 0 && cum >= cutoff {
                        p_w[i] = 0.0;
                    } else {
                        cum += p_w[i];
                    }
                }
            }
            if use_min_p {
                let floor = p_w[0] * f64::from(s.min_p);
                for w in &mut p_w[1..row_k] {
                    if *w <= floor {
                        *w = 0.0;
                    }
                }
            }
            let mut total = 0.0f64;
            for w in &mut p_w[..row_k] {
                if *w > 0.0 && w.is_finite() {
                    total += *w;
                } else {
                    *w = 0.0;
                }
            }
            if !(total > 0.0) || !total.is_finite() {
                candle_core::bail!("sparse_topk_reject zero filtered sum on slot {slot_idx}");
            }
            let draft = s.drafts[t];
            let mut p_draft = 0.0f64;
            for i in 0..row_k {
                p_w[i] /= total;
                if ids[i] == draft && p_w[i] > 0.0 {
                    p_draft = p_w[i];
                }
            }

            let (q_sum, q_draft) = if has_q {
                let q_ids = &s.q_token_ids.expect("checked")[t * s.q_width..(t + 1) * s.q_width];
                let q_pr = &s.q_probs.expect("checked")[t * s.q_width..(t + 1) * s.q_width];
                let mut qs = 0.0f64;
                let mut ds = 0.0f64;
                for (&qid, &qp) in q_ids.iter().zip(q_pr.iter()) {
                    let pv = f64::from(qp.max(0.0));
                    qs += pv;
                    if qid == draft {
                        ds += pv;
                    }
                }
                (qs, if qs > 0.0 { ds / qs } else { 0.0 })
            } else {
                (1.0, 1.0)
            };

            let accept_prob = if q_draft > 0.0 {
                (p_draft / q_draft).min(1.0)
            } else {
                0.0
            };
            let u_acc = f64::from(s.accept_uniforms[t].clamp(0.0, SPARSE_MAX_UNIT_UNIFORM));
            if u_acc < accept_prob {
                continue;
            }

            let mut res: Vec<(u32, f64)> = Vec::with_capacity(row_k);
            for i in 0..row_k {
                let p_tok = p_w[i];
                if !(p_tok > 0.0) {
                    continue;
                }
                let tok = ids[i];
                let q_tok = if has_q {
                    if q_sum > 0.0 {
                        let q_ids =
                            &s.q_token_ids.expect("checked")[t * s.q_width..(t + 1) * s.q_width];
                        let q_pr = &s.q_probs.expect("checked")[t * s.q_width..(t + 1) * s.q_width];
                        let mut raw = 0.0f64;
                        for (&qid, &qp) in q_ids.iter().zip(q_pr.iter()) {
                            if qid == tok {
                                raw += f64::from(qp.max(0.0));
                            }
                        }
                        raw / q_sum
                    } else {
                        0.0
                    }
                } else if tok == draft {
                    1.0
                } else {
                    0.0
                };
                let w = (p_tok - q_tok).max(0.0);
                if w > 0.0 && w.is_finite() {
                    res.push((tok, w));
                }
            }
            if res.is_empty() {
                for i in 0..row_k {
                    if p_w[i] > 0.0 {
                        res.push((ids[i], p_w[i]));
                    }
                }
            }
            res.sort_by_key(|&(tok, _)| tok);
            let res_sum: f64 = res.iter().map(|&(_, w)| w).sum();
            let target = f64::from(s.bonus_uniform.clamp(0.0, SPARSE_MAX_UNIT_UNIFORM)) * res_sum;
            let mut cum = 0.0f64;
            let mut picked = res[0].0;
            for &(tok, w) in &res {
                picked = tok;
                cum += w;
                if cum > target {
                    break;
                }
            }
            rejected = Some((t, picked));
            break;
        }

        if let Some(res_out) = rejected {
            out.push(res_out);
            continue;
        }

        let b_vals = &vals_host[s.row_offset + k_eff];
        let b_ids = &ids_host[s.row_offset + k_eff];
        if !b_vals[0].is_finite() {
            candle_core::bail!("sparse_topk_reject non-finite bonus top_val on slot {slot_idx}");
        }
        if row_k == 1 {
            out.push((k_eff, b_ids[0]));
            continue;
        }
        let scaled_max = b_vals[0] * s.inv_temperature;
        if !scaled_max.is_finite() {
            candle_core::bail!("sparse_topk_reject bonus overflow on slot {slot_idx}");
        }
        let mut bonus_p = [0.0f32; SPARSE_VERIFY_TOPK];
        let mut denom = 0.0f32;
        for i in 0..row_k {
            let v = b_vals[i];
            bonus_p[i] = if v.is_finite() {
                (v * s.inv_temperature - scaled_max).exp()
            } else {
                0.0
            };
            denom += bonus_p[i];
        }
        if !(denom > 0.0) || !denom.is_finite() {
            candle_core::bail!("sparse_topk_reject degenerate bonus denom on slot {slot_idx}");
        }
        let mut prob_sum = 0.0f32;
        for p in &mut bonus_p[..row_k] {
            *p /= denom;
            prob_sum += *p;
        }
        let mut retained = row_k;
        if use_top_p {
            let cutoff = s.top_p * prob_sum;
            let mut nucleus = 0.0f32;
            for (i, &p) in bonus_p[..row_k].iter().enumerate() {
                if nucleus >= cutoff && i > 0 {
                    retained = i;
                    break;
                }
                nucleus += p;
            }
        }
        let min_prob = if use_min_p {
            bonus_p[0] * s.min_p
        } else {
            -1.0
        };
        let mut total = 0.0f32;
        for &p in &bonus_p[..retained] {
            if !use_min_p || p > min_prob {
                total += p;
            }
        }
        if !(total > 0.0) || !total.is_finite() {
            candle_core::bail!("sparse_topk_reject zero bonus total on slot {slot_idx}");
        }
        let target = s.bonus_uniform.clamp(0.0, SPARSE_MAX_UNIT_UNIFORM) * total;
        let mut cum = 0.0f32;
        let mut picked = b_ids[0];
        for i in 0..retained {
            let p = bonus_p[i];
            if use_min_p && p <= min_prob {
                continue;
            }
            picked = b_ids[i];
            cum += p;
            if cum > target {
                break;
            }
        }
        out.push((k_eff, picked));
    }
    Ok(out)
}

fn topk128_host(logits: &Tensor) -> Result<SparseTopKVerifyOut> {
    let (rows, vocab) = logits.dims2()?;
    let k_keep = SPARSE_VERIFY_TOPK.min(vocab);
    let data = logits.to_vec2::<f32>()?;
    let mut vals_out = Vec::with_capacity(rows * SPARSE_VERIFY_TOPK);
    let mut ids_out = Vec::with_capacity(rows * SPARSE_VERIFY_TOPK);
    for row in &data {
        let mut pairs: Vec<(f32, u32)> = row
            .iter()
            .enumerate()
            .map(|(idx, &v)| (if v.is_nan() { f32::NEG_INFINITY } else { v }, idx as u32))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for i in 0..SPARSE_VERIFY_TOPK {
            let (v, id) = if i < k_keep {
                pairs[i]
            } else {
                (f32::NEG_INFINITY, 0)
            };
            vals_out.push(v);
            ids_out.push(id);
        }
    }
    Ok(SparseTopKVerifyOut {
        top_vals: Tensor::from_vec(vals_out, (rows, SPARSE_VERIFY_TOPK), logits.device())?,
        top_ids: Tensor::from_vec(ids_out, (rows, SPARSE_VERIFY_TOPK), logits.device())?,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiSlotSlice {
    pub offset: usize,
    pub rows: usize,
}

fn forward_kda_multi_verify(
    kda: &Glm5NextKda,
    x: &Tensor,
    slices: &[MultiSlotSlice],
    caches: &mut [&mut Glm5NextCache],
    layer_idx: usize,
    allow_partial: bool,
) -> Result<(Tensor, bool)> {
    #[cfg(feature = "v100")]
    let total_rows = x.dim(1)?;
    #[cfg(feature = "v100")]
    if let Some(kernels) = kda.v100.as_ref().filter(|_| x.dtype() == DType::F16) {
        use crate::v100::glm5_kda_verify as kv;
        let width = kernels.layout().width();
        let proj = kda.project(x)?.reshape((total_rows, width))?.contiguous()?;
        let gated =
            unsafe { Tensor::empty((total_rows, kda.local_conv_dim), DType::F16, x.device())? };
        let mut slot_states = Vec::with_capacity(slices.len());
        for (slice, slot_cache) in slices.iter().zip(caches.iter_mut()) {
            let Glm5NextLayerCache::Kda(c) = &mut slot_cache.layers[layer_idx] else {
                candle_core::bail!("expected KDA cache at layer {layer_idx}");
            };
            let state = kda.v100_state(c, 1, x.device())?;
            let bufs = kda.prepare_verify_buffers(c, kernels, &state, x.device())?;
            c.verify = Some(bufs);
            slot_states.push((state, slice.offset, slice.rows));
        }
        let mut multi_slots = Vec::with_capacity(slices.len());
        for ((state, row_offset, rows), slot_cache) in slot_states.iter().zip(caches.iter_mut()) {
            let Glm5NextLayerCache::Kda(c) = &mut slot_cache.layers[layer_idx] else {
                candle_core::bail!("expected KDA cache at layer {layer_idx}");
            };
            multi_slots.push(kv::KdaMultiVerifySlot {
                state,
                bufs: c.verify.as_mut().expect("prepared verify buffers"),
                row_offset: *row_offset,
                rows: *rows,
            });
        }
        for slot_chunk in multi_slots.chunks_mut(KDA_MULTI_KERNEL_MAX_SLOTS) {
            kv::verify_multi_into(kernels, &proj, slot_chunk, &gated)?;
        }
        let out = kda
            .o_proj
            .forward(&gated.reshape((1, total_rows, kda.local_conv_dim))?)?;
        if allow_partial {
            return Ok((out, true));
        }
        return Ok((kda.all_reduce.sum_all_reduce(&out)?, false));
    }

    let _ = allow_partial;
    let mut outs = Vec::with_capacity(slices.len());
    for (slice, slot_cache) in slices.iter().zip(caches.iter_mut()) {
        let Glm5NextLayerCache::Kda(c) = &mut slot_cache.layers[layer_idx] else {
            candle_core::bail!("expected KDA cache at layer {layer_idx}");
        };
        let mut snaps = Vec::with_capacity(slice.rows);
        let mut slot_outs = Vec::with_capacity(slice.rows);
        for r in 0..slice.rows {
            let x_r = x.narrow(1, slice.offset + r, 1)?.contiguous()?;
            slot_outs.push(kda.forward_reference(&x_r, c)?);
            snaps.push(
                c.capture_snapshot()?
                    .ok_or_else(|| candle_core::Error::Msg("KDA snapshot missing".into()))?,
            );
        }
        c.ref_verify = Some(snaps);
        outs.push(Tensor::cat(&slot_outs, 1)?);
    }
    Ok((Tensor::cat(&outs, 1)?, false))
}

fn forward_mla_multi_verify(
    mla: &Glm5NextMla,
    x: &Tensor,
    slices: &[MultiSlotSlice],
    caches: &mut [&mut Glm5NextCache],
    layer_idx: usize,
    allow_partial: bool,
) -> Result<(Tensor, bool)> {
    let (_b, total_rows, hid) = x.dims3()?;
    #[cfg(feature = "v100")]
    if mla.latent_kernels {
        use crate::v100::glm5_mla as kernels;
        let dev = x.device();
        let mut stores = Vec::with_capacity(slices.len());
        let mut steps = Vec::with_capacity(slices.len());
        for (slice, slot_cache) in slices.iter().zip(caches.iter_mut()) {
            let Glm5NextLayerCache::Mla(c) = &mut slot_cache.layers[layer_idx] else {
                candle_core::bail!("expected MLA cache at layer {layer_idx}");
            };
            c.wait_pending_restore_event(dev)?;
            let store = c.latent_store(1, slice.rows, dev)?.verifying();
            let step = kernels::Step {
                batch: 1,
                tokens: slice.rows,
                past: c.seqlen(),
            };
            stores.push(store);
            steps.push(step);
        }
        // Re-check after all slots call latent_store because elastic reclaim can evict an earlier slot.
        let use_cold_batch = caches.iter().any(|c| {
            matches!(
                &c.layers[layer_idx],
                Glm5NextLayerCache::Mla(m) if m.has_evicted_cold_blocks() || m.has_sharded_kpool()
            )
        });
        if use_cold_batch {
            let mut mla_caches: Vec<&mut Glm5NextMlaCache> = Vec::with_capacity(caches.len());
            for slot_cache in caches.iter_mut() {
                let Glm5NextLayerCache::Mla(c) = &mut slot_cache.layers[layer_idx] else {
                    candle_core::bail!("expected MLA cache at layer {layer_idx}");
                };
                mla_caches.push(c);
            }
            return mla.forward_multi_verify_cold(x, slices, &mut mla_caches, allow_partial);
        }
        {
            for (slice, slot_cache) in slices.iter().zip(caches.iter_mut()) {
                let Glm5NextLayerCache::Mla(c) = &mut slot_cache.layers[layer_idx] else {
                    candle_core::bail!("expected MLA cache at layer {layer_idx}");
                };
                c.set_verify_rows(Some(slice.rows));
            }
            let xs = x.to_dtype(DType::F16)?.reshape((total_rows, hid))?;
            let xp = mla.x_proj.forward(&xs)?;
            let fw = mla.finish_weights();
            let mla_slots: Vec<kernels::MultiVerifySlot<'_>> = slices
                .iter()
                .zip(stores.iter())
                .zip(steps.iter())
                .map(|((slice, store), &step)| kernels::MultiVerifySlot {
                    cache: store,
                    step,
                    row_offset: slice.offset,
                })
                .collect();
            let (q_lora, w_idx) = if mla_slots.len() <= MLA_MULTI_KERNEL_MAX_SLOTS {
                let finished = kernels::finish_multi_verify(&xp, &fw, &mla_slots)?;
                (finished.q_lora, finished.w_idx)
            } else {
                let chunks = mla_slots.len().div_ceil(MLA_MULTI_KERNEL_MAX_SLOTS);
                let mut q_parts = Vec::with_capacity(chunks);
                let mut w_parts = Vec::with_capacity(chunks);
                for chunk in mla_slots.chunks(MLA_MULTI_KERNEL_MAX_SLOTS) {
                    let row0 = chunk[0].row_offset;
                    let chunk_rows: usize = chunk.iter().map(|s| s.step.tokens).sum();
                    let rebased: Vec<kernels::MultiVerifySlot<'_>> = chunk
                        .iter()
                        .map(|s| kernels::MultiVerifySlot {
                            cache: s.cache,
                            step: s.step,
                            row_offset: s.row_offset - row0,
                        })
                        .collect();
                    let xp_c = xp.narrow(0, row0, chunk_rows)?.contiguous()?;
                    let f = kernels::finish_multi_verify(&xp_c, &fw, &rebased)?;
                    q_parts.push(f.q_lora);
                    w_parts.push(f.w_idx);
                }
                (Tensor::cat(&q_parts, 0)?, Tensor::cat(&w_parts, 0)?)
            };
            let qp = mla.q_proj.forward(&q_lora)?;
            let q_abs_cat = mla.absorb(&qp, total_rows)?;
            let q_col = mla.local_heads * mla.qk_nope_head_dim;
            let v_cat = if mla_slots.len() <= MLA_MULTI_KERNEL_MAX_SLOTS {
                let sel = if steps.iter().any(|s| s.sparse()) {
                    Some(kernels::index_select_multi_verify(
                        &qp, q_col, &w_idx, &mla_slots,
                    )?)
                } else {
                    None
                };
                if let Some(dcp) = &mla.dcp_comm {
                    let (ctx_cat, lse_cat) = kernels::attention_multi_verify_with_lse(
                        &q_abs_cat,
                        &mla_slots,
                        sel.as_ref(),
                        mla.kq_scale as f32,
                        mla.attn_rows(steps[0]),
                    )?;
                    let v_local = mla.unabsorb(&ctx_cat, total_rows)?;
                    dcp.merge_v(&v_local, &lse_cat, mla.local_heads)?
                } else {
                    let ctx_cat = kernels::attention_multi_verify(
                        &q_abs_cat,
                        &mla_slots,
                        sel.as_ref(),
                        mla.kq_scale as f32,
                        mla.attn_rows(steps[0]),
                    )?;
                    mla.unabsorb(&ctx_cat, total_rows)?
                }
            } else {
                let chunks = mla_slots.len().div_ceil(MLA_MULTI_KERNEL_MAX_SLOTS);
                let mut ctx_parts = Vec::with_capacity(chunks);
                let mut lse_parts = Vec::with_capacity(chunks);
                let planned = mla.attn_rows(steps[0]);
                for chunk in mla_slots.chunks(MLA_MULTI_KERNEL_MAX_SLOTS) {
                    let row0 = chunk[0].row_offset;
                    let chunk_rows: usize = chunk.iter().map(|s| s.step.tokens).sum();
                    let rebased: Vec<kernels::MultiVerifySlot<'_>> = chunk
                        .iter()
                        .map(|s| kernels::MultiVerifySlot {
                            cache: s.cache,
                            step: s.step,
                            row_offset: s.row_offset - row0,
                        })
                        .collect();
                    let sel = if rebased.iter().any(|s| s.step.sparse()) {
                        let qp_c = qp.narrow(0, row0, chunk_rows)?.contiguous()?;
                        let w_c = w_idx.narrow(0, row0, chunk_rows)?.contiguous()?;
                        Some(kernels::index_select_multi_verify(
                            &qp_c, q_col, &w_c, &rebased,
                        )?)
                    } else {
                        None
                    };
                    let q_abs_c = q_abs_cat.narrow(0, row0, chunk_rows)?.contiguous()?;
                    if mla.dcp_comm.is_some() {
                        let (ctx_c, lse_c) = kernels::attention_multi_verify_with_lse(
                            &q_abs_c,
                            &rebased,
                            sel.as_ref(),
                            mla.kq_scale as f32,
                            planned,
                        )?;
                        ctx_parts.push(ctx_c);
                        lse_parts.push(lse_c);
                    } else {
                        ctx_parts.push(kernels::attention_multi_verify(
                            &q_abs_c,
                            &rebased,
                            sel.as_ref(),
                            mla.kq_scale as f32,
                            planned,
                        )?);
                    }
                }
                let ctx_cat = Tensor::cat(&ctx_parts, 0)?;
                let v_local = mla.unabsorb(&ctx_cat, total_rows)?;
                if let Some(dcp) = &mla.dcp_comm {
                    let lse_cat = Tensor::cat(&lse_parts, 0)?;
                    dcp.merge_v(&v_local, &lse_cat, mla.local_heads)?
                } else {
                    v_local
                }
            };
            let out = mla.o_proj.forward(&v_cat)?.reshape((1, total_rows, hid))?;
            if allow_partial {
                return Ok((out.to_dtype(x.dtype())?, true));
            }
            return Ok((
                mla.all_reduce.sum_all_reduce(&out)?.to_dtype(x.dtype())?,
                false,
            ));
        }
    }

    let _ = (total_rows, hid, allow_partial);
    let mut outs = Vec::with_capacity(slices.len());
    for (slice, slot_cache) in slices.iter().zip(caches.iter_mut()) {
        let Glm5NextLayerCache::Mla(c) = &mut slot_cache.layers[layer_idx] else {
            candle_core::bail!("expected MLA cache at layer {layer_idx}");
        };
        let x_b = x.narrow(1, slice.offset, slice.rows)?.contiguous()?;
        outs.push(mla.forward_reference_verify(&x_b, c)?);
    }
    Ok((Tensor::cat(&outs, 1)?, false))
}

fn forward_kda_tree_verify(
    kda: &Glm5NextKda,
    x: &Tensor,
    cache: &mut Glm5NextKdaCache,
    fork: Option<(usize, usize)>,
    fork_dev: Option<&Tensor>,
    allow_partial: bool,
) -> Result<(Tensor, bool)> {
    let (_b, rows, _) = x.dims3()?;
    #[cfg(feature = "v100")]
    if let Some(kernels) = kda.v100.as_ref().filter(|_| x.dtype() == DType::F16) {
        use crate::v100::glm5_kda_verify as kv;
        let state = kda.v100_state(cache, 1, x.device())?;
        let mut bufs = kda.prepare_verify_buffers(cache, kernels, &state, x.device())?;
        let width = kernels.layout().width();
        let proj = kda.project(x)?.reshape((rows, width))?.contiguous()?;
        let gated = match fork_dev {
            Some(fd) => kv::verify_tree_device(kernels, &proj, &state, &mut bufs, fd, fork)?,
            None => kv::verify_tree(kernels, &proj, &state, &mut bufs, fork)?,
        };
        cache.verify = Some(bufs);
        let out = kda
            .o_proj
            .forward(&gated.reshape((1, rows, kda.local_conv_dim))?)?;
        if allow_partial {
            return Ok((out, true));
        }
        return Ok((kda.all_reduce.sum_all_reduce(&out)?, false));
    }

    let _ = (fork_dev, allow_partial);
    let mut snaps = Vec::with_capacity(rows);
    let mut outs = Vec::with_capacity(rows);
    for r in 0..rows {
        if let Some((fp, bs)) = fork {
            if r == bs {
                cache.restore_snapshot(&snaps[fp])?;
            }
        }
        let x_r = x.narrow(1, r, 1)?.contiguous()?;
        outs.push(kda.forward_reference(&x_r, cache)?);
        snaps.push(
            cache
                .capture_snapshot()?
                .ok_or_else(|| candle_core::Error::Msg("KDA tree snapshot missing".into()))?,
        );
    }
    cache.ref_verify = Some(snaps);
    Ok((Tensor::cat(&outs, 1)?, false))
}

fn forward_mla_tree_verify(
    mla: &Glm5NextMla,
    x: &Tensor,
    cache: &mut Glm5NextMlaCache,
    tree_mask: &[u16],
    tree_mask_u8: Option<&Tensor>,
    allow_partial: bool,
) -> Result<(Tensor, bool)> {
    let (_b, rows, hid) = x.dims3()?;
    #[cfg(feature = "v100")]
    if mla.latent_kernels && !cache.has_sharded_kpool() && cache.can_stay_hot_for_tree() {
        use crate::v100::glm5_mla as kernels;
        cache.wait_pending_restore_event(x.device())?;
        let mask_dev = tree_mask_u8
            .ok_or_else(|| candle_core::Error::Msg("tree_mask_u8 required on CUDA".into()))?;
        let store = cache.latent_store(1, rows, x.device())?.verifying();
        if !cache.has_evicted_cold_blocks() && !cache.has_sharded_kpool() {
            let step = kernels::Step {
                batch: 1,
                tokens: rows,
                past: cache.seqlen(),
            };
            let xs = x.to_dtype(DType::F16)?.reshape((rows, hid))?;
            let xp = mla.x_proj.forward(&xs)?;
            let finished = kernels::finish_tree(&xp, &mla.finish_weights(), &store, step)?;
            let qp = mla.q_proj.forward(&finished.q_lora)?;
            let q_col = mla.local_heads * mla.qk_nope_head_dim;
            let sel = if step.past / kernels::KPOOL > kernels::TOPK_POOLS {
                Some(kernels::index_select_tree(
                    &qp,
                    q_col,
                    &finished.w_idx,
                    &store,
                    step,
                )?)
            } else {
                None
            };
            let q_abs = mla.absorb(&qp, rows)?;
            let ctx = kernels::attention_tree(
                &q_abs,
                &store,
                sel.as_ref(),
                step,
                mla.kq_scale as f32,
                mask_dev,
            )?;
            let v = mla.unabsorb(&ctx, rows)?;
            let out = mla.o_proj.forward(&v)?.reshape((1, rows, hid))?;
            cache.set_verify_rows(Some(rows));
            if allow_partial {
                return Ok((out.to_dtype(x.dtype())?, true));
            }
            return Ok((
                mla.all_reduce.sum_all_reduce(&out)?.to_dtype(x.dtype())?,
                false,
            ));
        }
    }

    let _ = (rows, hid, tree_mask_u8, allow_partial);
    Ok((mla.forward_reference_tree(x, cache, tree_mask)?, false))
}

pub(super) struct LayerAfterAttnCtx<'a> {
    pub(super) layer: &'a Glm5NextDecoderLayer,
    pub(super) streams: &'a Tensor,
    pub(super) attn_out: &'a Tensor,
    pub(super) is_partial: bool,
    pub(super) act_dtype: DType,
    pub(super) next: Option<&'a Glm5NextDecoderLayer>,
}

pub(super) fn finish_layer_after_attn(
    ctx: LayerAfterAttnCtx<'_>,
    entry: Glm5NextLayerEntry,
) -> Result<(Tensor, Option<Glm5NextLayerEntry>)> {
    let LayerAfterAttnCtx {
        layer,
        streams,
        attn_out,
        is_partial,
        act_dtype,
        next,
    } = ctx;
    #[cfg(feature = "v100")]
    if is_partial {
        return layer.finish_after_attn_partial(streams, attn_out, &entry.state, act_dtype, next);
    }
    let _ = is_partial;
    let (streams_mid, ffn_in, ffn_state) = layer.hc_attn.combine_and_pre_collapse(
        streams,
        attn_out,
        &entry.state,
        Glm5NextBoundaryTarget {
            next_hc: &layer.hc_ffn,
            next_norm_weight: &layer.post_attention_layernorm,
            out_dtype: act_dtype,
        },
    )?;
    let ffn_out = layer.ffn.forward(&ffn_in)?;
    let Some(next) = next else {
        let streams = layer
            .hc_ffn
            .combine_in_place(streams_mid, &ffn_out, &ffn_state)?;
        return Ok((streams, None));
    };
    let (streams, x, state) = layer.hc_ffn.combine_and_pre_collapse_in_place(
        streams_mid,
        &ffn_out,
        ffn_state,
        Glm5NextBoundaryTarget {
            next_hc: &next.hc_attn,
            next_norm_weight: &next.input_layernorm,
            out_dtype: act_dtype,
        },
    )?;
    Ok((streams, Some(Glm5NextLayerEntry { x, state })))
}

impl Glm5NextCache {
    #[cfg(not(feature = "v100"))]
    pub fn commit_verified(&mut self, accepted_rows: usize) -> Result<()> {
        self.commit_multi_slot_verified(accepted_rows)
    }

    pub fn commit_multi_slot_verified(&mut self, accepted_rows: usize) -> Result<()> {
        if !(1..=MAX_VERIFY_ROWS).contains(&accepted_rows) {
            candle_core::bail!(
                "a slot verify pass keeps 1..={MAX_VERIFY_ROWS} rows, not {accepted_rows}"
            );
        }
        for layer in &mut self.layers {
            match layer {
                Glm5NextLayerCache::Kda(c) => c.commit_verified(accepted_rows)?,
                Glm5NextLayerCache::Mla(c) => c.commit_verified(accepted_rows)?,
            }
        }
        self.seqlen += accepted_rows;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MultiHeadMode {
    Stage(VerifyHead),
    SparseTopK,
}

#[cfg(feature = "v100")]
#[derive(Clone)]
enum MultiVerifyOut {
    Stage(Glm5NextStageOut),
    Sparse(SparseTopKVerifyOut),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MultiVerifySlotKey {
    epoch: u64,
    rows: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MultiVerifyKey<B> {
    n_slots: u8,
    head: MultiHeadMode,
    tap_count: u8,
    taps: [u8; TAP_LAYERS.len()],
    mla: B,
    slots: [Option<MultiVerifySlotKey>; MAX_MULTI_SPEC_SLOTS],
}

#[cfg(feature = "v100")]
fn merge_verify_bucket(acc: DecodeBucket, next: DecodeBucket) -> DecodeBucket {
    match (acc, next) {
        (DecodeBucket::Sparse { stride: a }, DecodeBucket::Sparse { stride: b }) => {
            DecodeBucket::Sparse { stride: a.max(b) }
        }
        (DecodeBucket::Sparse { stride }, DecodeBucket::Dense)
        | (DecodeBucket::Dense, DecodeBucket::Sparse { stride }) => DecodeBucket::Sparse { stride },
        (DecodeBucket::Dense, DecodeBucket::Dense) => DecodeBucket::Dense,
    }
}

#[cfg(feature = "v100")]
struct MultiVerifyGraphState {
    handle: CudaGraphHandle,
    input: Tensor,
    output: MultiVerifyOut,
    taps: Vec<Tensor>,
    kda_verify: Vec<Vec<Option<KdaVerifyBuffers>>>,
    greedy_publish: bool,
}

#[cfg(feature = "v100")]
pub(super) struct MultiVerifyGraph {
    state: Mutex<MultiVerifyGraphState>,
}

#[cfg(feature = "v100")]
impl MultiVerifyGraph {
    fn state(&self) -> Result<MutexGuard<'_, MultiVerifyGraphState>> {
        self.state.lock().map_err(|_| {
            candle_core::Error::Msg("the GLM5 multi-verify graph state is poisoned".into())
        })
    }
}

pub(super) struct MultiVerifyCache<B, G> {
    warm: VecDeque<MultiVerifyKey<B>>,
    graphs: VecDeque<(MultiVerifyKey<B>, G)>,
    cooldown: super::spec::GraphCaptureCooldown,
}

impl<B, G> Default for MultiVerifyCache<B, G> {
    fn default() -> Self {
        Self {
            warm: VecDeque::new(),
            graphs: VecDeque::new(),
            cooldown: super::spec::GraphCaptureCooldown::default(),
        }
    }
}

impl<B: Copy + Eq, G: Clone> MultiVerifyCache<B, G> {
    fn get_lru(&mut self, key: &MultiVerifyKey<B>) -> Option<G> {
        let pos = self.graphs.iter().position(|(k, _)| k == key)?;
        let entry = self.graphs.remove(pos)?;
        let val = entry.1.clone();
        self.graphs.push_back(entry);
        Some(val)
    }

    fn mark_warm(&mut self, key: MultiVerifyKey<B>) -> bool {
        if self.warm.contains(&key) {
            return true;
        }
        if self.warm.len() >= MAX_WARMED_MULTI_VERIFY_KEYS {
            self.warm.pop_front();
        }
        self.warm.push_back(key);
        false
    }

    fn insert_lru(&mut self, key: MultiVerifyKey<B>, graph: G) {
        if let Some(pos) = self.graphs.iter().position(|(k, _)| *k == key) {
            self.graphs.remove(pos);
        } else if self.graphs.len() >= MAX_CACHED_MULTI_VERIFY_GRAPHS {
            self.graphs.pop_front();
        }
        self.graphs.push_back((key, graph));
        self.cooldown.reset();
    }

    fn note_capture_oom(&mut self) {
        self.warm.clear();
        self.cooldown.note_oom();
    }

    fn tick_cooldown(&mut self) -> bool {
        self.cooldown.tick()
    }

    fn reset_cooldown(&mut self) {
        self.cooldown.reset();
    }

    fn take_evicted_for_capture(&mut self, key: &MultiVerifyKey<B>) -> Vec<G> {
        let mut evicted = Vec::new();
        let mut kept = VecDeque::with_capacity(self.graphs.len());
        while let Some((k, g)) = self.graphs.pop_front() {
            if k != *key {
                kept.push_back((k, g));
            } else {
                evicted.push(g);
            }
        }
        while kept.len() >= MAX_CACHED_MULTI_VERIFY_GRAPHS {
            if let Some((_, g)) = kept.pop_front() {
                evicted.push(g);
            }
        }
        self.graphs = kept;
        evicted
    }

    fn take_all(&mut self) -> Vec<G> {
        self.warm.clear();
        self.graphs.drain(..).map(|(_, g)| g).collect()
    }
}

#[cfg(feature = "v100")]
pub(super) type Glm5NextMultiVerifyGraphs = MultiVerifyCache<DecodeBucket, Arc<MultiVerifyGraph>>;

#[cfg(feature = "v100")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TreeVerifyKey {
    tree_id: u64,
    epoch: u64,
    mla: DecodeBucket,
    head: VerifyHead,
    tap_count: u8,
    taps: [u8; TAP_LAYERS.len()],
    leap_fork: Option<(i8, u8)>,
}

#[cfg(feature = "v100")]
struct TreeVerifyGraphEntry {
    handle: CudaGraphHandle,
    input: Tensor,
    output: Glm5NextStageOut,
    taps: Vec<Tensor>,
    kda_verify: Vec<Option<KdaVerifyBuffers>>,
}

#[cfg(feature = "v100")]
struct TreeVerifyGraph {
    state: Mutex<TreeVerifyGraphEntry>,
}

#[cfg(feature = "v100")]
impl TreeVerifyGraph {
    fn state(&self) -> Result<MutexGuard<'_, TreeVerifyGraphEntry>> {
        self.state.lock().map_err(|_| {
            candle_core::Error::Msg("the GLM5 tree verify graph state is poisoned".into())
        })
    }
}

#[cfg(feature = "v100")]
#[derive(Default)]
struct GlobalTreeVerifyCache {
    graphs: VecDeque<(TreeVerifyKey, Arc<TreeVerifyGraph>)>,
}

#[cfg(feature = "v100")]
impl GlobalTreeVerifyCache {
    fn global() -> &'static Mutex<Self> {
        static CACHE: OnceLock<Mutex<GlobalTreeVerifyCache>> = OnceLock::new();
        CACHE.get_or_init(|| Mutex::new(GlobalTreeVerifyCache::default()))
    }

    fn get_lru(&mut self, key: &TreeVerifyKey) -> Option<Arc<TreeVerifyGraph>> {
        let pos = self.graphs.iter().position(|(k, _)| k == key)?;
        let entry = self.graphs.remove(pos)?;
        let arc = entry.1.clone();
        self.graphs.push_back(entry);
        Some(arc)
    }

    fn has_tree_id(&self, tree_id: u64) -> bool {
        self.graphs.iter().any(|(k, _)| k.tree_id == tree_id)
    }

    fn take_evicted_for_capture(&mut self, key: &TreeVerifyKey) -> Vec<Arc<TreeVerifyGraph>> {
        let mut evicted = Vec::new();
        let mut kept = VecDeque::with_capacity(self.graphs.len());
        while let Some((k, g)) = self.graphs.pop_front() {
            if k == *key {
                kept.push_back((k, g));
            } else {
                evicted.push(g);
            }
        }
        while kept.len() >= MAX_CACHED_TREE_VERIFY_GRAPHS {
            if let Some((_, g)) = kept.pop_front() {
                evicted.push(g);
            }
        }
        self.graphs = kept;
        evicted
    }

    fn insert_lru(&mut self, key: TreeVerifyKey, graph: Arc<TreeVerifyGraph>) {
        if let Some(pos) = self.graphs.iter().position(|(k, _)| *k == key) {
            self.graphs.remove(pos);
        } else if self.graphs.len() >= MAX_CACHED_TREE_VERIFY_GRAPHS {
            self.graphs.pop_front();
        }
        self.graphs.push_back((key, graph));
    }

    fn take_tree_id(&mut self, tree_id: u64) -> Vec<Arc<TreeVerifyGraph>> {
        let mut evicted = Vec::new();
        let mut kept = VecDeque::with_capacity(self.graphs.len());
        while let Some((k, g)) = self.graphs.pop_front() {
            if k.tree_id == tree_id {
                evicted.push(g);
            } else {
                kept.push_back((k, g));
            }
        }
        self.graphs = kept;
        evicted
    }

    fn take_all(&mut self) -> Vec<Arc<TreeVerifyGraph>> {
        self.graphs.drain(..).map(|(_, g)| g).collect()
    }
}

#[cfg(feature = "v100")]
pub(crate) fn evict_all_tree_verify_graphs(device: &candle_core::Device) {
    if let Ok(mut guard) = GlobalTreeVerifyCache::global().lock() {
        let dropped = guard.take_all();
        drop(guard);
        if !dropped.is_empty() {
            drop(dropped);
            crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
        }
    }
}

#[cfg(feature = "v100")]
pub(crate) struct TreeVerifyGraphs {
    tree_id: u64,
    mask_u8: Tensor,
    fork_i32: Tensor,
    warm: VecDeque<TreeVerifyKey>,
}

#[cfg(feature = "v100")]
impl Drop for TreeVerifyGraphs {
    fn drop(&mut self) {
        if let Ok(mut guard) = GlobalTreeVerifyCache::global().lock() {
            let dropped = guard.take_tree_id(self.tree_id);
            drop(guard);
            drop(dropped);
        }
    }
}

#[cfg(feature = "v100")]
impl TreeVerifyGraphs {
    fn new(device: &candle_core::Device) -> Result<Self> {
        static NEXT_TREE_ID: AtomicU64 = AtomicU64::new(1);
        Ok(Self {
            tree_id: NEXT_TREE_ID.fetch_add(1, Ordering::Relaxed),
            mask_u8: Tensor::zeros(TREE_MASK_BYTES, DType::U8, device)?,
            fork_i32: Tensor::zeros(TREE_FORK_WORDS, DType::I32, device)?,
            warm: VecDeque::new(),
        })
    }

    pub(crate) fn has_graph(&self) -> bool {
        GlobalTreeVerifyCache::global()
            .lock()
            .is_ok_and(|g| g.has_tree_id(self.tree_id))
    }

    fn mark_warm(&mut self, key: TreeVerifyKey) -> bool {
        if self.warm.contains(&key) {
            return true;
        }
        if self.warm.len() >= MAX_WARMED_TREE_VERIFY_KEYS {
            self.warm.pop_front();
        }
        self.warm.push_back(key);
        false
    }

    fn upload_meta(
        &self,
        mask_arr: [u16; MAX_TREE_VERIFY_ROWS],
        rows: usize,
        fork: Option<(usize, usize)>,
    ) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::result::memcpy_dtod_async;
        let mut padded_mask = [0u16; MAX_TREE_VERIFY_ROWS];
        let valid_bits: u16 = if rows >= MAX_TREE_VERIFY_ROWS {
            u16::MAX
        } else {
            (1u16 << rows) - 1
        };
        for q in 0..rows {
            padded_mask[q] = mask_arr[q] & valid_bits;
        }
        for (q, slot) in padded_mask.iter_mut().enumerate().skip(rows) {
            *slot = 1u16 << q;
        }
        let mut words = [0i32; TREE_META_WORDS];
        for i in 0..(MAX_TREE_VERIFY_ROWS / 2) {
            let lo = padded_mask[2 * i] as u32;
            let hi = padded_mask[2 * i + 1] as u32;
            words[i] = (lo | (hi << 16)) as i32;
        }
        let (fp_word, bs_word) = match fork {
            Some((fp, bs)) => (fp as i32, bs as i32),
            None => (-1, MAX_TREE_VERIFY_ROWS as i32),
        };
        words[TREE_META_WORDS - 2] = fp_word;
        words[TREE_META_WORDS - 1] = bs_word;
        let dev = self.mask_u8.device();
        let upload = Tensor::from_slice(&words, TREE_META_WORDS, dev)?;
        let src = crate::cuda::qwen4_exp::dev_ptr(&upload)?;
        let stream = dev.as_cuda_device()?.cuda_stream().cu_stream();
        // Safety: `upload` holds 40 bytes on `stream` and outlives both async DtoD copies.
        unsafe {
            memcpy_dtod_async(
                crate::cuda::qwen4_exp::dev_ptr(&self.mask_u8)?,
                src,
                TREE_MASK_BYTES,
                stream,
            )
            .map_err(candle_core::Error::wrap)?;
            memcpy_dtod_async(
                crate::cuda::qwen4_exp::dev_ptr(&self.fork_i32)?,
                src + TREE_MASK_BYTES as u64,
                TREE_FORK_BYTES,
                stream,
            )
            .map_err(candle_core::Error::wrap)?;
        }
        Ok(())
    }
}

#[cfg(feature = "v100")]
fn tree_mla_bucket(seqlen: usize) -> DecodeBucket {
    use crate::v100::glm5_mla::{KPOOL, TOPK_POOLS};
    let pools = seqlen / KPOOL;
    if pools > TOPK_POOLS {
        DecodeBucket::Sparse {
            stride: pools.next_power_of_two(),
        }
    } else {
        DecodeBucket::Dense
    }
}

#[cfg(feature = "v100")]
fn slice_tree_stage_out(out: &Glm5NextStageOut, rows: usize) -> Result<Glm5NextStageOut> {
    if rows == MAX_TREE_VERIFY_ROWS {
        return Ok(out.clone());
    }
    Ok(match out {
        Glm5NextStageOut::Streams(s) => {
            Glm5NextStageOut::Streams(s.narrow(1, 0, rows)?.contiguous()?)
        }
        Glm5NextStageOut::Logits(l) => Glm5NextStageOut::Logits(l.narrow(1, 0, rows)?),
        Glm5NextStageOut::Tokens(t) => Glm5NextStageOut::Tokens(super::stage::Glm5NextTokens::new(
            t.tensor().narrow(0, 0, rows)?,
            None,
        )),
    })
}

#[cfg(feature = "v100")]
fn slice_tree_taps(taps: &[Tensor], rows: usize) -> Result<Vec<Tensor>> {
    if rows == MAX_TREE_VERIFY_ROWS {
        return Ok(taps.to_vec());
    }
    taps.iter().map(|t| t.narrow(0, 0, rows)).collect()
}

#[cfg(feature = "v100")]
pub struct MultiVerifyGraphArgs<'a, 'c, 'v> {
    pub input: Glm5NextStageIn<'a>,
    pub slices: &'a [MultiSlotSlice],
    pub caches: &'a mut [&'c mut Glm5NextCache],
    pub verify_graphs: &'a mut [&'v mut Glm5NextVerifyGraphs],
    pub taps_of: &'a [usize],
    pub head: VerifyHead,
}

#[cfg(feature = "v100")]
pub struct MultiSparseVerifyArgs<'a, 'b> {
    pub input: Glm5NextStageIn<'a>,
    pub slices: &'a [MultiSlotSlice],
    pub caches: &'a mut [&'b mut Glm5NextCache],
    pub verify_graphs: &'a mut [&'b mut Glm5NextVerifyGraphs],
    pub taps_of: &'a [usize],
    pub graph: bool,
}

impl Glm5NextModel {
    fn check_multi_verify_slices(
        &self,
        slices: &[MultiSlotSlice],
        caches: &[&mut Glm5NextCache],
    ) -> Result<usize> {
        if slices.is_empty() || slices.len() != caches.len() || slices.len() > MAX_MULTI_SPEC_SLOTS
        {
            candle_core::bail!(
                "multi-slot verify expects 1..={MAX_MULTI_SPEC_SLOTS} matched slices and caches, got {} and {}",
                slices.len(),
                caches.len()
            );
        }
        let mut expected_off = 0usize;
        for slice in slices {
            if slice.offset != expected_off || !(1..=MAX_VERIFY_ROWS).contains(&slice.rows) {
                candle_core::bail!("invalid multi-slot slice {slice:?} at offset {expected_off}");
            }
            expected_off += slice.rows;
        }
        if expected_off > MAX_MULTI_VERIFY_ROWS {
            candle_core::bail!(
                "multi-slot verify expects at most {MAX_MULTI_VERIFY_ROWS} total rows, got {expected_off}"
            );
        }
        for cache in caches.iter() {
            if cache.layers.len() != self.layers.len() {
                candle_core::bail!(
                    "Glm5NextCache layer count {} does not match model layer count {}",
                    cache.layers.len(),
                    self.layers.len()
                );
            }
        }
        Ok(expected_off)
    }

    fn run_multi_verify_streams(
        &self,
        input: Glm5NextStageIn<'_>,
        slices: &[MultiSlotSlice],
        caches: &mut [&mut Glm5NextCache],
        taps_of: &[usize],
        expected_off: usize,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let mut streams = self.stage_streams(input)?;
        if streams.dim(0)? != 1 || streams.dim(1)? != expected_off {
            candle_core::bail!(
                "multi-slot verify streams {:?} do not match [1, {expected_off}, ..]",
                streams.dims()
            );
        }
        let mut taps = vec![None; taps_of.len()];
        self.prefetch_next_mla_layer_mut(None, caches)?;
        let mut entry = self.layers[0].enter(&streams, self.act_dtype)?;
        for (i, layer) in self.layers.iter().enumerate() {
            #[cfg(feature = "v100")]
            let allow_partial = layer.can_fuse_mhc_ar(&streams, self.act_dtype);
            #[cfg(not(feature = "v100"))]
            let allow_partial = false;
            let (attn_out, is_partial) = match &layer.attn {
                Glm5NextAttnBlock::Kda(kda) => {
                    forward_kda_multi_verify(kda, &entry.x, slices, caches, i, allow_partial)?
                }
                Glm5NextAttnBlock::Mla(mla) => {
                    let res =
                        forward_mla_multi_verify(mla, &entry.x, slices, caches, i, allow_partial)?;
                    // Overlap the next MLA layer's cold pool DMA with this layer's MoE and 3 KDA+MoE layers.
                    self.prefetch_next_mla_layer_mut(Some(i), caches)?;
                    res
                }
            };
            let next = self.layers.get(i + 1);
            let (out, next_entry) = finish_layer_after_attn(
                LayerAfterAttnCtx {
                    layer,
                    streams: &streams,
                    attn_out: &attn_out,
                    is_partial,
                    act_dtype: self.act_dtype,
                    next,
                },
                entry,
            )?;
            let global = self.spec.layers.start + i;
            for (slot, &l) in taps.iter_mut().zip(taps_of) {
                if l == global {
                    *slot = Some(tap_mean_rows(&out)?);
                }
            }
            streams = out;
            match next_entry {
                Some(e) => entry = e,
                None => break,
            }
        }
        let taps = taps
            .into_iter()
            .map(|t| t.ok_or_else(|| candle_core::Error::Msg("a tap layer did not run".into())))
            .collect::<Result<Vec<_>>>()?;
        Ok((streams, taps))
    }

    fn run_multi_verify_inner(
        &self,
        input: Glm5NextStageIn<'_>,
        slices: &[MultiSlotSlice],
        caches: &mut [&mut Glm5NextCache],
        taps_of: &[usize],
        head: VerifyHead,
        expected_off: usize,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        let (streams, taps) =
            self.run_multi_verify_streams(input, slices, caches, taps_of, expected_off)?;
        let stage_out = self.verify_stage_out(streams, head)?;
        Ok((stage_out, taps))
    }

    pub(crate) fn sparse_topk_from_streams(&self, streams: &Tensor) -> Result<SparseTopKVerifyOut> {
        let _head = match &self.island_draft_head {
            Some(h) => h,
            None => self.head()?,
        };
        let (b, s, n, d) = streams.dims4()?;
        let rows = b * s;
        #[cfg(feature = "v100")]
        if crate::v100::enabled()
            && self.device.is_cuda()
            && self.act_dtype == DType::F16
            && rows <= crate::v100::glm5_drafter_select::MAX_SPARSE_TOPK_ROWS
            && crate::v100::glm5_embed::supports_head_norm(d)
        {
            let head = _head;
            let flat_hidden = crate::v100::glm5_embed::head_norm(
                &streams.reshape((rows, n, d))?,
                &head.norm_weight,
                self.cfg.rms_norm_eps,
            )?;
            let local = head.lm_head.forward(&flat_hidden)?.contiguous()?;
            if head.world == 1 {
                let packed = crate::v100::glm5_drafter_select::shard_topk128_pack(
                    &local,
                    head.vocab_base,
                    0,
                    1,
                )?;
                let (top_vals, top_ids) =
                    crate::v100::glm5_drafter_select::shard_topk128_merge(&packed, 1, rows)?;
                return Ok(SparseTopKVerifyOut { top_vals, top_ids });
            }
            if let Some(reduce) = head.topk_reduce.as_ref() {
                let packed = crate::v100::glm5_drafter_select::shard_topk128_pack(
                    &local,
                    head.vocab_base,
                    head.rank,
                    head.world,
                )?;
                let summed = reduce_sparse_topk_packed(reduce, &packed, head.world, rows)?;
                let (top_vals, top_ids) = crate::v100::glm5_drafter_select::shard_topk128_merge(
                    &summed, head.world, rows,
                )?;
                return Ok(SparseTopKVerifyOut { top_vals, top_ids });
            }
        }
        let _ = (n, d);
        let logits = self.project_logits(streams)?;
        let vocab = logits.dim(D::Minus1)?;
        topk128_host(&logits.reshape((rows, vocab))?.to_dtype(DType::F32)?)
    }

    pub fn forward_stage_multi_verify(
        &self,
        input: Glm5NextStageIn<'_>,
        slices: &[MultiSlotSlice],
        caches: &mut [&mut Glm5NextCache],
        taps_of: &[usize],
        head: VerifyHead,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        let expected_off = self.check_multi_verify_slices(slices, caches)?;
        for cache in caches.iter_mut() {
            cache.wait_pending_restore_events(self.device())?;
            cache.sync_past()?;
        }
        self.run_multi_verify_inner(input, slices, caches, taps_of, head, expected_off)
    }

    #[cfg(feature = "v100")]
    fn run_multi_verify_mode(
        &self,
        input: Glm5NextStageIn<'_>,
        slices: &[MultiSlotSlice],
        caches: &mut [&mut Glm5NextCache],
        taps_of: &[usize],
        mode: MultiHeadMode,
        expected_off: usize,
    ) -> Result<(MultiVerifyOut, Vec<Tensor>)> {
        let (streams, taps) =
            self.run_multi_verify_streams(input, slices, caches, taps_of, expected_off)?;
        let out = match mode {
            MultiHeadMode::Stage(head) => {
                MultiVerifyOut::Stage(self.verify_stage_out(streams, head)?)
            }
            MultiHeadMode::SparseTopK => {
                MultiVerifyOut::Sparse(self.sparse_topk_from_streams(&streams)?)
            }
        };
        Ok((out, taps))
    }

    #[cfg(feature = "v100")]
    fn multi_verify_input(&self, input: Glm5NextStageIn<'_>, total_rows: usize) -> Result<Tensor> {
        let t = match (input, self.spec.embed) {
            (Glm5NextStageIn::Ids(ids), true) => token_rows(ids)?.contiguous()?,
            (Glm5NextStageIn::Streams(streams), false) => {
                streams.to_dtype(STREAM_DTYPE)?.contiguous()?
            }
            _ => return Err(self.input_mismatch()),
        };
        if t.dim(0)? != 1
            || t.dim(1)? != total_rows
            || !(1..=MAX_MULTI_VERIFY_ROWS).contains(&total_rows)
        {
            candle_core::bail!(
                "multi-slot verify graph expects [1, {total_rows}] input within 1..={MAX_MULTI_VERIFY_ROWS}, got {:?}",
                t.dims()
            );
        }
        Ok(t)
    }

    #[cfg(feature = "v100")]
    fn multi_verify_in<'a>(&self, input: &'a Tensor) -> Glm5NextStageIn<'a> {
        if self.spec.embed {
            Glm5NextStageIn::Ids(input)
        } else {
            Glm5NextStageIn::Streams(input)
        }
    }

    #[cfg(feature = "v100")]
    fn multi_greedy_publishes(&self, total_rows: usize, head: VerifyHead) -> bool {
        self.head.is_some()
            && head == VerifyHead::Greedy
            && self.device.is_cuda()
            && self.act_dtype == DType::F16
            && total_rows <= crate::v100::glm5_embed::HostTokenCell::max_rows()
    }

    #[cfg(feature = "v100")]
    fn multi_mode_publishes(&self, total_rows: usize, mode: MultiHeadMode) -> bool {
        match mode {
            MultiHeadMode::Stage(head) => self.multi_greedy_publishes(total_rows, head),
            MultiHeadMode::SparseTopK => false,
        }
    }
}

#[cfg(feature = "v100")]
struct MultiVerifyModeArgs<'a, 'c, 'v> {
    input: Glm5NextStageIn<'a>,
    slices: &'a [MultiSlotSlice],
    caches: &'a mut [&'c mut Glm5NextCache],
    verify_graphs: &'a mut [&'v mut Glm5NextVerifyGraphs],
    taps_of: &'a [usize],
    mode: MultiHeadMode,
    graph: bool,
}

impl Glm5NextModel {
    #[cfg(feature = "v100")]
    fn run_multi_verify_graph_mode(
        &self,
        args: MultiVerifyModeArgs<'_, '_, '_>,
    ) -> Result<(MultiVerifyOut, Vec<Tensor>)> {
        let MultiVerifyModeArgs {
            input,
            slices,
            caches,
            verify_graphs,
            taps_of,
            mode,
            graph,
        } = args;
        if caches.len() != verify_graphs.len() {
            candle_core::bail!(
                "multi-slot verify graph got {} caches and {} verify_graphs",
                caches.len(),
                verify_graphs.len()
            );
        }
        let total_rows = self.check_multi_verify_slices(slices, caches)?;
        if !graph || !self.supports_ragged_decode() || taps_of.len() > TAP_LAYERS.len() {
            for (cache, vg) in caches.iter_mut().zip(verify_graphs.iter_mut()) {
                self.sync_verify_past(&**cache, &**vg)?;
                cache.wait_pending_restore_events(self.device())?;
                cache.sync_past()?;
            }
            return self.run_multi_verify_mode(input, slices, caches, taps_of, mode, total_rows);
        }

        let input = self.multi_verify_input(input, total_rows)?;
        for (slice, cache) in slices.iter().zip(caches.iter_mut()) {
            let cache: &mut Glm5NextCache = &mut **cache;
            cache.wait_pending_restore_events(self.device())?;
            for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
                layer.prepare_verify_graph_cache(layer_cache, self.device())?;
                if let Glm5NextLayerCache::Mla(mla) = layer_cache {
                    let _ = mla.latent_store(1, slice.rows, self.device())?;
                }
            }
        }
        // Check cold blocks/sharded kpool after all slots prepare because elastic reclaim can evict an earlier slot.
        if caches.iter().any(|c| c.uses_batched_cold_mla()) {
            for (cache, vg) in caches.iter_mut().zip(verify_graphs.iter_mut()) {
                self.sync_verify_past(&**cache, &**vg)?;
                cache.wait_pending_restore_events(self.device())?;
                cache.sync_past()?;
            }
            return self.run_multi_verify_mode(
                self.multi_verify_in(&input),
                slices,
                caches,
                taps_of,
                mode,
                total_rows,
            );
        }
        for (cache, vg) in caches.iter_mut().zip(verify_graphs.iter_mut()) {
            let cache: &mut Glm5NextCache = &mut **cache;
            let vg: &mut Glm5NextVerifyGraphs = &mut **vg;
            self.bind_verify_past(cache, vg)?;
            self.sync_verify_past(cache, vg)?;
            cache.wait_pending_restore_events(self.device())?;
            cache.sync_past()?;
        }

        let mut taps_arr = [0u8; TAP_LAYERS.len()];
        for (dst, &layer_idx) in taps_arr.iter_mut().zip(taps_of.iter()) {
            *dst = u8::try_from(layer_idx).map_err(candle_core::Error::wrap)?;
        }
        let mut slot_keys = [None; MAX_MULTI_SPEC_SLOTS];
        let mut max_mla = DecodeBucket::Dense;
        for (idx, (slice, cache)) in slices.iter().zip(caches.iter()).enumerate() {
            max_mla = merge_verify_bucket(max_mla, verify_graph_bucket(slice.rows, cache.seqlen));
            slot_keys[idx] = Some(MultiVerifySlotKey {
                epoch: cache.cache_epoch(),
                rows: slice.rows as u8,
            });
        }
        let key = MultiVerifyKey {
            n_slots: slices.len() as u8,
            head: mode,
            tap_count: taps_of.len() as u8,
            taps: taps_arr,
            mla: max_mla,
            slots: slot_keys,
        };

        let existing = self
            .multi_verify_graphs
            .lock()
            .map_err(|_| {
                candle_core::Error::Msg("the GLM5 multi-verify graph map is poisoned".into())
            })?
            .get_lru(&key);
        if let Some(graph_arc) = existing {
            let state = graph_arc.state()?;
            overwrite_verify_buf(&state.input, &input)?;
            if state.greedy_publish {
                self.arm_token_cell();
            }
            state.handle.launch()?;
            for (idx, (slice, cache)) in slices.iter().zip(caches.iter_mut()).enumerate() {
                cache.restore_replayed_verify(slice.rows, &state.kda_verify[idx]);
            }
            return Ok((state.output.clone(), state.taps.clone()));
        }

        let cooling = self
            .multi_verify_graphs
            .lock()
            .map_err(|_| {
                candle_core::Error::Msg("the GLM5 multi-verify graph map is poisoned".into())
            })?
            .tick_cooldown();
        if cooling {
            return self.run_multi_verify_mode(
                self.multi_verify_in(&input),
                slices,
                caches,
                taps_of,
                mode,
                total_rows,
            );
        }

        evict_all_tree_verify_graphs(self.device());
        self.clear_ragged_decode_graphs();
        let mut cleared_single = false;
        for (cache, vg) in caches.iter_mut().zip(verify_graphs.iter_mut()) {
            if cache.graphs.has_graph() || vg.has_graph() {
                cleared_single = true;
            }
            cache.graphs.clear();
            vg.graphs = std::array::from_fn(|_| None);
            vg.sparse_graphs = std::array::from_fn(|_| None);
            vg.tree = None;
        }
        let (warmed, evicted) = {
            let mut guard = self.multi_verify_graphs.lock().map_err(|_| {
                candle_core::Error::Msg("the GLM5 multi-verify graph map is poisoned".into())
            })?;
            let w = guard.mark_warm(key);
            let ev = if w {
                guard.take_evicted_for_capture(&key)
            } else {
                Vec::new()
            };
            (w, ev)
        };
        if !evicted.is_empty() || cleared_single {
            drop(evicted);
            crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);
        }

        if !warmed {
            let _htod = self
                .device()
                .as_cuda_device()?
                .enable_cuda_graph_htod_cache();
            return self.run_multi_verify_mode(
                self.multi_verify_in(&input),
                slices,
                caches,
                taps_of,
                mode,
                total_rows,
            );
        }

        match self.capture_multi_verify(
            compact_copy(&input)?,
            slices,
            caches,
            taps_of,
            mode,
            total_rows,
        ) {
            Ok(captured) => {
                let graph_arc = Arc::new(captured);
                self.multi_verify_graphs
                    .lock()
                    .map_err(|_| {
                        candle_core::Error::Msg(
                            "the GLM5 multi-verify graph map is poisoned".into(),
                        )
                    })?
                    .insert_lru(key, graph_arc.clone());
                let state = graph_arc.state()?;
                Ok((state.output.clone(), state.taps.clone()))
            }
            Err(err)
                if !crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&format!("{err:?}")) =>
            {
                if let Ok(cuda) = self.device().as_cuda_device() {
                    let _ = cuda.cuda_stream().context().check_err();
                }
                for (cache, vg) in caches.iter_mut().zip(verify_graphs.iter_mut()) {
                    cache.graphs.clear();
                    vg.clear();
                }
                self.clear_multi_verify_graphs();
                if let Ok(mut guard) = self.multi_verify_graphs.lock() {
                    guard.note_capture_oom();
                }
                crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);
                for (cache, vg) in caches.iter_mut().zip(verify_graphs.iter_mut()) {
                    self.sync_verify_past(cache, vg)?;
                    cache.wait_pending_restore_events(self.device())?;
                    cache.sync_past()?;
                }
                tracing::warn!(
                    "GLM5 multi-verify CUDA graph capture skipped under memory pressure ({err}); running eagerly"
                );
                self.run_multi_verify_mode(
                    self.multi_verify_in(&input),
                    slices,
                    caches,
                    taps_of,
                    mode,
                    total_rows,
                )
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "v100")]
    pub fn forward_stage_multi_verify_graph(
        &self,
        args: MultiVerifyGraphArgs<'_, '_, '_>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        let MultiVerifyGraphArgs {
            input,
            slices,
            caches,
            verify_graphs,
            taps_of,
            head,
        } = args;
        let (out, taps) = self.run_multi_verify_graph_mode(MultiVerifyModeArgs {
            input,
            slices,
            caches,
            verify_graphs,
            taps_of,
            mode: MultiHeadMode::Stage(head),
            graph: true,
        })?;
        let MultiVerifyOut::Stage(stage_out) = out else {
            unreachable!();
        };
        Ok((stage_out, taps))
    }

    #[cfg(feature = "v100")]
    pub fn forward_stage_multi_verify_sparse_topk(
        &self,
        args: MultiSparseVerifyArgs<'_, '_>,
    ) -> Result<(SparseTopKVerifyOut, Vec<Tensor>)> {
        let MultiSparseVerifyArgs {
            input,
            slices,
            caches,
            verify_graphs,
            taps_of,
            graph,
        } = args;
        let (out, taps) = self.run_multi_verify_graph_mode(MultiVerifyModeArgs {
            input,
            slices,
            caches,
            verify_graphs,
            taps_of,
            mode: MultiHeadMode::SparseTopK,
            graph,
        })?;
        let MultiVerifyOut::Sparse(sparse_out) = out else {
            unreachable!();
        };
        Ok((sparse_out, taps))
    }

    #[cfg(feature = "v100")]
    pub fn forward_stage_verify_sparse_topk(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        verify_graphs: &mut Glm5NextVerifyGraphs,
        taps_of: &[usize],
        graph: bool,
    ) -> Result<(SparseTopKVerifyOut, Vec<Tensor>)> {
        use super::spec::{SparseVerifyGraph, VerifyKey};
        verify_graphs.set_taps(taps_of);
        let input_t = self.multi_verify_input(
            input,
            match input {
                Glm5NextStageIn::Ids(ids) => token_rows(ids)?.dim(1)?,
                Glm5NextStageIn::Streams(s) | Glm5NextStageIn::Embeds(s) => s.dim(1)?,
            },
        )?;
        let rows = input_t.dim(1)?;
        if !(1..=MAX_VERIFY_ROWS).contains(&rows) {
            candle_core::bail!(
                "single-slot sparse verify takes 1..={MAX_VERIFY_ROWS} rows, got {rows}"
            );
        }
        let single_slice = [MultiSlotSlice { offset: 0, rows }];
        if !graph || !self.supports_ragged_decode() {
            self.sync_verify_past(cache, verify_graphs)?;
            cache.wait_pending_restore_events(self.device())?;
            cache.sync_past()?;
            let (streams, taps) = self.run_multi_verify_streams(
                self.multi_verify_in(&input_t),
                &single_slice,
                &mut [cache],
                taps_of,
                rows,
            )?;
            verify_graphs.taps = taps.clone();
            return Ok((self.sparse_topk_from_streams(&streams)?, taps));
        }

        cache.wait_pending_restore_events(self.device())?;
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.prepare_verify_graph_cache(layer_cache, self.device())?;
            if let Glm5NextLayerCache::Mla(mla) = layer_cache {
                let _ = mla.latent_store(1, rows, self.device())?;
            }
        }
        if cache.uses_batched_cold_mla() {
            self.sync_verify_past(cache, verify_graphs)?;
            cache.wait_pending_restore_events(self.device())?;
            cache.sync_past()?;
            let (streams, taps) = self.run_multi_verify_streams(
                self.multi_verify_in(&input_t),
                &single_slice,
                &mut [cache],
                taps_of,
                rows,
            )?;
            verify_graphs.taps = taps.clone();
            return Ok((self.sparse_topk_from_streams(&streams)?, taps));
        }
        self.bind_verify_past(cache, verify_graphs)?;
        self.sync_verify_past(cache, verify_graphs)?;
        cache.wait_pending_restore_events(self.device())?;
        cache.sync_past()?;
        let key = VerifyKey {
            rows,
            mla: verify_graph_bucket(rows, cache.seqlen),
        };
        if let Some(g) = verify_graphs.sparse_graphs[rows]
            .as_ref()
            .filter(|g| g.key == key)
        {
            overwrite_verify_buf(&g.input, &input_t)?;
            g.handle.launch()?;
            cache.restore_replayed_verify(rows, &g.kda_verify);
            verify_graphs.taps = g.taps.clone();
            return Ok((g.output.clone(), g.taps.clone()));
        }
        verify_graphs.sparse_graphs[rows] = None;
        verify_graphs.graphs[rows] = None;
        verify_graphs.tree = None;
        if verify_graphs.cooldown.tick() {
            let (streams, taps) = self.run_multi_verify_streams(
                self.multi_verify_in(&input_t),
                &single_slice,
                &mut [cache],
                taps_of,
                rows,
            )?;
            verify_graphs.taps = taps.clone();
            return Ok((self.sparse_topk_from_streams(&streams)?, taps));
        }
        if verify_graphs.sparse_warm[rows] != Some(key) {
            verify_graphs.sparse_warm[rows] = Some(key);
            let _htod = self
                .device()
                .as_cuda_device()?
                .enable_cuda_graph_htod_cache();
            let (streams, taps) = self.run_multi_verify_streams(
                self.multi_verify_in(&input_t),
                &single_slice,
                &mut [cache],
                taps_of,
                rows,
            )?;
            verify_graphs.taps = taps.clone();
            return Ok((self.sparse_topk_from_streams(&streams)?, taps));
        }

        evict_all_tree_verify_graphs(self.device());
        evict_all_batched_drafter_graphs(self.device());
        self.clear_ragged_decode_graphs();
        self.clear_multi_verify_graphs();
        cache.graphs.clear();

        match self.capture_sparse_verify(key, compact_copy(&input_t)?, cache, taps_of, rows) {
            Ok(captured) => {
                let SparseVerifyGraph {
                    ref output,
                    ref taps,
                    ..
                } = captured;
                let res = (output.clone(), taps.clone());
                verify_graphs.taps = taps.clone();
                verify_graphs.sparse_graphs[rows] = Some(captured);
                verify_graphs.cooldown.reset();
                Ok(res)
            }
            Err(err)
                if !crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&format!("{err:?}")) =>
            {
                if let Ok(cuda) = self.device().as_cuda_device() {
                    let _ = cuda.cuda_stream().context().check_err();
                }
                verify_graphs.clear();
                verify_graphs.cooldown.note_oom();
                self.clear_multi_verify_graphs();
                crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);
                self.sync_verify_past(cache, verify_graphs)?;
                cache.wait_pending_restore_events(self.device())?;
                cache.sync_past()?;
                tracing::warn!(
                    "GLM5 sparse verify CUDA graph capture skipped under memory pressure ({err}); running eagerly"
                );
                let (streams, taps) = self.run_multi_verify_streams(
                    self.multi_verify_in(&input_t),
                    &single_slice,
                    &mut [cache],
                    taps_of,
                    rows,
                )?;
                verify_graphs.taps = taps.clone();
                Ok((self.sparse_topk_from_streams(&streams)?, taps))
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "v100")]
    fn capture_sparse_verify(
        &self,
        key: super::spec::VerifyKey,
        input: Tensor,
        cache: &mut Glm5NextCache,
        taps_of: &[usize],
        rows: usize,
    ) -> Result<super::spec::SparseVerifyGraph> {
        let device = self.device();
        let cuda = device.as_cuda_device()?;
        device.synchronize()?;
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
        let stream = cuda.cuda_stream();
        let _pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        let _htod = cuda.enable_cuda_graph_htod_cache();
        if let Err(err) = stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            restore_event_tracking_after_capture(&stream, restore);
            return Err(candle_core::Error::wrap(err));
        }
        let single_slice = [MultiSlotSlice { offset: 0, rows }];
        let captured = self
            .run_multi_verify_streams(
                self.multi_verify_in(&input),
                &single_slice,
                &mut [cache],
                taps_of,
                rows,
            )
            .and_then(|(streams, taps)| Ok((self.sparse_topk_from_streams(&streams)?, taps)));
        let handle = if captured.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let (output, taps) = captured?;
        let kda_verify = cache.snapshot_kda_verify();
        let handle = handle?.ok_or_else(|| {
            candle_core::Error::Msg("the GLM5 sparse verify capture produced no graph".into())
        })?;
        drop(scope);
        handle.upload()?;
        handle.launch()?;
        Ok(super::spec::SparseVerifyGraph {
            key,
            handle,
            input,
            output,
            taps,
            kda_verify,
        })
    }

    #[cfg(feature = "v100")]
    fn clear_multi_verify_graphs_only(&self) {
        if let Ok(mut guard) = self.multi_verify_graphs.lock() {
            let dropped = guard.take_all();
            drop(guard);
            drop(dropped);
        }
    }

    pub fn clear_multi_verify_graphs(&self) {
        #[cfg(feature = "v100")]
        {
            evict_all_tree_verify_graphs(self.device());
            evict_all_batched_drafter_graphs(self.device());
            self.clear_multi_verify_graphs_only();
            crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);
        }
    }

    pub fn reset_graph_capture_cooldown(&self) {
        #[cfg(feature = "v100")]
        {
            if let Ok(mut guard) = self.multi_verify_graphs.lock() {
                guard.reset_cooldown();
            }
            if let Ok(mut guard) = self.ragged_graphs.lock() {
                guard.cooldown.reset();
            }
        }
    }

    pub fn cache_supports_discardable_verify(&self, cache: &Glm5NextCache) -> bool {
        #[cfg(feature = "v100")]
        {
            use crate::v100::glm5_kda_verify::KdaVerifyMode;
            if !self.device.is_cuda()
                || !crate::v100::enabled()
                || self.act_dtype != DType::F16
                || !super::mla::latent_kernels_fit(&self.cfg, self.tp.local_attention_heads)
                || cache.uses_batched_cold_mla()
                || cache.layers.len() != self.layers.len()
            {
                return false;
            }
            return self
                .layers
                .iter()
                .zip(cache.layers.iter())
                .all(|(layer, lc)| match (&layer.attn, lc) {
                    (Glm5NextAttnBlock::Mla(_), Glm5NextLayerCache::Mla(m)) => {
                        m.supports_direct_latent_verify()
                    }
                    (Glm5NextAttnBlock::Kda(kda), Glm5NextLayerCache::Kda(c)) => {
                        let default_mode = if kda.state_codec
                            == super::tuning::KdaStateCodec::Leapquant
                            && kda.local_heads > 0
                        {
                            KdaVerifyMode::LeapQuant
                        } else {
                            KdaVerifyMode::default_for(kda.step)
                        };
                        c.verify_mode().unwrap_or(default_mode) != KdaVerifyMode::Sequential
                    }
                    _ => false,
                });
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = cache;
            false
        }
    }

    pub fn commit_multi_verified(
        &self,
        caches: &mut [&mut Glm5NextCache],
        accepted_rows: &[usize],
    ) -> Result<()> {
        if caches.len() != accepted_rows.len() {
            candle_core::bail!(
                "commit_multi_verified got {} caches and {} counts",
                caches.len(),
                accepted_rows.len()
            );
        }
        for &acc in accepted_rows {
            if !(1..=MAX_VERIFY_ROWS).contains(&acc) {
                candle_core::bail!(
                    "a multi-slot verify pass keeps 1..={MAX_VERIFY_ROWS} rows, not {acc}"
                );
            }
        }
        #[cfg(feature = "v100")]
        if self.device.is_cuda() && !caches.is_empty() {
            return super::model::verify::commit_verified_caches_v100(
                caches,
                accepted_rows,
                &self.device,
            );
        }
        for (cache, &acc) in caches.iter_mut().zip(accepted_rows.iter()) {
            cache.commit_verified(acc)?;
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    fn capture_multi_verify(
        &self,
        input: Tensor,
        slices: &[MultiSlotSlice],
        caches: &mut [&mut Glm5NextCache],
        taps_of: &[usize],
        mode: MultiHeadMode,
        total_rows: usize,
    ) -> Result<MultiVerifyGraph> {
        let device = self.device();
        let cuda = device.as_cuda_device()?;
        device.synchronize()?;
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
        let stream = cuda.cuda_stream();
        let _pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        let _htod = cuda.enable_cuda_graph_htod_cache();
        if let Err(err) = stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            restore_event_tracking_after_capture(&stream, restore);
            return Err(candle_core::Error::wrap(err));
        }
        let captured = self.run_multi_verify_mode(
            self.multi_verify_in(&input),
            slices,
            caches,
            taps_of,
            mode,
            total_rows,
        );
        let handle = if captured.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let (output, taps) = captured?;
        let kda_verify: Vec<Vec<Option<KdaVerifyBuffers>>> =
            caches.iter().map(|c| c.snapshot_kda_verify()).collect();
        let handle = handle?.ok_or_else(|| {
            candle_core::Error::Msg("the GLM5 multi-verify capture produced no graph".into())
        })?;
        drop(scope);
        handle.upload()?;
        let greedy_publish = self.multi_mode_publishes(total_rows, mode);
        if greedy_publish {
            self.arm_token_cell();
        }
        handle.launch()?;
        Ok(MultiVerifyGraph {
            state: Mutex::new(MultiVerifyGraphState {
                handle,
                input,
                output,
                taps,
                kda_verify,
                greedy_publish,
            }),
        })
    }
}

struct TreeLayersCtx<'a> {
    fork: Option<(usize, usize)>,
    fork_dev: Option<&'a Tensor>,
    mask_slice: &'a [u16],
    tree_mask_u8: Option<&'a Tensor>,
    taps_of: &'a [usize],
}

impl Glm5NextModel {
    fn run_tree_verify_layers(
        &self,
        mut streams: Tensor,
        cache: &mut Glm5NextCache,
        ctx: TreeLayersCtx<'_>,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let TreeLayersCtx {
            fork,
            fork_dev,
            mask_slice,
            tree_mask_u8,
            taps_of,
        } = ctx;
        let mut taps = vec![None; taps_of.len()];
        let mut entry = self.layers[0].enter(&streams, self.act_dtype)?;
        for (i, (layer, layer_cache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate()
        {
            #[cfg(feature = "v100")]
            let allow_partial = layer.can_fuse_mhc_ar(&streams, self.act_dtype);
            #[cfg(not(feature = "v100"))]
            let allow_partial = false;
            let (attn_out, is_partial) = match (&layer.attn, layer_cache) {
                (Glm5NextAttnBlock::Kda(kda), Glm5NextLayerCache::Kda(c)) => {
                    forward_kda_tree_verify(kda, &entry.x, c, fork, fork_dev, allow_partial)?
                }
                (Glm5NextAttnBlock::Mla(mla), Glm5NextLayerCache::Mla(c)) => {
                    forward_mla_tree_verify(
                        mla,
                        &entry.x,
                        c,
                        mask_slice,
                        tree_mask_u8,
                        allow_partial,
                    )?
                }
                _ => candle_core::bail!("mismatched GLM5-Next layer and cache variant"),
            };
            let next = self.layers.get(i + 1);
            let (out, next_entry) = finish_layer_after_attn(
                LayerAfterAttnCtx {
                    layer,
                    streams: &streams,
                    attn_out: &attn_out,
                    is_partial,
                    act_dtype: self.act_dtype,
                    next,
                },
                entry,
            )?;
            let global = self.spec.layers.start + i;
            for (slot, &l) in taps.iter_mut().zip(taps_of) {
                if l == global {
                    *slot = Some(tap_mean_rows(&out)?);
                }
            }
            streams = out;
            match next_entry {
                Some(e) => entry = e,
                None => break,
            }
        }
        let taps = taps
            .into_iter()
            .map(|t| t.ok_or_else(|| candle_core::Error::Msg("a tap layer did not run".into())))
            .collect::<Result<Vec<_>>>()?;
        Ok((streams, taps))
    }

    pub fn forward_stage_tree_verify(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        plan: &SpecTreePlan,
        taps_of: &[usize],
        head: VerifyHead,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        let rows = plan.total_rows();
        if !(1..=MAX_TREE_VERIFY_ROWS).contains(&rows) {
            candle_core::bail!("tree verify takes 1..={MAX_TREE_VERIFY_ROWS} rows, got {rows}");
        }
        if cache.layers.len() != self.layers.len() {
            candle_core::bail!(
                "Glm5NextCache layer count {} does not match model layer count {}",
                cache.layers.len(),
                self.layers.len()
            );
        }
        cache.wait_pending_restore_events(self.device())?;
        cache.sync_past()?;
        let streams = self.stage_streams(input)?;
        if streams.dim(0)? != 1 || streams.dim(1)? != rows {
            candle_core::bail!(
                "tree verify streams {:?} do not match [1, {rows}, ..]",
                streams.dims()
            );
        }
        let fork = plan
            .fork_parent
            .filter(|_| !plan.secondary.is_empty())
            .map(|fp| (fp, plan.branch_start()));
        let mask_arr = plan.tree_mask();
        let mask_slice = &mask_arr[..rows];
        let tree_mask_u8 = if self.device.is_cuda() {
            let bytes: Vec<u8> = mask_slice.iter().flat_map(|m| m.to_le_bytes()).collect();
            Some(Tensor::from_vec(bytes, rows * 2, &self.device)?)
        } else {
            None
        };
        let (streams, taps) = self.run_tree_verify_layers(
            streams,
            cache,
            TreeLayersCtx {
                fork,
                fork_dev: None,
                mask_slice,
                tree_mask_u8: tree_mask_u8.as_ref(),
                taps_of,
            },
        )?;
        let stage_out = self.verify_stage_out(streams, head)?;
        Ok((stage_out, taps))
    }

    #[cfg(feature = "v100")]
    fn tree_verify_padded_input(&self, input: Glm5NextStageIn<'_>, rows: usize) -> Result<Tensor> {
        let t = match (input, self.spec.embed) {
            (Glm5NextStageIn::Ids(ids), true) => token_rows(ids)?.contiguous()?,
            (Glm5NextStageIn::Streams(streams), false) => {
                streams.to_dtype(STREAM_DTYPE)?.contiguous()?
            }
            _ => return Err(self.input_mismatch()),
        };
        if t.dim(0)? != 1 || t.dim(1)? != rows || !(1..=MAX_TREE_VERIFY_ROWS).contains(&rows) {
            candle_core::bail!(
                "tree verify graph expects [1, {rows}] input within 1..={MAX_TREE_VERIFY_ROWS}, got {:?}",
                t.dims()
            );
        }
        if rows == MAX_TREE_VERIFY_ROWS {
            return Ok(t);
        }
        let pad = MAX_TREE_VERIFY_ROWS - rows;
        let tail = if t.rank() == 2 {
            t.narrow(1, 0, 1)?.repeat((1, pad))?
        } else {
            t.narrow(1, 0, 1)?.repeat((1, pad, 1, 1))?
        };
        Tensor::cat(&[&t, &tail], 1)?.contiguous()
    }

    #[cfg(feature = "v100")]
    fn verify_tree_stage_out(&self, streams: Tensor, head: VerifyHead) -> Result<Glm5NextStageOut> {
        if self.head.is_none() {
            return Ok(Glm5NextStageOut::Streams(streams));
        }
        Ok(match head {
            VerifyHead::Logits => Glm5NextStageOut::Logits(self.project_logits(&streams)?),
            VerifyHead::Greedy => Glm5NextStageOut::Tokens(self.greedy_tokens(&streams, false)?),
        })
    }

    #[cfg(feature = "v100")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_stage_tree_verify_graph(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        verify_graphs: &mut Glm5NextVerifyGraphs,
        plan: &SpecTreePlan,
        taps_of: &[usize],
        head: VerifyHead,
        graph: bool,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        let rows = plan.total_rows();
        if !graph
            || !self.supports_ragged_decode()
            || taps_of.len() > TAP_LAYERS.len()
            || !cache.can_stay_hot_for_tree()
            || cache.layers.len() != self.layers.len()
            || !(1..=MAX_TREE_VERIFY_ROWS).contains(&rows)
            || cache
                .seqlen
                .checked_add(MAX_TREE_VERIFY_ROWS)
                .is_none_or(|end| end > cache.mla_capacity())
        {
            self.sync_verify_past(cache, verify_graphs)?;
            return self.forward_stage_tree_verify(input, cache, plan, taps_of, head);
        }

        cache.wait_pending_restore_events(self.device())?;
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.prepare_verify_graph_cache(layer_cache, self.device())?;
            if let Glm5NextLayerCache::Mla(mla) = layer_cache {
                let _ = mla.latent_store(1, rows, self.device())?;
            }
        }
        let any_sequential_kda = cache.layers.iter().any(|lc| {
            matches!(
                lc,
                Glm5NextLayerCache::Kda(c)
                    if c.verify.as_ref().is_some_and(|b| {
                        b.mode() == crate::v100::glm5_kda_verify::KdaVerifyMode::Sequential
                    })
            )
        });
        if any_sequential_kda || !cache.can_stay_hot_for_tree() {
            self.sync_verify_past(cache, verify_graphs)?;
            return self.forward_stage_tree_verify(input, cache, plan, taps_of, head);
        }

        self.bind_verify_past(cache, verify_graphs)?;
        self.sync_verify_past(cache, verify_graphs)?;
        cache.wait_pending_restore_events(self.device())?;
        cache.sync_past()?;
        if verify_graphs.tree.is_none() {
            verify_graphs.tree = Some(TreeVerifyGraphs::new(self.device())?);
        }

        let fork = plan
            .fork_parent
            .filter(|_| !plan.secondary.is_empty())
            .map(|fp| (fp, plan.branch_start()));
        let mask_arr = plan.tree_mask();
        let any_leapquant = cache.layers.iter().any(|lc| {
            matches!(
                lc,
                Glm5NextLayerCache::Kda(c)
                    if c.verify.as_ref().is_some_and(|b| b.leapquant_window().is_some())
            )
        });
        let leap_fork = any_leapquant.then(|| match fork {
            Some((fp, bs)) => (fp as i8, bs as u8),
            None => (-1, MAX_TREE_VERIFY_ROWS as u8),
        });
        let mut taps_arr = [0u8; TAP_LAYERS.len()];
        for (dst, &layer_idx) in taps_arr.iter_mut().zip(taps_of.iter()) {
            *dst = u8::try_from(layer_idx).map_err(candle_core::Error::wrap)?;
        }
        let tree_id = verify_graphs
            .tree
            .as_ref()
            .expect("initialized tree graphs")
            .tree_id;
        let key = TreeVerifyKey {
            tree_id,
            epoch: cache.cache_epoch(),
            mla: tree_mla_bucket(cache.seqlen),
            head,
            tap_count: taps_of.len() as u8,
            taps: taps_arr,
            leap_fork,
        };

        let padded_input = self.tree_verify_padded_input(input, rows)?;
        verify_graphs
            .tree
            .as_ref()
            .expect("initialized tree graphs")
            .upload_meta(mask_arr, rows, fork)?;
        let cached = GlobalTreeVerifyCache::global()
            .lock()
            .map_err(|_| {
                candle_core::Error::Msg("the GLM5 tree verify graph cache is poisoned".into())
            })?
            .get_lru(&key);
        if let Some(graph_arc) = cached {
            let entry = graph_arc.state()?;
            overwrite_verify_buf(&entry.input, &padded_input)?;
            entry.handle.launch()?;
            cache.restore_replayed_verify(MAX_TREE_VERIFY_ROWS, &entry.kda_verify);
            let out = slice_tree_stage_out(&entry.output, rows)?;
            let taps = slice_tree_taps(&entry.taps, rows)?;
            verify_graphs.taps = taps.clone();
            return Ok((out, taps));
        }

        if verify_graphs.cooldown.tick() {
            return self.forward_stage_tree_verify(input, cache, plan, taps_of, head);
        }

        let (warmed, mask_u8, fork_i32) = {
            let tree = verify_graphs
                .tree
                .as_mut()
                .expect("initialized tree graphs");
            (
                tree.mark_warm(key),
                tree.mask_u8.clone(),
                tree.fork_i32.clone(),
            )
        };
        if !warmed {
            let _htod = self
                .device()
                .as_cuda_device()?
                .enable_cuda_graph_htod_cache();
            let streams = self.stage_streams(self.multi_verify_in(&padded_input))?;
            let (streams, taps_16) = self.run_tree_verify_layers(
                streams,
                cache,
                TreeLayersCtx {
                    fork,
                    fork_dev: Some(&fork_i32),
                    mask_slice: &mask_arr,
                    tree_mask_u8: Some(&mask_u8),
                    taps_of,
                },
            )?;
            let out_16 = self.verify_tree_stage_out(streams, head)?;
            let out = slice_tree_stage_out(&out_16, rows)?;
            let taps = slice_tree_taps(&taps_16, rows)?;
            verify_graphs.taps = taps.clone();
            return Ok((out, taps));
        }

        let evicted = GlobalTreeVerifyCache::global()
            .lock()
            .map_err(|_| {
                candle_core::Error::Msg("the GLM5 tree verify graph cache is poisoned".into())
            })?
            .take_evicted_for_capture(&key);
        drop(evicted);
        self.clear_ragged_decode_graphs();
        self.clear_multi_verify_graphs_only();
        evict_all_batched_drafter_graphs(self.device());
        cache.graphs.clear();
        verify_graphs.graphs = std::array::from_fn(|_| None);
        verify_graphs.sparse_graphs = std::array::from_fn(|_| None);
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);

        match self.capture_tree_verify(
            compact_copy(&padded_input)?,
            cache,
            TreeLayersCtx {
                fork,
                fork_dev: Some(&fork_i32),
                mask_slice: &mask_arr,
                tree_mask_u8: Some(&mask_u8),
                taps_of,
            },
            head,
        ) {
            Ok(captured) => {
                let out = slice_tree_stage_out(&captured.output, rows)?;
                let taps = slice_tree_taps(&captured.taps, rows)?;
                verify_graphs.taps = taps.clone();
                verify_graphs.cooldown.reset();
                let graph_arc = Arc::new(TreeVerifyGraph {
                    state: Mutex::new(captured),
                });
                GlobalTreeVerifyCache::global()
                    .lock()
                    .map_err(|_| {
                        candle_core::Error::Msg(
                            "the GLM5 tree verify graph cache is poisoned".into(),
                        )
                    })?
                    .insert_lru(key, graph_arc);
                Ok((out, taps))
            }
            Err(err)
                if !crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&format!("{err:?}")) =>
            {
                if let Ok(cuda) = self.device().as_cuda_device() {
                    let _ = cuda.cuda_stream().context().check_err();
                }
                verify_graphs.clear();
                verify_graphs.cooldown.note_oom();
                self.clear_multi_verify_graphs();
                crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);
                self.sync_verify_past(cache, verify_graphs)?;
                cache.wait_pending_restore_events(self.device())?;
                cache.sync_past()?;
                tracing::warn!(
                    "GLM5 tree verify CUDA graph capture skipped under memory pressure ({err}); running eagerly"
                );
                self.forward_stage_tree_verify(input, cache, plan, taps_of, head)
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "v100")]
    fn capture_tree_verify(
        &self,
        input: Tensor,
        cache: &mut Glm5NextCache,
        ctx: TreeLayersCtx<'_>,
        head: VerifyHead,
    ) -> Result<TreeVerifyGraphEntry> {
        let device = self.device();
        let cuda = device.as_cuda_device()?;
        device.synchronize()?;
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
        let stream = cuda.cuda_stream();
        let _pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        let _htod = cuda.enable_cuda_graph_htod_cache();
        if let Err(err) = stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            restore_event_tracking_after_capture(&stream, restore);
            return Err(candle_core::Error::wrap(err));
        }
        let captured = self
            .stage_streams(self.multi_verify_in(&input))
            .and_then(|streams| self.run_tree_verify_layers(streams, cache, ctx))
            .and_then(|(streams, taps)| Ok((self.verify_tree_stage_out(streams, head)?, taps)));
        let handle = if captured.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let (output, taps) = captured?;
        let kda_verify = cache.snapshot_kda_verify();
        let handle = handle?.ok_or_else(|| {
            candle_core::Error::Msg("the GLM5 tree verify capture produced no graph".into())
        })?;
        drop(scope);
        handle.upload()?;
        handle.launch()?;
        Ok(TreeVerifyGraphEntry {
            handle,
            input,
            output,
            taps,
            kda_verify,
        })
    }

    pub fn commit_tree_verified(&self, cache: &mut Glm5NextCache, path: &[usize]) -> Result<()> {
        if path.is_empty() || path.len() > BLOCK_ROWS || path[0] != 0 {
            candle_core::bail!("invalid tree commit path {path:?}");
        }
        #[cfg(feature = "v100")]
        let path_dev = if self.device.is_cuda() {
            let p: Vec<i32> = path.iter().map(|&idx| idx as i32).collect();
            Some(Tensor::from_vec(p, path.len(), &self.device)?)
        } else {
            None
        };
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            match (&layer.attn, layer_cache) {
                (Glm5NextAttnBlock::Kda(_), Glm5NextLayerCache::Kda(c)) => {
                    #[cfg(feature = "v100")]
                    if let (Some(bufs), Some(state), Some(dev_p)) =
                        (c.verify.as_ref(), c.live_state(), path_dev.as_ref())
                    {
                        crate::v100::glm5_kda_verify::commit_tree(&state, bufs, path, dev_p)?;
                        continue;
                    }
                    if let Some(snaps) = c.ref_verify.take() {
                        let last = *path.last().expect("checked non-empty");
                        let Some(snap) = snaps.get(last) else {
                            candle_core::bail!(
                                "KDA tree commit node {last} out of {}",
                                snaps.len()
                            );
                        };
                        c.restore_snapshot(snap)?;
                    } else {
                        candle_core::bail!("GLM5 KDA tree commit without a verify pass");
                    }
                }
                (Glm5NextAttnBlock::Mla(mla), Glm5NextLayerCache::Mla(c)) => {
                    c.commit_tree_verified(&mla.indexer.k_pool.ape, path)?;
                }
                _ => candle_core::bail!("mismatched GLM5-Next layer and cache variant"),
            }
        }
        cache.seqlen += path.len();
        Ok(())
    }

    pub fn head_candidates_multi(&self, hidden: &Tensor) -> Result<HeadCandidates> {
        #[cfg(feature = "v100")]
        if self.device.is_cuda() {
            return self.head_candidates(hidden);
        }
        let head = match &self.island_draft_head {
            Some(h) => h,
            None => self.head()?,
        };
        let local = head.lm_head.forward(&hidden.contiguous()?)?;
        let logits = match &head.gather {
            Some(gather) => gather.all_gather(&local.contiguous()?)?,
            None => local,
        };
        topk_candidates_host(&logits.to_dtype(DType::F32)?)
    }

    fn verify_stage_out(&self, streams: Tensor, head: VerifyHead) -> Result<Glm5NextStageOut> {
        if self.head.is_none() {
            return Ok(Glm5NextStageOut::Streams(streams));
        }
        Ok(match head {
            VerifyHead::Logits => Glm5NextStageOut::Logits(self.project_logits(&streams)?),
            VerifyHead::Greedy => {
                #[cfg(feature = "v100")]
                if self.device.is_cuda() {
                    let rows = streams.dim(0)? * streams.dim(1)?;
                    let publish = self.multi_greedy_publishes(rows, head);
                    return Ok(Glm5NextStageOut::Tokens(
                        self.greedy_tokens(&streams, publish)?,
                    ));
                }
                let logits = self.project_logits(&streams)?;
                let (b, s, vocab) = logits.dims3()?;
                let flat = logits.reshape((b * s, vocab))?;
                let ids = flat.argmax(D::Minus1)?.to_dtype(DType::U32)?;
                #[cfg(feature = "v100")]
                {
                    Glm5NextStageOut::Tokens(super::stage::Glm5NextTokens::new(ids, None))
                }
                #[cfg(not(feature = "v100"))]
                {
                    Glm5NextStageOut::Tokens(Self::new_tokens_host(ids))
                }
            }
        })
    }
}

fn topk_candidates_host(logits: &Tensor) -> Result<HeadCandidates> {
    let (rows, vocab) = logits.dims2()?;
    let k_keep = CANDIDATES.min(vocab);
    let data = logits.to_vec2::<f32>()?;
    let mut vals_out = Vec::with_capacity(rows * CANDIDATES);
    let mut ids_out = Vec::with_capacity(rows * CANDIDATES);
    for row in &data {
        let mut pairs: Vec<(f32, u32)> = row
            .iter()
            .enumerate()
            .map(|(idx, &v)| (v, idx as u32))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for i in 0..CANDIDATES {
            let (v, id) = if i < k_keep {
                pairs[i]
            } else {
                (f32::NEG_INFINITY, 0)
            };
            vals_out.push(v);
            ids_out.push(id);
        }
    }
    Ok(HeadCandidates {
        vals: Tensor::from_vec(vals_out, (rows, CANDIDATES), logits.device())?,
        ids: Tensor::from_vec(ids_out, (rows, CANDIDATES), logits.device())?,
    })
}

#[cfg(feature = "v100")]
fn check_multi_candidates_for_select(cands: &HeadCandidates, total_rows: usize) -> Result<()> {
    let max_rows = MAX_MULTI_SPEC_SLOTS * DRAFTS;
    if !(1..=max_rows).contains(&total_rows) {
        candle_core::bail!(
            "drafter multi select takes 1..={max_rows} total draft rows, got {total_rows}"
        );
    }
    if cands.ids.dims() != [total_rows, CANDIDATES] || cands.vals.dims() != [total_rows, CANDIDATES]
    {
        candle_core::bail!(
            "drafter multi selector takes candidates [{total_rows}, {CANDIDATES}], got {:?} and {:?}",
            cands.ids.dims(),
            cands.vals.dims()
        );
    }
    Ok(())
}

#[cfg(feature = "v100")]
const DRAFTER_HEAD_DIM: usize = 128;
#[cfg(feature = "v100")]
const DRAFTER_RING_ROWS: usize = super::drafter::WINDOW + BLOCK_ROWS;
#[cfg(feature = "v100")]
const DRAFTER_APPEND_FIRST: usize = 0;
#[cfg(feature = "v100")]
const DRAFTER_BLOCK_FIRST: usize = 1;
#[cfg(feature = "v100")]
const DRAFTER_CTX_LEN: usize = 2;
#[cfg(feature = "v100")]
const DRAFTER_ROUND_SCALARS: usize = 3;

pub struct MultiDraftReq<'a> {
    pub state: &'a mut DrafterState,
    pub tap_offset: usize,
    pub tap_len: usize,
    pub first_pos: usize,
    pub anchor: u32,
    pub anchor_embed: Tensor,
    pub count: usize,
}

struct MultiSlotBlockWork<P> {
    pos: P,
    r: Tensor,
}

#[cfg(feature = "v100")]
fn drafter_tc_linear(
    w: &super::drafter::weights::DrafterLinear,
    x: &Tensor,
    row_scale: Option<&Tensor>,
    out_dtype: DType,
) -> Result<Tensor> {
    let rows = x.dim(0)?;
    let x_in = if matches!(x.dtype(), DType::F16 | DType::F32) {
        x.contiguous()?
    } else {
        x.to_dtype(DType::F16)?.contiguous()?
    };
    if rows <= crate::v100::glm5_drafter::LINEAR_MAX_ROWS {
        return w.linear_m8(&x_in, 1.0, row_scale, out_dtype);
    }
    if !w.has_dense() {
        let step = crate::v100::glm5_drafter::LINEAR_MAX_ROWS;
        let mut parts = Vec::with_capacity(rows.div_ceil(step));
        for start in (0..rows).step_by(step) {
            let len = step.min(rows - start);
            let xc = x_in.narrow(0, start, len)?.contiguous()?;
            let rsc = match row_scale {
                Some(s) => Some(s.narrow(0, start, len)?.contiguous()?),
                None => None,
            };
            parts.push(w.linear_m8(&xc, 1.0, rsc.as_ref(), out_dtype)?);
        }
        return Tensor::cat(&parts, 0);
    }
    let x_f16 = if x_in.dtype() == DType::F16 {
        x_in
    } else {
        x_in.to_dtype(DType::F16)?
    };
    let mut out = w.forward_dense_f16(&x_f16)?;
    if let Some(s) = row_scale {
        out = out.broadcast_mul(&s.to_dtype(DType::F32)?.reshape((rows, 1))?)?;
    }
    if out.dtype() != out_dtype {
        out = out.to_dtype(out_dtype)?;
    }
    Ok(out)
}

#[cfg(feature = "v100")]
const DRAFTER_PUSH_AR_MAX_BYTES: usize = 512 * 1024;
#[cfg(feature = "v100")]
const SPARSE_TOPK_INTRA_ISLAND_AR_MAX_BYTES: usize = 4 * 1024 * 1024;
#[cfg(feature = "v100")]
const INTRA_ISLAND_MAX_WORLD: usize = 4;

#[cfg(feature = "v100")]
fn sparse_topk_ar_cap_bytes(world: usize) -> usize {
    // Intra-island NVLink2 PushAllReduce handles 4 MiB 1-shot; dual-island zc_proxy caps graph AR at 512 KiB.
    if world <= INTRA_ISLAND_MAX_WORLD {
        SPARSE_TOPK_INTRA_ISLAND_AR_MAX_BYTES
    } else {
        DRAFTER_PUSH_AR_MAX_BYTES
    }
}

#[cfg(feature = "v100")]
fn reduce_sparse_topk_packed(
    reduce: &mistralrs_quant::distributed::SumAllReduce,
    packed: &Tensor,
    world: usize,
    rows: usize,
) -> Result<Tensor> {
    let packed = packed.contiguous()?;
    let total_bytes = packed.elem_count() * packed.dtype().size_in_bytes();
    let cap_bytes = sparse_topk_ar_cap_bytes(world);
    if total_bytes <= cap_bytes || world <= 1 {
        return reduce.sum_all_reduce(&packed)?.contiguous();
    }
    let per_rank_bytes = total_bytes / world;
    let chunk_ranks = (cap_bytes / per_rank_bytes).max(1);
    if chunk_ranks >= world {
        return reduce.sum_all_reduce(&packed)?.contiguous();
    }
    let _ = rows;
    let mut parts = Vec::with_capacity(world.div_ceil(chunk_ranks));
    for start in (0..world).step_by(chunk_ranks) {
        let len = chunk_ranks.min(world - start);
        let slice = packed.narrow(0, start, len)?.contiguous()?;
        parts.push(reduce.sum_all_reduce(&slice)?.contiguous()?);
    }
    Tensor::cat(&parts, 0)?.contiguous()
}

#[cfg(feature = "v100")]
fn drafter_reduce_dtype(rows: usize) -> DType {
    // Use F16 for multi-slot drafter AR (B >= 2) to halve NVLink traffic and keep B=5..8 <= 512 KiB.
    if rows >= 2 * BLOCK_ROWS {
        DType::F16
    } else {
        DType::F32
    }
}

#[cfg(feature = "v100")]
fn drafter_push_reduce(w: &super::drafter::weights::DrafterWeights, xs: &Tensor) -> Result<Tensor> {
    if w.tp.world == 1 {
        return Ok(xs.clone());
    }
    let xs = if !xs.is_contiguous() {
        xs.contiguous()?
    } else {
        xs.clone()
    };
    let dtype = xs.dtype();
    let cap_bytes = sparse_topk_ar_cap_bytes(w.tp.world);
    if xs.rank() == 2 {
        let (rows, cols) = xs.dims2()?;
        let row_bytes = cols * dtype.size_in_bytes();
        if row_bytes > 0 && rows * row_bytes > cap_bytes {
            let chunk_rows = cap_bytes / row_bytes;
            if chunk_rows > 0 && chunk_rows < rows {
                let mut parts = Vec::with_capacity(rows.div_ceil(chunk_rows));
                for start in (0..rows).step_by(chunk_rows) {
                    let len = chunk_rows.min(rows - start);
                    let slice = xs.narrow(0, start, len)?.contiguous()?;
                    parts.push(w.all_reduce_to(&slice, dtype)?);
                }
                return Tensor::cat(&parts, 0);
            }
        }
    }
    w.all_reduce_to(&xs, dtype)
}

#[cfg(feature = "v100")]
fn check_drafter_append_rows(state: &DrafterState, rows: usize, first: usize) -> Result<()> {
    if rows == 0 || rows > MAX_CONTEXT_ROWS {
        candle_core::bail!("drafter context takes 1..={MAX_CONTEXT_ROWS} rows, got {rows}");
    }
    if state.filled() > 0 && first != state.next_pos() {
        candle_core::bail!(
            "drafter context rows must be contiguous: next position is {}, got {first}",
            state.next_pos()
        );
    }
    Ok(())
}

#[cfg(feature = "v100")]
fn drafter_round_scalars(
    state: &DrafterState,
    first: usize,
    rows: usize,
) -> [usize; DRAFTER_ROUND_SCALARS] {
    [
        first,
        first + rows,
        (state.filled() + rows).min(DRAFTER_RING_ROWS),
    ]
}

#[cfg(feature = "v100")]
fn run_batched_drafter_layers(
    r_cat: &Tensor,
    block_pos: &[Tensor],
    ctx_lens: &[Tensor],
    reqs: &[MultiDraftReq<'_>],
    w: &super::drafter::weights::DrafterWeights,
    eps: f32,
) -> Result<Tensor> {
    use crate::v100::glm5_drafter::{
        self as kernels, ConvAddNormInputs, ConvSide, MultiBlockAttnSlot,
    };
    let n = reqs.len();
    let total_rows = n * BLOCK_ROWS;
    let tp = w.tp;
    let block_pos_refs: Vec<&Tensor> = block_pos.iter().collect();
    let mut x_norm = kernels::rms_norm(r_cat, &w.layers[0].input_norm, eps)?;
    let num_layers = w.layers.len();
    for (l, layer) in w.layers.iter().enumerate() {
        let coeff = drafter_tc_linear(&layer.attn_conv.proj, &x_norm, None, DType::F32)?;
        let x_pre = kernels::dyn_conv(
            &x_norm,
            &coeff,
            &layer.attn_conv.base,
            ConvSide::Pre,
            DType::F16,
        )?;
        let qkv = drafter_tc_linear(&layer.qkv, &x_pre, None, DType::F32)?;
        let mut ring_views = Vec::with_capacity(n);
        for req in reqs {
            let ring = &req.state.rings()[l];
            ring_views.push((
                ring.k
                    .reshape((DRAFTER_RING_ROWS, tp.kv_heads, DRAFTER_HEAD_DIM))?,
                ring.v
                    .reshape((DRAFTER_RING_ROWS, tp.kv_heads, DRAFTER_HEAD_DIM))?,
            ));
        }
        let attn_slots: Vec<MultiBlockAttnSlot<'_>> = (0..n)
            .map(|i| MultiBlockAttnSlot {
                ring_k: &ring_views[i].0,
                ring_v: &ring_views[i].1,
                ctx_len: &ctx_lens[i],
                block_pos: &block_pos[i],
            })
            .collect();
        let attn_o = if n <= DRAFTER_MULTI_KERNEL_MAX_SLOTS {
            let (q, k, v) = kernels::qkv_norm_rope_split_multi(&kernels::MultiQkvSplitInputs {
                qkv: &qkv,
                q_w: &layer.q_norm,
                k_w: &layer.k_norm,
                pos0_list: &block_pos_refs,
                q_heads: tp.q_heads,
                kv_heads: tp.kv_heads,
                eps,
            })?;
            kernels::block_attention_multi(&q, &k, &v, &attn_slots)?
                .reshape((total_rows, tp.q_width))?
        } else {
            let mut parts = Vec::with_capacity(n.div_ceil(DRAFTER_MULTI_KERNEL_MAX_SLOTS));
            for start in (0..n).step_by(DRAFTER_MULTI_KERNEL_MAX_SLOTS) {
                let end = (start + DRAFTER_MULTI_KERNEL_MAX_SLOTS).min(n);
                let chunk_rows = (end - start) * BLOCK_ROWS;
                let qkv_c = qkv
                    .narrow(0, start * BLOCK_ROWS, chunk_rows)?
                    .contiguous()?;
                let (q, k, v) =
                    kernels::qkv_norm_rope_split_multi(&kernels::MultiQkvSplitInputs {
                        qkv: &qkv_c,
                        q_w: &layer.q_norm,
                        k_w: &layer.k_norm,
                        pos0_list: &block_pos_refs[start..end],
                        q_heads: tp.q_heads,
                        kv_heads: tp.kv_heads,
                        eps,
                    })?;
                parts.push(
                    kernels::block_attention_multi(&q, &k, &v, &attn_slots[start..end])?
                        .reshape((chunk_rows, tp.q_width))?,
                );
            }
            Tensor::cat(&parts, 0)?
        };
        let ar_dt = drafter_reduce_dtype(total_rows);
        let o_local = drafter_tc_linear(&layer.o, &attn_o, None, ar_dt)?;
        let o_cat = drafter_push_reduce(w, &o_local)?.contiguous()?;
        let x_norm2 = kernels::dyn_conv_add_rms_norm(&ConvAddNormInputs {
            x: &o_cat,
            coeff: &coeff,
            base: &layer.attn_conv.base,
            residual: r_cat,
            norm_w: &layer.post_norm,
            scale: 1.0,
            eps,
        })?;

        let coeff2 = drafter_tc_linear(&layer.mlp_conv.proj, &x_norm2, None, DType::F32)?;
        let x_pre2 = kernels::dyn_conv(
            &x_norm2,
            &coeff2,
            &layer.mlp_conv.base,
            ConvSide::Pre,
            DType::F16,
        )?;
        let gu = drafter_tc_linear(&layer.gate_up, &x_pre2, None, DType::F32)?;
        let (act, row_scale) = kernels::swiglu_scaled(&gu)?;
        let y_local = drafter_tc_linear(&layer.down, &act, Some(&row_scale), ar_dt)?;
        let y_cat = drafter_push_reduce(w, &y_local)?.contiguous()?;
        let next_norm = if l + 1 < num_layers {
            &w.layers[l + 1].input_norm
        } else {
            &w.norm
        };
        x_norm = kernels::dyn_conv_add_rms_norm(&ConvAddNormInputs {
            x: &y_cat,
            coeff: &coeff2,
            base: &layer.mlp_conv.base,
            residual: r_cat,
            norm_w: next_norm,
            scale: 1.0,
            eps,
        })?;
    }
    Ok(x_norm)
}

#[cfg(feature = "v100")]
fn append_and_block_multi_v100(
    ops: &super::drafter::kernel_ops::KernelOps,
    w: &super::drafter::weights::DrafterWeights,
    reqs: &mut [MultiDraftReq<'_>],
    tap_tensors: &[&Tensor; TAP_LAYERS.len()],
    mask_embed: &Tensor,
) -> Result<Vec<Tensor>> {
    use crate::v100::glm5_drafter::{self as kernels, MultiKvStoreSlot, MultiTapRange};
    let n = reqs.len();
    let dev = mask_embed.device();
    let eps = ops.eps();
    let tp = w.tp;
    let mut tap_ranges = Vec::with_capacity(n);
    let mut scalar_words = Vec::with_capacity(n * DRAFTER_ROUND_SCALARS);
    for req in reqs.iter() {
        check_drafter_append_rows(req.state, req.tap_len, req.first_pos)?;
        tap_ranges.push(MultiTapRange {
            src_offset: req.tap_offset,
            rows: req.tap_len,
        });
        for s in drafter_round_scalars(req.state, req.first_pos, req.tap_len) {
            scalar_words.push(i32::try_from(s).map_err(candle_core::Error::wrap)?);
        }
    }
    let all_taps = if tap_ranges.len() <= DRAFTER_MULTI_KERNEL_MAX_SLOTS {
        kernels::pack_multi_taps_rows(tap_tensors, &tap_ranges, None)?
    } else {
        let mut parts =
            Vec::with_capacity(tap_ranges.len().div_ceil(DRAFTER_MULTI_KERNEL_MAX_SLOTS));
        for chunk in tap_ranges.chunks(DRAFTER_MULTI_KERNEL_MAX_SLOTS) {
            parts.push(kernels::pack_multi_taps_rows(tap_tensors, chunk, None)?);
        }
        Tensor::cat(&parts, 0)?
    };
    let scalars = Tensor::from_vec(scalar_words, n * DRAFTER_ROUND_SCALARS, dev)?;
    let append_pos: Vec<Tensor> = (0..n)
        .map(|i| scalars.narrow(0, i * DRAFTER_ROUND_SCALARS + DRAFTER_APPEND_FIRST, 1))
        .collect::<Result<Vec<_>>>()?;
    let block_pos: Vec<Tensor> = (0..n)
        .map(|i| scalars.narrow(0, i * DRAFTER_ROUND_SCALARS + DRAFTER_BLOCK_FIRST, 1))
        .collect::<Result<Vec<_>>>()?;
    let ctx_lens: Vec<Tensor> = (0..n)
        .map(|i| scalars.narrow(0, i * DRAFTER_ROUND_SCALARS + DRAFTER_CTX_LEN, 1))
        .collect::<Result<Vec<_>>>()?;

    let local_taps = if tp.world > 1 {
        all_taps
            .narrow(1, tp.rank * tp.tap_width, tp.tap_width)?
            .contiguous()?
    } else {
        all_taps
    };
    let fc_dt = drafter_reduce_dtype(local_taps.dim(0)?);
    let fc_local = drafter_tc_linear(&w.fc, &local_taps, None, fc_dt)?;
    let ctx = drafter_push_reduce(w, &fc_local)?;
    let cn = kernels::rms_norm(&ctx.contiguous()?, &w.hidden_norm, eps)?;

    for (l, layer) in w.layers.iter().enumerate() {
        let kv = drafter_tc_linear(&layer.kv, &cn, None, DType::F32)?;
        let mut ring_views = Vec::with_capacity(n);
        for req in reqs.iter() {
            let ring = &req.state.rings()[l];
            ring_views.push((
                ring.k
                    .reshape((DRAFTER_RING_ROWS, tp.kv_heads, DRAFTER_HEAD_DIM))?,
                ring.v
                    .reshape((DRAFTER_RING_ROWS, tp.kv_heads, DRAFTER_HEAD_DIM))?,
            ));
        }
        let mut row_off = 0usize;
        let mut kv_slots = Vec::with_capacity(n);
        for (i, req) in reqs.iter().enumerate() {
            kv_slots.push(MultiKvStoreSlot {
                ring_k: &ring_views[i].0,
                ring_v: &ring_views[i].1,
                first_pos: &append_pos[i],
                row_offset: row_off,
                rows: req.tap_len,
            });
            row_off += req.tap_len;
        }
        kv_store_packed_multi_chunked(&kv, &layer.k_norm, &kv_slots, eps)?;
    }

    // Safety: `pack_block_embeds_into` populates every row of `r_cat`.
    let r_cat =
        unsafe { Tensor::empty((n * BLOCK_ROWS, super::drafter::HIDDEN), DType::F32, dev)? };
    let mask_contig = mask_embed.contiguous()?;
    for (i, req) in reqs.iter().enumerate() {
        let dst = r_cat.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?;
        kernels::pack_block_embeds_into(&req.anchor_embed.contiguous()?, &mask_contig, &dst)?;
    }
    let out_cat = run_batched_drafter_layers(&r_cat, &block_pos, &ctx_lens, reqs, w, eps)?;
    for req in reqs.iter_mut() {
        req.state.commit_append(req.first_pos, req.tap_len);
    }
    (0..n)
        .map(|i| out_cat.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous())
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchedDrafterMode {
    Hidden,
    Greedy(u8),
    Sampled(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchedDrafterKey {
    drafter_ptr: u64,
    n_slots: u8,
    mode: BatchedDrafterMode,
    state_ids: [u64; MAX_MULTI_SPEC_SLOTS],
}

#[cfg(feature = "v100")]
struct BatchedCaptured {
    handle: CudaGraphHandle,
}

#[cfg(feature = "v100")]
#[derive(Default)]
enum BatchedStage {
    #[default]
    Cold,
    Warm,
    Cooldown(super::spec::GraphCaptureCooldown),
    Captured(BatchedCaptured),
}

#[cfg(feature = "v100")]
const DRAFTER_PINNED_READBACK_SPINS: u32 = 1024;
#[cfg(feature = "v100")]
const DRAFTER_PINNED_UPLOAD_MAX_WORDS: usize = MAX_MULTI_SPEC_SLOTS
    * (DRAFTER_ROUND_SCALARS + 1 + crate::v100::glm5_drafter_select::SAMPLE_SPEC_FIELDS + DRAFTS);
#[cfg(feature = "v100")]
const DRAFTER_PINNED_READBACK_MAX_WORDS: usize =
    MAX_MULTI_SPEC_SLOTS * DRAFTS * (1 + 2 * CANDIDATES);

#[cfg(feature = "v100")]
struct PinnedU32Stage {
    upload: *mut u32,
    readback: *mut u32,
    upload_done: candle_core::cuda_backend::cudarc::driver::sys::CUevent,
    readback_done: candle_core::cuda_backend::cudarc::driver::sys::CUevent,
    context: Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>,
}

#[cfg(feature = "v100")]
unsafe impl Send for PinnedU32Stage {}

#[cfg(feature = "v100")]
impl Drop for PinnedU32Stage {
    fn drop(&mut self) {
        use candle_core::cuda_backend::cudarc::driver::{result, sys};
        if self.context.bind_to_thread().is_err() {
            return;
        }
        let _ = unsafe { sys::cuEventSynchronize(self.upload_done) };
        let _ = unsafe { sys::cuEventSynchronize(self.readback_done) };
        unsafe {
            let _ = result::event::destroy(self.upload_done);
            let _ = result::event::destroy(self.readback_done);
            let _ = sys::cuMemFreeHost(self.upload.cast());
            let _ = sys::cuMemFreeHost(self.readback.cast());
        }
    }
}

#[cfg(feature = "v100")]
impl PinnedU32Stage {
    fn new(device: &candle_core::Device) -> Result<Self> {
        use candle_core::cuda_backend::cudarc::driver::{result, sys};
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let alloc = |words: usize| -> Result<*mut u32> {
            let mut raw = std::ptr::null_mut();
            let bytes = words * std::mem::size_of::<u32>();
            unsafe { sys::cuMemHostAlloc(&mut raw, bytes, 0) }
                .result()
                .map_err(candle_core::Error::wrap)?;
            Ok(raw.cast())
        };
        let upload = alloc(DRAFTER_PINNED_UPLOAD_MAX_WORDS)?;
        let readback = match alloc(DRAFTER_PINNED_READBACK_MAX_WORDS) {
            Ok(ptr) => ptr,
            Err(err) => {
                let _ = unsafe { sys::cuMemFreeHost(upload.cast()) };
                return Err(err);
            }
        };
        let mk_event = || {
            result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
                .map_err(candle_core::Error::wrap)
        };
        let upload_done = match mk_event() {
            Ok(ev) => ev,
            Err(err) => {
                let _ = unsafe { sys::cuMemFreeHost(upload.cast()) };
                let _ = unsafe { sys::cuMemFreeHost(readback.cast()) };
                return Err(err);
            }
        };
        let readback_done = match mk_event() {
            Ok(ev) => ev,
            Err(err) => {
                let _ = unsafe { result::event::destroy(upload_done) };
                let _ = unsafe { sys::cuMemFreeHost(upload.cast()) };
                let _ = unsafe { sys::cuMemFreeHost(readback.cast()) };
                return Err(err);
            }
        };
        Ok(Self {
            upload,
            readback,
            upload_done,
            readback_done,
            context,
        })
    }

    fn wait_event(ev: candle_core::cuda_backend::cudarc::driver::sys::CUevent) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{sys, DriverError};
        for _ in 0..DRAFTER_PINNED_READBACK_SPINS {
            let st = unsafe { sys::cuEventQuery(ev) };
            if st == sys::CUresult::CUDA_SUCCESS {
                return Ok(());
            }
            if st != sys::CUresult::CUDA_ERROR_NOT_READY {
                return Err(candle_core::Error::wrap(DriverError(st)));
            }
            std::hint::spin_loop();
        }
        unsafe { sys::cuEventSynchronize(ev) }
            .result()
            .map_err(candle_core::Error::wrap)
    }

    fn queue_readback(
        &mut self,
        src: &Tensor,
        words: usize,
        device: &candle_core::Device,
    ) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        if words > DRAFTER_PINNED_READBACK_MAX_WORDS {
            candle_core::bail!(
                "drafter pinned readback of {words} words exceeds {DRAFTER_PINNED_READBACK_MAX_WORDS}"
            );
        }
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let src_ptr = crate::cuda::qwen4_exp::dev_ptr(src)?;
        let stream = device.as_cuda_device()?.cuda_stream().cu_stream();
        let bytes = words * std::mem::size_of::<u32>();
        // Safety: pinned readback buffer holds at least `bytes` and stays locked until `finish_readback`.
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(self.readback.cast(), src_ptr, bytes, stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
            sys::cuEventRecord(self.readback_done, stream)
                .result()
                .map_err(candle_core::Error::wrap)?;
        }
        Ok(())
    }

    fn finish_readback(&self, words: usize) -> Result<Vec<u32>> {
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        Self::wait_event(self.readback_done)?;
        // Safety: `readback_done` completed on the stream that wrote `words` u32s.
        Ok(unsafe { std::slice::from_raw_parts(self.readback, words).to_vec() })
    }
}

#[cfg(feature = "v100")]
struct BatchedDrafterEntry {
    taps: Tensor,
    embeds: Tensor,
    scalars: Tensor,
    anchors: Tensor,
    specs: Tensor,
    uniforms: Tensor,
    pinned: Arc<Mutex<PinnedU32Stage>>,
    hidden_out: Option<Tensor>,
    drafts_out: Option<Tensor>,
    probs_out: Option<Tensor>,
    packed_out: Option<Tensor>,
    stage: BatchedStage,
}

struct BatchedDrafterLru<E> {
    entries: VecDeque<(BatchedDrafterKey, E)>,
}

impl<E> BatchedDrafterLru<E> {
    fn new() -> Self {
        Self {
            entries: VecDeque::new(),
        }
    }

    fn take_hit(&mut self, key: &BatchedDrafterKey) -> Option<E> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        self.entries.remove(pos).map(|(_, entry)| entry)
    }

    fn prepare_evictions(&mut self, key: &BatchedDrafterKey) -> Vec<E> {
        let mut evicted = Vec::new();
        let mut kept = VecDeque::with_capacity(self.entries.len());
        while let Some((k, e)) = self.entries.pop_front() {
            if k != *key {
                kept.push_back((k, e));
            } else {
                evicted.push(e);
            }
        }
        while kept.len() >= MAX_CACHED_BATCHED_DRAFTER_GRAPHS {
            if let Some((_, e)) = kept.pop_front() {
                evicted.push(e);
            }
        }
        self.entries = kept;
        evicted
    }

    fn put_back(&mut self, key: BatchedDrafterKey, entry: E) {
        self.entries.push_back((key, entry));
    }
}

#[cfg(feature = "v100")]
fn kv_store_packed_multi_chunked(
    kv: &Tensor,
    k_norm: &Tensor,
    kv_slots: &[crate::v100::glm5_drafter::MultiKvStoreSlot<'_>],
    eps: f32,
) -> Result<()> {
    use crate::v100::glm5_drafter::{self as kernels, MultiKvStoreSlot};
    if kv_slots.len() <= DRAFTER_MULTI_KERNEL_MAX_SLOTS {
        return kernels::kv_store_packed_multi(kv, k_norm, kv_slots, eps);
    }
    for chunk in kv_slots.chunks(DRAFTER_MULTI_KERNEL_MAX_SLOTS) {
        let row0 = chunk[0].row_offset;
        let chunk_rows: usize = chunk.iter().map(|s| s.rows).sum();
        let rebased: Vec<MultiKvStoreSlot<'_>> = chunk
            .iter()
            .map(|s| MultiKvStoreSlot {
                ring_k: s.ring_k,
                ring_v: s.ring_v,
                first_pos: s.first_pos,
                row_offset: s.row_offset - row0,
                rows: s.rows,
            })
            .collect();
        let kv_c = kv.narrow(0, row0, chunk_rows)?.contiguous()?;
        kernels::kv_store_packed_multi(&kv_c, k_norm, &rebased, eps)?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
fn chunked_head_cands<F>(cat_draft: &Tensor, head_cands: &mut F) -> Result<HeadCandidates>
where
    F: FnMut(&Tensor) -> Result<HeadCandidates>,
{
    let rows = cat_draft.dim(0)?;
    if rows <= MAX_HEAD_CAND_ROWS {
        return head_cands(cat_draft);
    }
    let chunks = rows.div_ceil(MAX_HEAD_CAND_ROWS);
    let mut vals = Vec::with_capacity(chunks);
    let mut ids = Vec::with_capacity(chunks);
    for start in (0..rows).step_by(MAX_HEAD_CAND_ROWS) {
        let len = MAX_HEAD_CAND_ROWS.min(rows - start);
        let sub = cat_draft.narrow(0, start, len)?.contiguous()?;
        let cands = head_cands(&sub)?;
        vals.push(cands.vals);
        ids.push(cands.ids);
    }
    Ok(HeadCandidates {
        vals: Tensor::cat(&vals, 0)?,
        ids: Tensor::cat(&ids, 0)?,
    })
}

#[cfg(feature = "v100")]
struct BatchedDrafterScratch {
    taps: Tensor,
    embeds: Tensor,
    scalars: Tensor,
    anchors: Tensor,
    specs: Tensor,
    uniforms: Tensor,
    pinned: Arc<Mutex<PinnedU32Stage>>,
}

#[cfg(feature = "v100")]
impl BatchedDrafterScratch {
    fn new(device: &candle_core::Device) -> Result<Self> {
        Ok(Self {
            taps: Tensor::zeros(
                (MAX_MULTI_SPEC_SLOTS * BLOCK_ROWS, super::drafter::TAP_WIDTH),
                DType::F16,
                device,
            )?,
            embeds: Tensor::zeros(
                (MAX_MULTI_SPEC_SLOTS * BLOCK_ROWS, super::drafter::HIDDEN),
                DType::F32,
                device,
            )?,
            scalars: Tensor::zeros(
                MAX_MULTI_SPEC_SLOTS * DRAFTER_ROUND_SCALARS,
                DType::I32,
                device,
            )?,
            anchors: Tensor::zeros(MAX_MULTI_SPEC_SLOTS, DType::U32, device)?,
            specs: Tensor::zeros(
                (
                    MAX_MULTI_SPEC_SLOTS,
                    crate::v100::glm5_drafter_select::SAMPLE_SPEC_FIELDS,
                ),
                DType::F32,
                device,
            )?,
            uniforms: Tensor::zeros((MAX_MULTI_SPEC_SLOTS, DRAFTS), DType::F32, device)?,
            pinned: Arc::new(Mutex::new(PinnedU32Stage::new(device)?)),
        })
    }
}

#[cfg(feature = "v100")]
struct BatchedDrafterCache {
    lru: BatchedDrafterLru<BatchedDrafterEntry>,
    scratch: std::collections::HashMap<candle_core::DeviceLocation, BatchedDrafterScratch>,
}

#[cfg(feature = "v100")]
impl BatchedDrafterCache {
    fn global() -> &'static Mutex<Self> {
        static CACHE: std::sync::OnceLock<Mutex<BatchedDrafterCache>> = std::sync::OnceLock::new();
        CACHE.get_or_init(|| {
            Mutex::new(Self {
                lru: BatchedDrafterLru::new(),
                scratch: std::collections::HashMap::new(),
            })
        })
    }

    fn take_or_prepare(
        &mut self,
        key: BatchedDrafterKey,
        device: &candle_core::Device,
    ) -> Result<(BatchedDrafterEntry, Vec<BatchedDrafterEntry>)> {
        if let Some(entry) = self.lru.take_hit(&key) {
            return Ok((entry, Vec::new()));
        }
        let evicted = self.lru.prepare_evictions(&key);
        let n = key.n_slots as usize;
        let loc = device.location();
        if !self.scratch.contains_key(&loc) {
            self.scratch
                .insert(loc, BatchedDrafterScratch::new(device)?);
        }
        let scratch = self.scratch.get(&loc).expect("inserted scratch");
        let (drafts_out, probs_out, packed_out) = match key.mode {
            BatchedDrafterMode::Hidden => (None, None, None),
            BatchedDrafterMode::Greedy(c) => {
                let count = c as usize;
                (
                    Some(Tensor::zeros((n, count), DType::U32, device)?),
                    None,
                    None,
                )
            }
            BatchedDrafterMode::Sampled(c) => {
                let count = c as usize;
                let total_packed = n * count * (1 + 2 * CANDIDATES);
                (
                    Some(Tensor::zeros((n, count), DType::U32, device)?),
                    Some(Tensor::zeros((n * count, CANDIDATES), DType::F32, device)?),
                    Some(Tensor::zeros(total_packed, DType::U32, device)?),
                )
            }
        };
        let entry = BatchedDrafterEntry {
            taps: scratch.taps.narrow(0, 0, n * BLOCK_ROWS)?,
            embeds: scratch.embeds.narrow(0, 0, n * BLOCK_ROWS)?,
            scalars: scratch.scalars.narrow(0, 0, n * DRAFTER_ROUND_SCALARS)?,
            anchors: scratch.anchors.narrow(0, 0, n)?,
            specs: scratch.specs.narrow(0, 0, n)?,
            uniforms: scratch.uniforms.narrow(0, 0, n)?,
            pinned: Arc::clone(&scratch.pinned),
            hidden_out: None,
            drafts_out,
            probs_out,
            packed_out,
            stage: BatchedStage::Cold,
        };
        Ok((entry, evicted))
    }

    fn pinned_for(&mut self, device: &candle_core::Device) -> Result<Arc<Mutex<PinnedU32Stage>>> {
        let loc = device.location();
        if !self.scratch.contains_key(&loc) {
            self.scratch
                .insert(loc, BatchedDrafterScratch::new(device)?);
        }
        Ok(Arc::clone(
            &self.scratch.get(&loc).expect("inserted scratch").pinned,
        ))
    }

    fn put_back(&mut self, key: BatchedDrafterKey, entry: BatchedDrafterEntry) {
        self.lru.put_back(key, entry);
    }
}

#[cfg(feature = "v100")]
fn batched_drafter_key(
    w: &super::drafter::weights::DrafterWeights,
    reqs: &[MultiDraftReq<'_>],
    mode: BatchedDrafterMode,
) -> Result<BatchedDrafterKey> {
    let n = reqs.len();
    if !(1..=MAX_MULTI_SPEC_SLOTS).contains(&n) {
        candle_core::bail!(
            "batched multi-drafter graph expects 1..={MAX_MULTI_SPEC_SLOTS} slots, got {n}"
        );
    }
    let mut state_ids = [0u64; MAX_MULTI_SPEC_SLOTS];
    for (i, req) in reqs.iter().enumerate() {
        check_drafter_append_rows(req.state, req.tap_len, req.first_pos)?;
        if req.tap_len > BLOCK_ROWS {
            candle_core::bail!(
                "batched multi-drafter graph appends at most {BLOCK_ROWS} rows, got {}",
                req.tap_len
            );
        }
        state_ids[i] = req.state.state_id();
    }
    Ok(BatchedDrafterKey {
        drafter_ptr: crate::cuda::qwen4_exp::dev_ptr(&w.hidden_norm)?,
        n_slots: n as u8,
        mode,
        state_ids,
    })
}

#[cfg(feature = "v100")]
fn load_batched_drafter_entry(
    entry: &BatchedDrafterEntry,
    reqs: &[MultiDraftReq<'_>],
    sampled: Option<&[(SampleDraftSpec, [f32; DRAFTS])]>,
    tap_tensors: &[&Tensor; TAP_LAYERS.len()],
    mask_embed: &Tensor,
) -> Result<()> {
    use crate::v100::glm5_drafter as kernels;
    use candle_core::cuda_backend::cudarc::driver::sys;
    let n = reqs.len();
    let dev = mask_embed.device();
    let mask_contig = mask_embed.contiguous()?;
    let spec_fields = crate::v100::glm5_drafter_select::SAMPLE_SPEC_FIELDS;
    let extra_words = if sampled.is_some() {
        n * (spec_fields + DRAFTS)
    } else {
        0
    };
    let total_words = n * DRAFTER_ROUND_SCALARS + n + extra_words;
    if total_words > DRAFTER_PINNED_UPLOAD_MAX_WORDS {
        candle_core::bail!(
            "batched drafter pinned upload {total_words} exceeds {DRAFTER_PINNED_UPLOAD_MAX_WORDS}"
        );
    }
    let tap_ranges: Vec<kernels::MultiTapRange> = reqs
        .iter()
        .map(|req| kernels::MultiTapRange {
            src_offset: req.tap_offset,
            rows: req.tap_len,
        })
        .collect();
    kernels::pack_multi_taps_rows_strided(tap_tensors, &tap_ranges, BLOCK_ROWS, &entry.taps)?;
    let pinned = entry
        .pinned
        .lock()
        .map_err(|_| candle_core::Error::Msg("drafter pinned stage poisoned".into()))?;
    pinned
        .context
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    PinnedU32Stage::wait_event(pinned.upload_done)?;
    // Safety: `upload_done` completed so pinned upload buffer is idle and holds `total_words` u32s.
    let dst_words = unsafe { std::slice::from_raw_parts_mut(pinned.upload, total_words) };
    let mut cursor = 0usize;
    for (i, req) in reqs.iter().enumerate() {
        let emb_dst = entry.embeds.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?;
        kernels::pack_block_embeds_into(&req.anchor_embed.contiguous()?, &mask_contig, &emb_dst)?;
        for s in drafter_round_scalars(req.state, req.first_pos, req.tap_len) {
            dst_words[cursor] = i32::try_from(s).map_err(candle_core::Error::wrap)? as u32;
            cursor += 1;
        }
    }
    for req in reqs.iter() {
        dst_words[cursor] = req.anchor;
        cursor += 1;
    }
    if let Some(smp) = sampled {
        for (spec, _) in smp.iter() {
            dst_words[cursor] = spec.inverse_temperature.to_bits();
            dst_words[cursor + 1] = (spec.top_k as f32).to_bits();
            dst_words[cursor + 2] = spec.top_p.to_bits();
            dst_words[cursor + 3] = spec.min_p.to_bits();
            cursor += spec_fields;
        }
        for (_, uniforms) in smp.iter() {
            for &u in uniforms {
                dst_words[cursor] = u.to_bits();
                cursor += 1;
            }
        }
    }

    let stream = dev.as_cuda_device()?.cuda_stream().cu_stream();
    let scalar_words = n * DRAFTER_ROUND_SCALARS;
    let scalar_bytes = scalar_words * std::mem::size_of::<u32>();
    let anchor_bytes = n * std::mem::size_of::<u32>();
    // Safety: pinned upload buffer stays valid until `upload_done` completes on `stream`.
    unsafe {
        let base = pinned.upload;
        sys::cuMemcpyHtoDAsync_v2(
            crate::cuda::qwen4_exp::dev_ptr(&entry.scalars)?,
            base.cast(),
            scalar_bytes,
            stream,
        )
        .result()
        .map_err(candle_core::Error::wrap)?;
        let mut word_off = scalar_words;
        sys::cuMemcpyHtoDAsync_v2(
            crate::cuda::qwen4_exp::dev_ptr(&entry.anchors)?,
            base.add(word_off).cast(),
            anchor_bytes,
            stream,
        )
        .result()
        .map_err(candle_core::Error::wrap)?;
        word_off += n;
        if sampled.is_some() {
            let spec_words = n * spec_fields;
            let spec_bytes = spec_words * std::mem::size_of::<f32>();
            let unif_bytes = n * DRAFTS * std::mem::size_of::<f32>();
            sys::cuMemcpyHtoDAsync_v2(
                crate::cuda::qwen4_exp::dev_ptr(&entry.specs)?,
                base.add(word_off).cast(),
                spec_bytes,
                stream,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
            word_off += spec_words;
            sys::cuMemcpyHtoDAsync_v2(
                crate::cuda::qwen4_exp::dev_ptr(&entry.uniforms)?,
                base.add(word_off).cast(),
                unif_bytes,
                stream,
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
        }
        sys::cuEventRecord(pinned.upload_done, stream)
            .result()
            .map_err(candle_core::Error::wrap)?;
    }
    Ok(())
}

#[cfg(feature = "v100")]
fn batched_drafter_hidden_body(
    taps: &Tensor,
    embeds: &Tensor,
    scalars: &Tensor,
    reqs: &[MultiDraftReq<'_>],
    w: &super::drafter::weights::DrafterWeights,
    eps: f32,
) -> Result<Tensor> {
    use crate::v100::glm5_drafter::{self as kernels, MultiKvStoreSlot};
    let n = reqs.len();
    let tp = w.tp;
    let local_taps = if tp.world > 1 {
        taps.narrow(1, tp.rank * tp.tap_width, tp.tap_width)?
            .contiguous()?
    } else {
        taps.contiguous()?
    };
    let fc_dt = drafter_reduce_dtype(local_taps.dim(0)?);
    let fc_local = drafter_tc_linear(&w.fc, &local_taps, None, fc_dt)?;
    let ctx = drafter_push_reduce(w, &fc_local)?;
    let cn = kernels::rms_norm(&ctx.contiguous()?, &w.hidden_norm, eps)?;
    let append_pos: Vec<Tensor> = (0..n)
        .map(|i| scalars.narrow(0, i * DRAFTER_ROUND_SCALARS + DRAFTER_APPEND_FIRST, 1))
        .collect::<Result<Vec<_>>>()?;
    let block_pos: Vec<Tensor> = (0..n)
        .map(|i| scalars.narrow(0, i * DRAFTER_ROUND_SCALARS + DRAFTER_BLOCK_FIRST, 1))
        .collect::<Result<Vec<_>>>()?;
    let ctx_lens: Vec<Tensor> = (0..n)
        .map(|i| scalars.narrow(0, i * DRAFTER_ROUND_SCALARS + DRAFTER_CTX_LEN, 1))
        .collect::<Result<Vec<_>>>()?;

    for (l, layer) in w.layers.iter().enumerate() {
        let kv = drafter_tc_linear(&layer.kv, &cn, None, DType::F32)?;
        let mut ring_views = Vec::with_capacity(n);
        for req in reqs {
            let ring = &req.state.rings()[l];
            ring_views.push((
                ring.k
                    .reshape((DRAFTER_RING_ROWS, tp.kv_heads, DRAFTER_HEAD_DIM))?,
                ring.v
                    .reshape((DRAFTER_RING_ROWS, tp.kv_heads, DRAFTER_HEAD_DIM))?,
            ));
        }
        let kv_slots: Vec<MultiKvStoreSlot<'_>> = (0..n)
            .map(|i| MultiKvStoreSlot {
                ring_k: &ring_views[i].0,
                ring_v: &ring_views[i].1,
                first_pos: &append_pos[i],
                row_offset: i * BLOCK_ROWS,
                rows: BLOCK_ROWS,
            })
            .collect();
        kv_store_packed_multi_chunked(&kv, &layer.k_norm, &kv_slots, eps)?;
    }

    let r_cat = embeds.copy()?;
    run_batched_drafter_layers(&r_cat, &block_pos, &ctx_lens, reqs, w, eps)
}

#[cfg(feature = "v100")]
pub(crate) fn evict_all_batched_drafter_graphs(device: &candle_core::Device) {
    if let Ok(mut guard) = BatchedDrafterCache::global().lock() {
        let dropped: Vec<BatchedDrafterEntry> =
            guard.lru.entries.drain(..).map(|(_, e)| e).collect();
        let dropped_scratch: Vec<BatchedDrafterScratch> =
            guard.scratch.drain().map(|(_, s)| s).collect();
        drop(guard);
        if !dropped.is_empty() || !dropped_scratch.is_empty() {
            drop(dropped);
            drop(dropped_scratch);
            crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
        }
    }
}

#[cfg(feature = "v100")]
fn run_batched_stage<B>(
    stage: &mut BatchedStage,
    device: &candle_core::Device,
    mut body: B,
) -> Result<()>
where
    B: FnMut() -> Result<()>,
{
    match stage {
        BatchedStage::Captured(c) => c.handle.launch(),
        BatchedStage::Cold => {
            let _htod = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
            body()?;
            *stage = BatchedStage::Warm;
            Ok(())
        }
        BatchedStage::Cooldown(cooldown) => {
            if cooldown.tick() {
                body()
            } else {
                let _htod = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
                body()?;
                *stage = BatchedStage::Warm;
                Ok(())
            }
        }
        BatchedStage::Warm => {
            crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
            let capture_res: Result<CudaGraphHandle> = (|| {
                let cuda = device.as_cuda_device()?;
                device.synchronize()?;
                let stream = cuda.cuda_stream();
                let _pool = prepare_cuda_graph_memory_pool(&stream)?;
                let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
                let restore = disable_event_tracking_for_capture(&stream);
                let _htod = cuda.enable_cuda_graph_htod_cache();
                if let Err(err) =
                    stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                {
                    restore_event_tracking_after_capture(&stream, restore);
                    return Err(candle_core::Error::wrap(err));
                }
                let res = body();
                let handle = if res.is_ok() {
                    CudaGraphHandle::end_capture(&stream)
                } else {
                    end_cuda_capture_discard(&stream);
                    Ok(None)
                };
                restore_event_tracking_after_capture(&stream, restore);
                res?;
                let handle = handle?.ok_or_else(|| {
                    candle_core::Error::Msg(
                        "the GLM5 batched multi-drafter capture produced no graph".into(),
                    )
                })?;
                drop(scope);
                handle.upload()?;
                Ok(handle)
            })();
            match capture_res {
                Ok(handle) => {
                    handle.launch()?;
                    *stage = BatchedStage::Captured(BatchedCaptured { handle });
                    Ok(())
                }
                Err(err)
                    if !crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&format!(
                        "{err:?}"
                    )) =>
                {
                    if let Ok(cuda) = device.as_cuda_device() {
                        let _ = cuda.cuda_stream().context().check_err();
                    }
                    let mut cooldown = super::spec::GraphCaptureCooldown::default();
                    cooldown.note_oom();
                    *stage = BatchedStage::Cooldown(cooldown);
                    crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
                    tracing::warn!(
                        "GLM5 batched multi-drafter CUDA graph capture skipped under memory pressure ({err}); running eagerly"
                    );
                    body()
                }
                Err(err) => Err(err),
            }
        }
    }
}

#[cfg(feature = "v100")]
fn batched_round_multi(
    ops: &super::drafter::kernel_ops::KernelOps,
    w: &super::drafter::weights::DrafterWeights,
    reqs: &mut [MultiDraftReq<'_>],
    tap_tensors: &[&Tensor; TAP_LAYERS.len()],
    mask_embed: &Tensor,
) -> Result<Vec<Tensor>> {
    let n = reqs.len();
    let key = batched_drafter_key(w, reqs, BatchedDrafterMode::Hidden)?;
    let device = mask_embed.device().clone();
    let (mut entry, evicted) = BatchedDrafterCache::global()
        .lock()
        .map_err(|_| candle_core::Error::Msg("batched multi-drafter cache poisoned".into()))?
        .take_or_prepare(key, &device)?;
    if !evicted.is_empty() {
        drop(evicted);
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(&device, 0);
    }
    load_batched_drafter_entry(&entry, reqs, None, tap_tensors, mask_embed)?;
    let (taps_b, embeds_b, scalars_b) = (
        entry.taps.clone(),
        entry.embeds.clone(),
        entry.scalars.clone(),
    );
    let eps = ops.eps();
    let mut hidden_slot = entry.hidden_out.take();
    let res = run_batched_stage(&mut entry.stage, &device, || {
        let out_cat = batched_drafter_hidden_body(&taps_b, &embeds_b, &scalars_b, reqs, w, eps)?;
        hidden_slot = Some(out_cat);
        Ok(())
    });
    entry.hidden_out = hidden_slot;
    let out_cat = entry.hidden_out.clone();
    BatchedDrafterCache::global()
        .lock()
        .map_err(|_| candle_core::Error::Msg("batched multi-drafter cache poisoned".into()))?
        .put_back(key, entry);
    res?;
    let out_cat =
        out_cat.ok_or_else(|| candle_core::Error::Msg("missing drafter hidden".into()))?;
    for req in reqs.iter_mut() {
        req.state.commit_append(req.first_pos, req.tap_len);
    }
    (0..n)
        .map(|i| out_cat.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous())
        .collect()
}

#[cfg(feature = "v100")]
struct BatchedRoundArgs<'a, 't, 'r> {
    ops: &'a super::drafter::kernel_ops::KernelOps,
    w: &'a super::drafter::weights::DrafterWeights,
    reqs: &'a mut [MultiDraftReq<'r>],
    tap_tensors: &'a [&'t Tensor; TAP_LAYERS.len()],
    mask_embed: &'a Tensor,
    count: usize,
}

#[cfg(feature = "v100")]
fn batched_propose_multi_greedy<F>(
    args: BatchedRoundArgs<'_, '_, '_>,
    mut head_cands: F,
) -> Result<Vec<Vec<u32>>>
where
    F: FnMut(&Tensor) -> Result<HeadCandidates>,
{
    use crate::v100::glm5_drafter_select::{selector_walk_multi_greedy_into, MultiSelectorInputs};
    let BatchedRoundArgs {
        ops,
        w,
        reqs,
        tap_tensors,
        mask_embed,
        count,
    } = args;
    let n = reqs.len();
    let key = batched_drafter_key(w, reqs, BatchedDrafterMode::Greedy(count as u8))?;
    let device = mask_embed.device().clone();
    let (mut entry, evicted) = BatchedDrafterCache::global()
        .lock()
        .map_err(|_| candle_core::Error::Msg("batched multi-drafter cache poisoned".into()))?
        .take_or_prepare(key, &device)?;
    if !evicted.is_empty() {
        drop(evicted);
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(&device, 0);
    }
    load_batched_drafter_entry(&entry, reqs, None, tap_tensors, mask_embed)?;
    let (taps_b, embeds_b, scalars_b, anchors_b, drafts_b) = (
        entry.taps.clone(),
        entry.embeds.clone(),
        entry.scalars.clone(),
        entry.anchors.clone(),
        entry.drafts_out.clone().expect("greedy drafts_out"),
    );
    let eps = ops.eps();
    let res = run_batched_stage(&mut entry.stage, &device, || {
        let out_cat = batched_drafter_hidden_body(&taps_b, &embeds_b, &scalars_b, reqs, w, eps)?;
        let draft_slices: Vec<Tensor> = (0..n)
            .map(|i| out_cat.narrow(0, i * BLOCK_ROWS + 1, count))
            .collect::<Result<Vec<_>>>()?;
        let cat_draft = Tensor::cat(&draft_slices, 0)?.contiguous()?;
        let cands = chunked_head_cands(&cat_draft, &mut head_cands)?;
        let all_g = drafter_tc_linear(&w.hidden_projection, &cat_draft, None, DType::F32)?;
        let all_vals = if cands.vals.dtype() == DType::F32 {
            cands.vals.contiguous()?
        } else {
            cands.vals.to_dtype(DType::F32)?.contiguous()?
        };
        let all_ids = cands.ids.contiguous()?;
        selector_walk_multi_greedy_into(
            &MultiSelectorInputs {
                vals: &all_vals,
                ids: &all_ids,
                g: &all_g,
                pred: &w.pred_codebook,
                succ: &w.succ_codebook,
                anchors: &anchors_b,
            },
            n,
            count,
            &drafts_b,
        )
    });
    let drafts_out = entry.drafts_out.clone().expect("greedy drafts_out");
    let pinned_arc = Arc::clone(&entry.pinned);
    BatchedDrafterCache::global()
        .lock()
        .map_err(|_| candle_core::Error::Msg("batched multi-drafter cache poisoned".into()))?
        .put_back(key, entry);
    res?;
    let total_words = n * count;
    let mut pinned = pinned_arc
        .lock()
        .map_err(|_| candle_core::Error::Msg("drafter pinned stage poisoned".into()))?;
    pinned.queue_readback(&drafts_out, total_words, &device)?;
    for req in reqs.iter_mut() {
        req.state.commit_append(req.first_pos, req.tap_len);
    }
    let flat = pinned.finish_readback(total_words)?;
    let rows = flat.chunks_exact(count).map(|c| c.to_vec()).collect();
    Ok(rows)
}

#[cfg(feature = "v100")]
fn batched_propose_multi_sampled<F>(
    args: BatchedRoundArgs<'_, '_, '_>,
    sampled: &[(SampleDraftSpec, [f32; DRAFTS])],
    mut head_cands: F,
) -> Result<Vec<SampledDrafts>>
where
    F: FnMut(&Tensor) -> Result<HeadCandidates>,
{
    use crate::v100::glm5_drafter_select::{
        pack_sampled_drafter_out_into, selector_walk_multi_sampled_into, MultiSampledWalkOut,
        MultiSelectorInputs,
    };
    let BatchedRoundArgs {
        ops,
        w,
        reqs,
        tap_tensors,
        mask_embed,
        count,
    } = args;
    let n = reqs.len();
    let key = batched_drafter_key(w, reqs, BatchedDrafterMode::Sampled(count as u8))?;
    let device = mask_embed.device().clone();
    let (mut entry, evicted) = BatchedDrafterCache::global()
        .lock()
        .map_err(|_| candle_core::Error::Msg("batched multi-drafter cache poisoned".into()))?
        .take_or_prepare(key, &device)?;
    if !evicted.is_empty() {
        drop(evicted);
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(&device, 0);
    }
    load_batched_drafter_entry(&entry, reqs, Some(sampled), tap_tensors, mask_embed)?;
    let (taps_b, embeds_b, scalars_b, anchors_b, specs_b, uniforms_b) = (
        entry.taps.clone(),
        entry.embeds.clone(),
        entry.scalars.clone(),
        entry.anchors.clone(),
        entry.specs.clone(),
        entry.uniforms.clone(),
    );
    let drafts_b = entry.drafts_out.clone().expect("sampled drafts_out");
    let probs_b = entry.probs_out.clone().expect("sampled probs_out");
    let packed_b = entry.packed_out.clone().expect("sampled packed_out");
    let eps = ops.eps();
    let res = run_batched_stage(&mut entry.stage, &device, || {
        let out_cat = batched_drafter_hidden_body(&taps_b, &embeds_b, &scalars_b, reqs, w, eps)?;
        let draft_slices: Vec<Tensor> = (0..n)
            .map(|i| out_cat.narrow(0, i * BLOCK_ROWS + 1, count))
            .collect::<Result<Vec<_>>>()?;
        let cat_draft = Tensor::cat(&draft_slices, 0)?.contiguous()?;
        let cands = chunked_head_cands(&cat_draft, &mut head_cands)?;
        let all_g = drafter_tc_linear(&w.hidden_projection, &cat_draft, None, DType::F32)?;
        let all_vals = if cands.vals.dtype() == DType::F32 {
            cands.vals.contiguous()?
        } else {
            cands.vals.to_dtype(DType::F32)?.contiguous()?
        };
        let all_ids = cands.ids.contiguous()?;
        selector_walk_multi_sampled_into(
            &MultiSelectorInputs {
                vals: &all_vals,
                ids: &all_ids,
                g: &all_g,
                pred: &w.pred_codebook,
                succ: &w.succ_codebook,
                anchors: &anchors_b,
            },
            &specs_b,
            &uniforms_b,
            n,
            count,
            MultiSampledWalkOut {
                drafts: &drafts_b,
                probs: &probs_b,
            },
        )?;
        pack_sampled_drafter_out_into(&drafts_b, &all_ids, &probs_b, &packed_b)
    });
    let packed_out = entry.packed_out.clone().expect("sampled packed_out");
    let pinned_arc = Arc::clone(&entry.pinned);
    BatchedDrafterCache::global()
        .lock()
        .map_err(|_| candle_core::Error::Msg("batched multi-drafter cache poisoned".into()))?
        .put_back(key, entry);
    res?;

    let drafts_elems = n * count;
    let cand_elems = drafts_elems * CANDIDATES;
    let total_packed = drafts_elems + 2 * cand_elems;
    let mut pinned = pinned_arc
        .lock()
        .map_err(|_| candle_core::Error::Msg("drafter pinned stage poisoned".into()))?;
    pinned.queue_readback(&packed_out, total_packed, &device)?;
    for req in reqs.iter_mut() {
        req.state.commit_append(req.first_pos, req.tap_len);
    }
    let packed_host = pinned.finish_readback(total_packed)?;
    let drafts_slice = &packed_host[..drafts_elems];
    let ids_slice = &packed_host[drafts_elems..(drafts_elems + cand_elems)];
    let probs_slice = &packed_host[(drafts_elems + cand_elems)..];
    let mut out = Vec::with_capacity(n);
    for (i, req) in reqs.iter().enumerate() {
        let k = req.count;
        let d_base = i * count;
        let row_base = d_base * CANDIDATES;
        let row_end = row_base + k * CANDIDATES;
        out.push(SampledDrafts {
            drafts: drafts_slice[d_base..(d_base + k)].to_vec(),
            cand_ids: ids_slice[row_base..row_end].to_vec(),
            cand_probs: probs_slice[row_base..row_end]
                .iter()
                .copied()
                .map(f32::from_bits)
                .collect(),
            width: CANDIDATES,
        });
    }
    Ok(out)
}

#[cfg(feature = "v100")]
fn select_multi_sampled_gpu(
    w: &super::drafter::weights::DrafterWeights,
    cat_draft: &Tensor,
    all_cands: &HeadCandidates,
    reqs: &[MultiDraftReq<'_>],
    sampled: &[(SampleDraftSpec, [f32; DRAFTS])],
) -> Result<Vec<SampledDrafts>> {
    use crate::v100::glm5_drafter_select::{
        selector_walk_multi_sampled, MultiSelectorInputs, SAMPLE_SPEC_FIELDS,
    };
    let n = reqs.len();
    let dev = cat_draft.device();
    let max_count = reqs.iter().map(|r| r.count).max().unwrap_or(0);
    let uniform_count = reqs.iter().all(|r| r.count == max_count);
    let h = if matches!(cat_draft.dtype(), DType::F16 | DType::F32) {
        cat_draft.contiguous()?
    } else {
        cat_draft.to_dtype(DType::F16)?.contiguous()?
    };
    let all_g_raw = drafter_tc_linear(&w.hidden_projection, &h, None, DType::F32)?;
    let vals_raw = if all_cands.vals.dtype() == DType::F32 {
        all_cands.vals.contiguous()?
    } else {
        all_cands.vals.to_dtype(DType::F32)?.contiguous()?
    };
    let ids_raw = all_cands.ids.contiguous()?;

    let (vals_in, ids_in, g_in) = if uniform_count {
        (vals_raw, ids_raw, all_g_raw)
    } else {
        let mut v_parts = Vec::with_capacity(2 * n);
        let mut i_parts = Vec::with_capacity(2 * n);
        let mut g_parts = Vec::with_capacity(2 * n);
        let g_dim = all_g_raw.dim(1)?;
        let mut off = 0usize;
        for req in reqs {
            v_parts.push(vals_raw.narrow(0, off, req.count)?);
            i_parts.push(ids_raw.narrow(0, off, req.count)?);
            g_parts.push(all_g_raw.narrow(0, off, req.count)?);
            off += req.count;
            let pad = max_count - req.count;
            if pad > 0 {
                v_parts.push(Tensor::zeros((pad, CANDIDATES), DType::F32, dev)?);
                i_parts.push(Tensor::zeros((pad, CANDIDATES), DType::U32, dev)?);
                g_parts.push(Tensor::zeros((pad, g_dim), DType::F32, dev)?);
            }
        }
        (
            Tensor::cat(&v_parts, 0)?.contiguous()?,
            Tensor::cat(&i_parts, 0)?.contiguous()?,
            Tensor::cat(&g_parts, 0)?.contiguous()?,
        )
    };

    let anchors_vec: Vec<u32> = reqs.iter().map(|r| r.anchor).collect();
    let anchors_dev = Tensor::from_vec(anchors_vec, n, dev)?;
    let mut spec_vec = Vec::with_capacity(n * SAMPLE_SPEC_FIELDS);
    let mut unif_vec = Vec::with_capacity(n * DRAFTS);
    for (spec, uniforms) in sampled {
        spec_vec.push(spec.inverse_temperature);
        spec_vec.push(spec.top_k as f32);
        spec_vec.push(spec.top_p);
        spec_vec.push(spec.min_p);
        unif_vec.extend_from_slice(uniforms);
    }
    let specs_dev = Tensor::from_vec(spec_vec, (n, SAMPLE_SPEC_FIELDS), dev)?;
    let uniforms_dev = Tensor::from_vec(unif_vec, (n, DRAFTS), dev)?;
    let (drafts_dev, probs_dev) = selector_walk_multi_sampled(
        &MultiSelectorInputs {
            vals: &vals_in,
            ids: &ids_in,
            g: &g_in,
            pred: &w.pred_codebook,
            succ: &w.succ_codebook,
            anchors: &anchors_dev,
        },
        &specs_dev,
        &uniforms_dev,
        n,
        max_count,
    )?;

    let drafts_elems = n * max_count;
    let cand_elems = drafts_elems * CANDIDATES;
    let total_packed = drafts_elems + 2 * cand_elems;
    // Safety: pack_sampled_drafter_out_into writes every element before readback.
    let packed_dev = unsafe { Tensor::empty(total_packed, DType::U32, dev)? };
    crate::v100::glm5_drafter_select::pack_sampled_drafter_out_into(
        &drafts_dev,
        &ids_in,
        &probs_dev,
        &packed_dev,
    )?;
    let pinned_arc = BatchedDrafterCache::global()
        .lock()
        .map_err(|_| candle_core::Error::Msg("batched multi-drafter cache poisoned".into()))?
        .pinned_for(dev)?;
    let packed_host = {
        let mut pinned = pinned_arc
            .lock()
            .map_err(|_| candle_core::Error::Msg("drafter pinned stage poisoned".into()))?;
        pinned.queue_readback(&packed_dev, total_packed, dev)?;
        pinned.finish_readback(total_packed)?
    };
    let drafts_slice = &packed_host[..drafts_elems];
    let ids_slice = &packed_host[drafts_elems..(drafts_elems + cand_elems)];
    let probs_slice = &packed_host[(drafts_elems + cand_elems)..];
    let mut out = Vec::with_capacity(n);
    for (i, req) in reqs.iter().enumerate() {
        let k = req.count;
        let d_base = i * max_count;
        let row_base = d_base * CANDIDATES;
        let row_end = row_base + k * CANDIDATES;
        out.push(SampledDrafts {
            drafts: drafts_slice[d_base..(d_base + k)].to_vec(),
            cand_ids: ids_slice[row_base..row_end].to_vec(),
            cand_probs: probs_slice[row_base..row_end]
                .iter()
                .copied()
                .map(f32::from_bits)
                .collect(),
            width: CANDIDATES,
        });
    }
    Ok(out)
}

fn append_multi_context<O: DrafterOps>(
    ops: &O,
    w: &super::drafter::weights::DrafterWeights,
    reqs: &mut [MultiDraftReq<'_>],
    packed_taps: &[Tensor],
) -> Result<()> {
    let mut cat_parts = Vec::with_capacity(reqs.len());
    let mut positions = Vec::with_capacity(reqs.len());
    for (req, taps) in reqs.iter().zip(packed_taps.iter()) {
        let rows = req.state.check_append(taps, req.first_pos)?;
        positions.push((rows, ops.context_pos(req.first_pos, rows)?));
        cat_parts.push(taps);
    }
    let all_taps = if cat_parts.len() == 1 {
        cat_parts[0].clone()
    } else {
        Tensor::cat(&cat_parts, 0)?
    };
    let local_taps = if w.tp.world > 1 {
        all_taps
            .narrow(1, w.tp.rank * w.tp.tap_width, w.tp.tap_width)?
            .contiguous()?
    } else {
        all_taps
    };
    let ctx = w.all_reduce(&ops.linear(&local_taps, &w.fc)?)?;
    let cn = ops.rms_norm(&ctx, &w.hidden_norm)?;
    for (l, layer) in w.layers.iter().enumerate() {
        let kv_all = ops.linear(&cn, &layer.kv)?;
        let mut row_off = 0usize;
        for (req, (rows, pos)) in reqs.iter().zip(positions.iter()) {
            let kv_b = kv_all.narrow(0, row_off, *rows)?.contiguous()?;
            ops.kv_store(
                &kv_b,
                &layer.k_norm,
                &req.state.rings()[l],
                req.first_pos,
                pos,
            )?;
            row_off += *rows;
        }
    }
    for (req, (rows, _)) in reqs.iter_mut().zip(positions.into_iter()) {
        req.state.commit_append(req.first_pos, rows);
    }
    Ok(())
}

fn block_hidden_multi<O: DrafterOps>(
    ops: &O,
    w: &super::drafter::weights::DrafterWeights,
    reqs: &[MultiDraftReq<'_>],
    mask_embed: &Tensor,
) -> Result<Vec<Tensor>> {
    let n = reqs.len();
    let mut works = Vec::with_capacity(n);
    for req in reqs {
        let last_pos = req.state.next_pos() - 1;
        req.state.check_block(last_pos)?;
        works.push(MultiSlotBlockWork {
            pos: ops.block_pos(req.state, last_pos + 1)?,
            r: block_embeds(&req.anchor_embed, mask_embed)?,
        });
    }
    for (l, layer) in w.layers.iter().enumerate() {
        let mut attn_coeffs = Vec::with_capacity(n);
        let mut attn_outs = Vec::with_capacity(n);
        for (req, work) in reqs.iter().zip(works.iter()) {
            let x = ops.rms_norm(&work.r, &layer.input_norm)?;
            let coeff = ops.linear(&x, &layer.attn_conv.proj)?;
            let x = ops.conv(&x, &coeff, &layer.attn_conv, Side::Pre)?;
            let qkv = ops.linear(&x, &layer.qkv)?;
            let (q, k, v) = ops.qkv_split(&qkv, &layer.q_norm, &layer.k_norm, &work.pos)?;
            let o = ops.attention(&q, &k, &v, &req.state.rings()[l], &work.pos)?;
            attn_outs.push(ops.linear(&o, &layer.o)?);
            attn_coeffs.push(coeff);
        }
        let o_cat = Tensor::cat(&attn_outs, 0)?;
        let o_red = w.all_reduce(&o_cat)?;
        for (i, (work, coeff)) in works.iter_mut().zip(attn_coeffs.iter()).enumerate() {
            let o_b = o_red.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            work.r = ops.conv_add(&o_b, coeff, &layer.attn_conv, &work.r)?;
        }

        let mut mlp_coeffs = Vec::with_capacity(n);
        let mut mlp_outs = Vec::with_capacity(n);
        for work in works.iter() {
            let x = ops.rms_norm(&work.r, &layer.post_norm)?;
            let coeff = ops.linear(&x, &layer.mlp_conv.proj)?;
            let x = ops.conv(&x, &coeff, &layer.mlp_conv, Side::Pre)?;
            let gu = ops.linear(&x, &layer.gate_up)?;
            mlp_outs.push(ops.mlp_down(&gu, &layer.down)?);
            mlp_coeffs.push(coeff);
        }
        let y_cat = Tensor::cat(&mlp_outs, 0)?;
        let y_red = w.all_reduce(&y_cat)?;
        for (i, (work, coeff)) in works.iter_mut().zip(mlp_coeffs.iter()).enumerate() {
            let y_b = y_red.narrow(0, i * BLOCK_ROWS, BLOCK_ROWS)?.contiguous()?;
            work.r = ops.conv_add(&y_b, coeff, &layer.mlp_conv, &work.r)?;
        }
    }
    works
        .into_iter()
        .map(|work| ops.final_norm(&work.r, &w.norm))
        .collect()
}

impl Drafter {
    fn pack_tap_slice(
        &self,
        tap_tensors: &[&Tensor; TAP_LAYERS.len()],
        tap_offset: usize,
        tap_len: usize,
    ) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if self.device.is_cuda() {
            return crate::v100::glm5_drafter::pack_taps_rows(
                tap_tensors,
                tap_offset,
                tap_len,
                None,
            );
        }
        pack_taps_candle(tap_tensors, tap_offset, tap_len)
    }

    pub fn select_tree(
        &self,
        hidden: &Tensor,
        cands: &HeadCandidates,
        anchor: u32,
        count: usize,
    ) -> Result<SpecTreePlan> {
        if !(1..=DRAFTS).contains(&count) {
            candle_core::bail!("drafter select_tree takes 1..={DRAFTS} drafts, got {count}");
        }
        if count < MIN_TREE_SPEC_K {
            return Ok(SpecTreePlan::linear(
                self.select_n(hidden, cands, anchor, count)?,
            ));
        }
        match &self.backend {
            #[cfg(feature = "v100")]
            Backend::Kernels(ops) => {
                check_candidates_for_select(cands, count)?;
                let (primary, lattice) =
                    ops.select_with_lattice(&self.weights, hidden, cands, anchor, count)?;
                let ids = cands.ids.narrow(0, 0, count)?.to_vec2::<u32>()?;
                let (primary_cands, _) = super::drafter::forward::walk(&lattice, &ids);
                build_top2_tree_with_primary(&primary_cands, primary, &lattice, &ids, count)
            }
            Backend::Candle(ops) => {
                let padded = pad_candidates_for_select(cands, count)?;
                let (_drafts, lattice) =
                    ops.select_with_lattice(&self.weights, hidden, &padded, anchor)?;
                let ids = padded.ids.to_vec2::<u32>()?;
                build_top2_tree_from_lattice(&lattice, &ids, count)
            }
        }
    }

    pub fn propose_tree_round_with<F>(
        &self,
        state: &mut DrafterState,
        taps: &Tensor,
        first_pos: usize,
        anchor: u32,
        anchor_embed: &Tensor,
        mask_embed: &Tensor,
        count: usize,
        mut head_cands: F,
    ) -> Result<SpecTreePlan>
    where
        F: FnMut(&Tensor) -> Result<HeadCandidates>,
    {
        if !(1..=DRAFTS).contains(&count) {
            candle_core::bail!("drafter propose_tree_round_with takes 1..={DRAFTS}, got {count}");
        }
        let tap_len = taps.dim(0)?;
        let hidden = if state.exec() == DrafterExec::Graph && tap_len <= BLOCK_ROWS {
            self.round_hidden(state, taps, first_pos, anchor_embed, mask_embed)?
        } else {
            for start in (0..tap_len).step_by(MAX_CONTEXT_ROWS) {
                let len = MAX_CONTEXT_ROWS.min(tap_len - start);
                let part = if start == 0 && len == tap_len {
                    taps.clone()
                } else {
                    taps.narrow(0, start, len)?.contiguous()?
                };
                self.append_context(state, &part, first_pos + start)?;
            }
            let last = state.next_pos() - 1;
            self.block_hidden(state, anchor_embed, mask_embed, last)?
        };
        let draft_hidden = hidden
            .narrow(0, 1, count)?
            .to_dtype(DType::F16)?
            .contiguous()?;
        let cands = head_cands(&draft_hidden)?;
        self.select_tree(&hidden, &cands, anchor, count)
    }

    fn run_multi_round_hiddens<F>(
        &self,
        reqs: &mut [MultiDraftReq<'_>],
        tap_tensors: &[&Tensor; TAP_LAYERS.len()],
        mask_embed: &Tensor,
        mut head_cands: F,
    ) -> Result<(Vec<Tensor>, Tensor, HeadCandidates)>
    where
        F: FnMut(&Tensor) -> Result<HeadCandidates>,
    {
        for req in reqs.iter() {
            if !(1..=DRAFTS).contains(&req.count) {
                candle_core::bail!(
                    "drafter multi round takes 1..={DRAFTS} drafts, got {}",
                    req.count
                );
            }
        }

        #[cfg(feature = "v100")]
        if let Backend::Kernels(ops) = &self.backend {
            let all_graph = (2..=MAX_MULTI_SPEC_SLOTS).contains(&reqs.len())
                && reqs
                    .iter()
                    .all(|r| r.state.exec() == DrafterExec::Graph && r.tap_len <= BLOCK_ROWS);
            if all_graph {
                let hiddens = if crate::v100::enabled() {
                    batched_round_multi(ops, &self.weights, reqs, tap_tensors, mask_embed)?
                } else {
                    super::drafter::graph::round_multi(
                        super::drafter::graph::MultiRoundGraphArgs {
                            ops,
                            w: &self.weights,
                            graphs: &self.multi_graphs,
                            reqs,
                            tap_tensors,
                            mask_embed,
                        },
                    )?
                };
                let mut draft_slices = Vec::with_capacity(reqs.len());
                for (req, hidden) in reqs.iter().zip(hiddens.iter()) {
                    draft_slices.push(
                        hidden
                            .narrow(0, 1, req.count)?
                            .to_dtype(DType::F16)?
                            .contiguous()?,
                    );
                }
                let cat_draft = Tensor::cat(&draft_slices, 0)?;
                let all_cands = chunked_head_cands(&cat_draft, &mut head_cands)?;
                return Ok((hiddens, cat_draft, all_cands));
            }
            let total_tap_rows: usize = reqs.iter().map(|r| r.tap_len).sum();
            let can_batch_eager = crate::v100::enabled()
                && (1..=MAX_MULTI_SPEC_SLOTS).contains(&reqs.len())
                && !(reqs.len() == 1
                    && reqs[0].state.exec() == DrafterExec::Graph
                    && reqs[0].tap_len <= BLOCK_ROWS)
                && total_tap_rows > 0
                && total_tap_rows <= crate::v100::glm5_drafter::LINEAR_MAX_ROWS
                && reqs.iter().all(|r| r.tap_len > 0);
            if can_batch_eager {
                let hiddens =
                    append_and_block_multi_v100(ops, &self.weights, reqs, tap_tensors, mask_embed)?;
                let mut draft_slices = Vec::with_capacity(reqs.len());
                for (req, hidden) in reqs.iter().zip(hiddens.iter()) {
                    draft_slices.push(
                        hidden
                            .narrow(0, 1, req.count)?
                            .to_dtype(DType::F16)?
                            .contiguous()?,
                    );
                }
                let cat_draft = if draft_slices.len() == 1 {
                    draft_slices[0].clone()
                } else {
                    Tensor::cat(&draft_slices, 0)?
                };
                let all_cands = chunked_head_cands(&cat_draft, &mut head_cands)?;
                return Ok((hiddens, cat_draft, all_cands));
            }
        }

        let mut packed_taps = Vec::with_capacity(reqs.len());
        let mut total_tap_rows = 0usize;
        for req in reqs.iter() {
            let t = self.pack_tap_slice(tap_tensors, req.tap_offset, req.tap_len)?;
            total_tap_rows += req.tap_len;
            packed_taps.push(t);
        }

        #[cfg(feature = "v100")]
        let all_graph = matches!(self.backend, Backend::Kernels(_))
            && reqs
                .iter()
                .all(|r| r.state.exec() == DrafterExec::Graph && r.tap_len <= BLOCK_ROWS);
        #[cfg(not(feature = "v100"))]
        let all_graph = false;

        let hiddens = if all_graph {
            let mut hs = Vec::with_capacity(reqs.len());
            for (req, taps) in reqs.iter_mut().zip(packed_taps.iter()) {
                hs.push(self.round_hidden(
                    req.state,
                    taps,
                    req.first_pos,
                    &req.anchor_embed,
                    mask_embed,
                )?);
            }
            hs
        } else if total_tap_rows <= MAX_CONTEXT_ROWS {
            match &self.backend {
                Backend::Candle(ops) => {
                    append_multi_context(ops, &self.weights, reqs, &packed_taps)?;
                    block_hidden_multi(ops, &self.weights, reqs, mask_embed)?
                }
                #[cfg(feature = "v100")]
                Backend::Kernels(ops) => {
                    append_multi_context(ops, &self.weights, reqs, &packed_taps)?;
                    block_hidden_multi(ops, &self.weights, reqs, mask_embed)?
                }
            }
        } else {
            let mut hs = Vec::with_capacity(reqs.len());
            for (req, taps) in reqs.iter_mut().zip(packed_taps.iter()) {
                for start in (0..req.tap_len).step_by(MAX_CONTEXT_ROWS) {
                    let len = MAX_CONTEXT_ROWS.min(req.tap_len - start);
                    let part = taps.narrow(0, start, len)?.contiguous()?;
                    self.append_context(req.state, &part, req.first_pos + start)?;
                }
                let last = req.state.next_pos() - 1;
                hs.push(self.block_hidden(req.state, &req.anchor_embed, mask_embed, last)?);
            }
            hs
        };

        let mut draft_slices = Vec::with_capacity(reqs.len());
        for (req, hidden) in reqs.iter().zip(hiddens.iter()) {
            draft_slices.push(
                hidden
                    .narrow(0, 1, req.count)?
                    .to_dtype(DType::F16)?
                    .contiguous()?,
            );
        }
        let cat_draft = if draft_slices.len() == 1 {
            draft_slices[0].clone()
        } else {
            Tensor::cat(&draft_slices, 0)?
        };
        #[cfg(feature = "v100")]
        let all_cands = chunked_head_cands(&cat_draft, &mut head_cands)?;
        #[cfg(not(feature = "v100"))]
        let all_cands = head_cands(&cat_draft)?;
        Ok((hiddens, cat_draft, all_cands))
    }

    pub fn propose_multi_rounds_with<F>(
        &self,
        reqs: &mut [MultiDraftReq<'_>],
        tap_tensors: &[&Tensor; TAP_LAYERS.len()],
        mask_embed: &Tensor,
        head_cands: F,
    ) -> Result<Vec<Vec<u32>>>
    where
        F: FnMut(&Tensor) -> Result<HeadCandidates>,
    {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "v100")]
        if let Backend::Kernels(ops) = &self.backend {
            let max_count = reqs.iter().map(|r| r.count).max().unwrap_or(0);
            if (2..=MAX_MULTI_SPEC_SLOTS).contains(&reqs.len())
                && (1..=DRAFTS).contains(&max_count)
                && reqs.iter().all(|r| {
                    r.count >= 1 && r.state.exec() == DrafterExec::Graph && r.tap_len <= BLOCK_ROWS
                })
            {
                let mut out = if crate::v100::enabled() {
                    batched_propose_multi_greedy(
                        BatchedRoundArgs {
                            ops,
                            w: &self.weights,
                            reqs,
                            tap_tensors,
                            mask_embed,
                            count: max_count,
                        },
                        head_cands,
                    )?
                } else {
                    super::drafter::graph::propose_multi_greedy(
                        super::drafter::graph::MultiRoundGraphArgs {
                            ops,
                            w: &self.weights,
                            graphs: &self.multi_graphs,
                            reqs,
                            tap_tensors,
                            mask_embed,
                        },
                        max_count,
                        head_cands,
                    )?
                };
                for (drafts, req) in out.iter_mut().zip(reqs.iter()) {
                    drafts.truncate(req.count);
                }
                return Ok(out);
            }
        }
        let (hiddens, cat_draft, all_cands) =
            self.run_multi_round_hiddens(reqs, tap_tensors, mask_embed, head_cands)?;
        #[cfg(feature = "v100")]
        if let Backend::Kernels(ops) = &self.backend {
            let total_rows: usize = reqs.iter().map(|r| r.count).sum();
            check_multi_candidates_for_select(&all_cands, total_rows)?;
            let slots: Vec<(u32, usize)> = reqs.iter().map(|r| (r.anchor, r.count)).collect();
            return ops.select_multi_greedy(&self.weights, &cat_draft, &all_cands, &slots);
        }
        let _ = cat_draft;
        let mut row_off = 0usize;
        let mut out = Vec::with_capacity(reqs.len());
        for (req, hidden) in reqs.iter().zip(hiddens.iter()) {
            let slot_cands = HeadCandidates {
                vals: all_cands.vals.narrow(0, row_off, req.count)?.contiguous()?,
                ids: all_cands.ids.narrow(0, row_off, req.count)?.contiguous()?,
            };
            row_off += req.count;
            out.push(self.select_n(hidden, &slot_cands, req.anchor, req.count)?);
        }
        Ok(out)
    }

    pub fn propose_multi_sampled_rounds_with<F>(
        &self,
        reqs: &mut [MultiDraftReq<'_>],
        sampled: &[(SampleDraftSpec, [f32; DRAFTS])],
        tap_tensors: &[&Tensor; TAP_LAYERS.len()],
        mask_embed: &Tensor,
        head_cands: F,
    ) -> Result<Vec<SampledDrafts>>
    where
        F: FnMut(&Tensor) -> Result<HeadCandidates>,
    {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() != sampled.len() {
            candle_core::bail!(
                "drafter propose_multi_sampled_rounds_with got {} reqs and {} sample specs",
                reqs.len(),
                sampled.len()
            );
        }
        #[cfg(feature = "v100")]
        if let Backend::Kernels(ops) = &self.backend {
            let max_count = reqs.iter().map(|r| r.count).max().unwrap_or(0);
            let min_slots = if crate::v100::enabled() { 1 } else { 2 };
            if (min_slots..=MAX_MULTI_SPEC_SLOTS).contains(&reqs.len())
                && (1..=DRAFTS).contains(&max_count)
                && reqs.iter().all(|r| {
                    r.count >= 1 && r.state.exec() == DrafterExec::Graph && r.tap_len <= BLOCK_ROWS
                })
            {
                if crate::v100::enabled() {
                    return batched_propose_multi_sampled(
                        BatchedRoundArgs {
                            ops,
                            w: &self.weights,
                            reqs,
                            tap_tensors,
                            mask_embed,
                            count: max_count,
                        },
                        sampled,
                        head_cands,
                    );
                }
                let (flat_lat, all_ids) = super::drafter::graph::propose_multi_lattices(
                    super::drafter::graph::MultiRoundGraphArgs {
                        ops,
                        w: &self.weights,
                        graphs: &self.multi_graphs,
                        reqs,
                        tap_tensors,
                        mask_embed,
                    },
                    max_count,
                    head_cands,
                )?;
                let mut out = Vec::with_capacity(reqs.len());
                for (i, (req, (spec, uniforms))) in reqs.iter().zip(sampled.iter()).enumerate() {
                    let base = i * max_count;
                    let lat_slice = &flat_lat[base..base + req.count];
                    let ids_slice = &all_ids[base..base + req.count];
                    out.push(sample_lattice_walk(
                        lat_slice,
                        ids_slice,
                        req.count,
                        *spec,
                        &uniforms[..req.count],
                    )?);
                }
                return Ok(out);
            }
        }
        let (hiddens, cat_draft, all_cands) =
            self.run_multi_round_hiddens(reqs, tap_tensors, mask_embed, head_cands)?;
        #[cfg(feature = "v100")]
        if let Backend::Kernels(ops) = &self.backend {
            let total_rows: usize = reqs.iter().map(|r| r.count).sum();
            check_multi_candidates_for_select(&all_cands, total_rows)?;
            if crate::v100::enabled()
                && reqs.len() <= crate::v100::glm5_drafter_select::MAX_MULTI_SLOTS
            {
                return select_multi_sampled_gpu(
                    &self.weights,
                    &cat_draft,
                    &all_cands,
                    reqs,
                    sampled,
                );
            }
            let slots: Vec<(u32, usize)> = reqs.iter().map(|r| (r.anchor, r.count)).collect();
            let lattices =
                ops.select_multi_lattices(&self.weights, &cat_draft, &all_cands, &slots)?;
            let all_ids = all_cands.ids.to_vec2::<u32>()?;
            let mut row_off = 0usize;
            let mut out = Vec::with_capacity(reqs.len());
            for ((req, lattice), (spec, uniforms)) in
                reqs.iter().zip(lattices.iter()).zip(sampled.iter())
            {
                let ids_slice = &all_ids[row_off..row_off + req.count];
                row_off += req.count;
                out.push(sample_lattice_walk(
                    lattice,
                    ids_slice,
                    req.count,
                    *spec,
                    &uniforms[..req.count],
                )?);
            }
            return Ok(out);
        }
        let _ = cat_draft;
        let all_ids = all_cands.ids.to_vec2::<u32>()?;
        let mut row_off = 0usize;
        let mut out = Vec::with_capacity(reqs.len());
        for ((req, hidden), (spec, uniforms)) in reqs.iter().zip(hiddens.iter()).zip(sampled.iter())
        {
            let slot_cands = HeadCandidates {
                vals: all_cands.vals.narrow(0, row_off, req.count)?.contiguous()?,
                ids: all_cands.ids.narrow(0, row_off, req.count)?.contiguous()?,
            };
            let pre_ids = &all_ids[row_off..row_off + req.count];
            row_off += req.count;
            out.push(self.select_sampled_with_ids(
                SelectSampledArgs {
                    hidden,
                    cands: &slot_cands,
                    anchor: req.anchor,
                    count: req.count,
                    spec: *spec,
                    uniforms: &uniforms[..req.count],
                },
                Some(pre_ids),
            )?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use candle_core::{Device, Tensor};
    use mistralrs_quant::{Comm, Id, ShardedSafeTensors};

    use super::*;
    use crate::models::glm5_next::{
        config::{Glm5NextConfig, Glm5NextKvFormat, Glm5NextLayerType},
        drafter::HIDDEN,
        model::tests::{tiny_config, tiny_tensors, TinyWeights},
        stage::Glm5NextStageIn,
    };

    fn synthetic_lattice(margins: &[f32]) -> (Vec<Vec<Vec<f32>>>, Vec<Vec<u32>>) {
        let mut lattice = vec![vec![vec![-10.0f32; CANDIDATES]; CANDIDATES]; DRAFTS];
        let mut ids = vec![vec![0u32; CANDIDATES]; DRAFTS];
        for step in 0..DRAFTS {
            for c in 0..CANDIDATES {
                ids[step][c] = ((step + 1) * 100 + c) as u32;
            }
            let margin = margins.get(step).copied().unwrap_or(5.0);
            for p in 0..CANDIDATES {
                if p == 0 || p == 1 {
                    lattice[step][p][0] = 10.0;
                    lattice[step][p][1] = 10.0 - margin;
                } else {
                    lattice[step][p][2] = 9.0;
                    lattice[step][p][3] = 7.0;
                }
            }
        }
        lattice[1][0][1] = 10.0 - margins[1];
        lattice[2][1][3] = 12.0;
        lattice[3][3][4] = 12.0;
        lattice[4][4][5] = 12.0;
        lattice[5][5][6] = 12.0;
        lattice[6][6][7] = 12.0;
        (lattice, ids)
    }

    fn tiny_hybrid_config() -> Glm5NextConfig {
        let mut cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        cfg.vocab_size = 48;
        cfg.max_position_embeddings = 128;
        cfg
    }

    fn build_tiny_model(cfg: &Glm5NextConfig, dev: &Device) -> Result<Glm5NextModel> {
        let tensors = tiny_tensors(cfg, dev, TinyWeights::Random)?;
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comm = Arc::new(Comm::from_device(Id::new(), dev, 0, 1)?);
        Glm5NextModel::new(cfg, vb, &comm, DType::F32)
    }

    #[test]
    fn spec_tree_mode_parses_auto_and_off() {
        assert_eq!(parse_spec_tree_mode(None), SpecTreeMode::Off);
        assert_eq!(parse_spec_tree_mode(Some("auto")), SpecTreeMode::Auto);
        assert_eq!(parse_spec_tree_mode(Some("on")), SpecTreeMode::Auto);
        assert_eq!(parse_spec_tree_mode(Some("tree")), SpecTreeMode::Auto);
        assert_eq!(parse_spec_tree_mode(Some("1")), SpecTreeMode::Auto);
        assert_eq!(parse_spec_tree_mode(Some("true")), SpecTreeMode::Auto);
        assert_eq!(parse_spec_tree_mode(Some("off")), SpecTreeMode::Off);
        assert_eq!(parse_spec_tree_mode(Some("OFF")), SpecTreeMode::Off);
        assert_eq!(parse_spec_tree_mode(Some("0")), SpecTreeMode::Off);
        assert_eq!(parse_spec_tree_mode(Some("false")), SpecTreeMode::Off);
    }

    #[cfg(feature = "v100")]
    #[test]
    fn compact_copy_truncates_backing_storage_to_logical_slice() -> Result<()> {
        let big = Tensor::arange(0f32, 1024f32, &Device::Cpu)?.reshape((64, 16))?;
        let slice = big.narrow(0, 0, 2)?;
        let compact = compact_copy(&slice)?;
        assert_eq!(compact.dims(), &[2, 16]);
        let (storage, _) = compact.storage_and_layout();
        let candle_core::Storage::Cpu(cpu) = &*storage else {
            unreachable!();
        };
        assert_eq!(cpu.as_slice::<f32>()?.len(), 32);
        assert_eq!(compact.to_vec2::<f32>()?, slice.to_vec2::<f32>()?);
        Ok(())
    }

    #[test]
    fn build_top2_tree_forks_at_smallest_margin_and_stays_within_16_rows() -> Result<()> {
        let (lattice, ids) = synthetic_lattice(&[4.0, 0.25, 2.0, 3.5, 5.0, 5.0, 5.0]);
        let plan = build_top2_tree_from_lattice(&lattice, &ids, DRAFTS)?;
        assert_eq!(plan.primary.len(), 7);
        assert_eq!(plan.fork_parent, Some(1));
        assert_eq!(plan.secondary.len(), 6);
        assert_eq!(plan.total_rows(), 14);
        assert!(plan.total_rows() <= MAX_TREE_VERIFY_ROWS);
        assert_eq!(plan.secondary[0], ids[1][1]);
        assert_eq!(plan.secondary[1], ids[2][3]);
        assert_ne!(plan.secondary[0], plan.primary[1]);
        Ok(())
    }

    #[test]
    fn tree_ancestor_mask_isolates_primary_and_secondary_branches() -> Result<()> {
        let plan = SpecTreePlan {
            primary: vec![10, 11, 12, 13, 14, 15, 16],
            fork_parent: Some(2),
            secondary: vec![20, 21, 22, 23, 24],
        };
        let mask = plan.tree_mask();
        assert_eq!(mask[0], 0b1);
        assert_eq!(mask[2], 0b111);
        assert_eq!(mask[7], 0b1111_1111);
        assert_eq!(mask[8], 0b111 | (1 << 8));
        assert_eq!(mask[12], 0b111 | (0b1_1111 << 8));
        for pri_node in 3..=7 {
            assert_eq!((mask[12] >> pri_node) & 1, 0);
        }
        for sec_node in 8..=12 {
            assert_eq!((mask[7] >> sec_node) & 1, 0);
        }
        Ok(())
    }

    #[test]
    fn verify_tree_longest_path_selects_winning_branch_and_emits_bonus() -> Result<()> {
        let plan = SpecTreePlan {
            primary: vec![10, 11, 12, 13, 14, 15, 16],
            fork_parent: Some(2),
            secondary: vec![22, 23, 24, 25, 26],
        };
        let greedy = vec![10, 11, 22, 90, 91, 92, 93, 94, 23, 24, 99, 88, 87];
        let out = verify_tree_longest_path(&plan, &greedy)?;
        assert!(out.used_secondary);
        assert_eq!(out.accepted_drafts, 5);
        assert_eq!(out.accepted_nodes, vec![0, 1, 2, 8, 9, 10]);
        assert_eq!(out.emitted_tokens, vec![10, 11, 22, 23, 24, 99]);

        let greedy_pri = vec![10, 11, 12, 13, 14, 15, 77, 88, 90, 91, 92, 93, 94];
        let out_pri = verify_tree_longest_path(&plan, &greedy_pri)?;
        assert!(!out_pri.used_secondary);
        assert_eq!(out_pri.accepted_drafts, 6);
        assert_eq!(out_pri.accepted_nodes, vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(out_pri.emitted_tokens, vec![10, 11, 12, 13, 14, 15, 77]);
        Ok(())
    }

    #[test]
    fn tree_wire_roundtrip_and_tap_compaction_preserve_rows() -> Result<()> {
        let plan = SpecTreePlan {
            primary: vec![1, 2, 3, 4, 5, 6, 7],
            fork_parent: Some(1),
            secondary: vec![12, 13, 14, 15, 16, 17],
        };
        let wire = encode_tree_wire(&plan);
        let decoded = decode_tree_wire(&wire, DRAFTS)?;
        assert_eq!(decoded, plan);

        let dev = Device::Cpu;
        let rows = 14usize;
        let mut raw = vec![0.0f32; rows * HIDDEN];
        for r in 0..rows {
            for c in 0..HIDDEN {
                raw[r * HIDDEN + c] = (r * 10 + (c % 7)) as f32;
            }
        }
        let tap = Tensor::from_vec(raw, (rows, HIDDEN), &dev)?.to_dtype(DType::F16)?;
        let compacted = compact_tap_rows(&tap, &[0, 1, 8, 9, 10])?;
        assert_eq!(compacted.dims(), &[5, HIDDEN]);
        let vals = compacted.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        assert_eq!(vals[0][0], 0.0);
        assert_eq!(vals[1][0], 10.0);
        assert_eq!(vals[2][0], 80.0);
        assert_eq!(vals[3][0], 90.0);
        assert_eq!(vals[4][0], 100.0);
        Ok(())
    }

    #[test]
    fn multi_slot_batched_verify_and_commit_match_sequential_model() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_hybrid_config();
        let model = build_tiny_model(&cfg, &dev)?;

        let prompts: [&[u32]; 3] = [&[1, 2, 3, 4, 5], &[6, 7, 8], &[9, 10, 11, 12, 13, 14]];
        let verify_blocks: [&[u32]; 3] = [&[15, 16, 17, 18], &[19, 20, 21], &[22, 23, 24, 25, 26]];
        let accepts = [3usize, 1usize, 4usize];

        let mut batched_caches: Vec<Glm5NextCache> = (0..3)
            .map(|_| Glm5NextCache::with_capacity(&cfg, 64, Glm5NextKvFormat::F16))
            .collect::<Result<Vec<_>>>()?;
        let mut ref_caches = batched_caches.clone();

        for i in 0..3 {
            let p = Tensor::from_slice(prompts[i], (1, prompts[i].len()), &dev)?;
            model.forward_stage(Glm5NextStageIn::Ids(&p), &mut batched_caches[i])?;
            model.forward_stage(Glm5NextStageIn::Ids(&p), &mut ref_caches[i])?;
        }

        let mut cat_tokens = Vec::new();
        let mut slices = Vec::new();
        for blk in &verify_blocks {
            slices.push(MultiSlotSlice {
                offset: cat_tokens.len(),
                rows: blk.len(),
            });
            cat_tokens.extend_from_slice(blk);
        }
        let cat_ids = Tensor::from_vec(cat_tokens, (1, 12), &dev)?;
        let (first_two, rest) = batched_caches.split_at_mut(2);
        let (c0, c1) = first_two.split_at_mut(1);
        let mut cache_refs: Vec<&mut Glm5NextCache> = vec![&mut c0[0], &mut c1[0], &mut rest[0]];
        let (stage_out, taps) = model.forward_stage_multi_verify(
            Glm5NextStageIn::Ids(&cat_ids),
            &slices,
            &mut cache_refs,
            &[0, 1],
            VerifyHead::Logits,
        )?;
        assert_eq!(taps.len(), 2);
        let Glm5NextStageOut::Logits(batched_logits) = stage_out else {
            panic!("expected logits");
        };

        for i in 0..3 {
            let mut tmp_cache = ref_caches[i].clone();
            let blk_ids = Tensor::from_slice(verify_blocks[i], (1, verify_blocks[i].len()), &dev)?;
            let Glm5NextStageOut::Logits(seq_logits) = (|| -> Result<Glm5NextStageOut> {
                let mut rows = Vec::new();
                for &tok in verify_blocks[i] {
                    let t = Tensor::from_slice(&[tok], (1, 1), &dev)?;
                    let Glm5NextStageOut::Logits(l) =
                        model.forward_stage(Glm5NextStageIn::Ids(&t), &mut tmp_cache)?
                    else {
                        unreachable!()
                    };
                    rows.push(l);
                }
                let _ = blk_ids;
                Ok(Glm5NextStageOut::Logits(Tensor::cat(&rows, 1)?))
            })()?
            else {
                unreachable!()
            };
            let slice_logits = batched_logits.narrow(1, slices[i].offset, slices[i].rows)?;
            let diff = (&slice_logits - &seq_logits)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-4, "slot {i} verify logits diff {diff}");

            batched_caches[i].commit_multi_slot_verified(accepts[i])?;
            for &tok in &verify_blocks[i][..accepts[i]] {
                let t = Tensor::from_slice(&[tok], (1, 1), &dev)?;
                model.forward_stage(Glm5NextStageIn::Ids(&t), &mut ref_caches[i])?;
            }
            let next_tok = Tensor::from_slice(&[31u32 + i as u32], (1, 1), &dev)?;
            let Glm5NextStageOut::Logits(post_batched) =
                model.forward_stage(Glm5NextStageIn::Ids(&next_tok), &mut batched_caches[i])?
            else {
                unreachable!()
            };
            let Glm5NextStageOut::Logits(post_ref) =
                model.forward_stage(Glm5NextStageIn::Ids(&next_tok), &mut ref_caches[i])?
            else {
                unreachable!()
            };
            let post_diff = (&post_batched - &post_ref)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(post_diff < 1e-4, "slot {i} post-commit diff {post_diff}");
        }
        Ok(())
    }

    #[test]
    fn tree_verify_and_compaction_match_sequential_branch_on_hybrid_model() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_hybrid_config();
        let model = build_tiny_model(&cfg, &dev)?;

        let prompt = [2u32, 4, 6, 8, 10];
        let plan = SpecTreePlan {
            primary: vec![11, 12, 13, 14, 15, 16, 17],
            fork_parent: Some(2),
            secondary: vec![21, 22, 23, 24, 25],
        };
        let last_tok = 9u32;
        let verify_toks = plan.verify_tokens(last_tok);
        assert_eq!(verify_toks.len(), 13);

        let mut tree_cache = Glm5NextCache::with_capacity(&cfg, 64, Glm5NextKvFormat::F16)?;
        let mut ref_pri_cache = tree_cache.clone();
        let mut ref_sec_cache = tree_cache.clone();
        let p_ids = Tensor::from_slice(&prompt, (1, prompt.len()), &dev)?;
        model.forward_stage(Glm5NextStageIn::Ids(&p_ids), &mut tree_cache)?;
        model.forward_stage(Glm5NextStageIn::Ids(&p_ids), &mut ref_pri_cache)?;
        model.forward_stage(Glm5NextStageIn::Ids(&p_ids), &mut ref_sec_cache)?;

        let v_ids = Tensor::from_slice(&verify_toks, (1, verify_toks.len()), &dev)?;
        let (stage_out, _taps) = model.forward_stage_tree_verify(
            Glm5NextStageIn::Ids(&v_ids),
            &mut tree_cache,
            &plan,
            &[0, 1],
            VerifyHead::Logits,
        )?;
        let Glm5NextStageOut::Logits(tree_logits) = stage_out else {
            panic!("expected logits");
        };

        let pri_seq = [last_tok, 11, 12, 13, 14, 15, 16, 17];
        for (idx, &tok) in pri_seq.iter().enumerate() {
            let t = Tensor::from_slice(&[tok], (1, 1), &dev)?;
            let Glm5NextStageOut::Logits(ref_l) =
                model.forward_stage(Glm5NextStageIn::Ids(&t), &mut ref_pri_cache)?
            else {
                unreachable!()
            };
            let tree_l = tree_logits.narrow(1, idx, 1)?;
            let diff = (&tree_l - &ref_l)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-4, "primary node {idx} diff {diff}");
        }

        let sec_nodes = [0usize, 1, 2, 8, 9, 10, 11, 12];
        let sec_seq = [last_tok, 11, 12, 21, 22, 23, 24, 25];
        let mut ref_commit_cache = Glm5NextCache::with_capacity(&cfg, 64, Glm5NextKvFormat::F16)?;
        model.forward_stage(Glm5NextStageIn::Ids(&p_ids), &mut ref_commit_cache)?;
        for (step, (&node, &tok)) in sec_nodes.iter().zip(sec_seq.iter()).enumerate() {
            let t = Tensor::from_slice(&[tok], (1, 1), &dev)?;
            let Glm5NextStageOut::Logits(ref_l) =
                model.forward_stage(Glm5NextStageIn::Ids(&t), &mut ref_sec_cache)?
            else {
                unreachable!()
            };
            if step < 6 {
                model.forward_stage(Glm5NextStageIn::Ids(&t), &mut ref_commit_cache)?;
            }
            let tree_l = tree_logits.narrow(1, node, 1)?;
            let diff = (&tree_l - &ref_l)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-4, "secondary node {node} diff {diff}");
        }

        model.commit_tree_verified(&mut tree_cache, &[0, 1, 2, 8, 9, 10])?;
        assert_eq!(tree_cache.seqlen, prompt.len() + 6);

        for follow in [30u32, 31, 32] {
            let t = Tensor::from_slice(&[follow], (1, 1), &dev)?;
            let Glm5NextStageOut::Logits(post_tree) =
                model.forward_stage(Glm5NextStageIn::Ids(&t), &mut tree_cache)?
            else {
                unreachable!()
            };
            let Glm5NextStageOut::Logits(post_ref) =
                model.forward_stage(Glm5NextStageIn::Ids(&t), &mut ref_commit_cache)?
            else {
                unreachable!()
            };
            let diff = (&post_tree - &post_ref)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-4, "post-tree-commit follow {follow} diff {diff}");
        }
        Ok(())
    }

    #[test]
    fn sparse_topk_reject_and_sample_slots_handles_acceptance_residual_and_bonus() -> Result<()> {
        let dev = Device::Cpu;
        let total_rows = 7usize;
        let mut vals = vec![f32::NEG_INFINITY; total_rows * SPARSE_VERIFY_TOPK];
        let mut ids = vec![0u32; total_rows * SPARSE_VERIFY_TOPK];
        for r in 0..total_rows {
            for c in 0..SPARSE_VERIFY_TOPK {
                ids[r * SPARSE_VERIFY_TOPK + c] = (100 + c) as u32;
            }
        }
        vals[0] = 5.0;
        vals[1] = 4.0;
        vals[SPARSE_VERIFY_TOPK] = 8.0;
        ids[SPARSE_VERIFY_TOPK] = 222;
        vals[SPARSE_VERIFY_TOPK + 1] = 7.0;
        ids[SPARSE_VERIFY_TOPK + 1] = 111;
        vals[2 * SPARSE_VERIFY_TOPK] = 6.0;
        ids[2 * SPARSE_VERIFY_TOPK] = 333;

        for r in 3..7 {
            vals[r * SPARSE_VERIFY_TOPK] = 9.0;
            ids[r * SPARSE_VERIFY_TOPK] = (50 + r) as u32;
            vals[r * SPARSE_VERIFY_TOPK + 1] = 8.0;
            ids[r * SPARSE_VERIFY_TOPK + 1] = (60 + r) as u32;
        }

        let sparse = SparseTopKVerifyOut {
            top_vals: Tensor::from_vec(vals, (total_rows, SPARSE_VERIFY_TOPK), &dev)?,
            top_ids: Tensor::from_vec(ids, (total_rows, SPARSE_VERIFY_TOPK), &dev)?,
        };

        let drafts_0 = [100u32, 999];
        let q_ids_0 = [100u32, 101, 999, 111];
        let q_probs_0 = [0.5f32, 0.5, 0.9, 0.1];
        let acc_u_0 = [0.2f32, 0.5];

        let drafts_1 = [53u32, 54, 55];
        let acc_u_1 = [0.1f32, 0.1, 0.1];

        let outcomes = sparse.reject_and_sample_slots(&[
            SparseVerifySlotSpec {
                row_offset: 0,
                drafts: &drafts_0,
                q_token_ids: Some(&q_ids_0),
                q_probs: Some(&q_probs_0),
                q_width: 2,
                inv_temperature: 1.0,
                top_k: 4,
                top_p: 1.0,
                min_p: 0.0,
                accept_uniforms: &acc_u_0,
                bonus_uniform: 0.05,
            },
            SparseVerifySlotSpec {
                row_offset: 3,
                drafts: &drafts_1,
                q_token_ids: None,
                q_probs: None,
                q_width: 0,
                inv_temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                min_p: 0.05,
                accept_uniforms: &acc_u_1,
                bonus_uniform: 0.99,
            },
        ])?;

        assert_eq!(outcomes.len(), 2);
        assert_eq!(outcomes[0], (1, 111));
        assert_eq!(outcomes[1], (3, 66));
        Ok(())
    }

    #[test]
    fn sparse_topk_from_streams_matches_full_logits_descending_order() -> Result<()> {
        let dev = Device::Cpu;
        let mut cfg = tiny_hybrid_config();
        cfg.vocab_size = 160;
        let model = build_tiny_model(&cfg, &dev)?;
        let mut cache0 = Glm5NextCache::with_capacity(&cfg, 64, Glm5NextKvFormat::F16)?;
        let mut cache1 = cache0.clone();
        let ids = Tensor::from_slice(&[3u32, 7, 11, 15, 19], (1, 5), &dev)?;
        let slices = [
            MultiSlotSlice { offset: 0, rows: 2 },
            MultiSlotSlice { offset: 2, rows: 3 },
        ];
        let mut ref_c0 = cache0.clone();
        let mut ref_c1 = cache1.clone();
        let (streams, _taps) = model.run_multi_verify_streams(
            Glm5NextStageIn::Ids(&ids),
            &slices,
            &mut [&mut cache0, &mut cache1],
            &[0, 1],
            5,
        )?;
        let sparse = model.sparse_topk_from_streams(&streams)?;
        assert_eq!(sparse.top_vals.dims(), &[5, SPARSE_VERIFY_TOPK]);
        assert_eq!(sparse.top_ids.dims(), &[5, SPARSE_VERIFY_TOPK]);

        let (Glm5NextStageOut::Logits(full_logits), _) = model.forward_stage_multi_verify(
            Glm5NextStageIn::Ids(&ids),
            &slices,
            &mut [&mut ref_c0, &mut ref_c1],
            &[0, 1],
            VerifyHead::Logits,
        )?
        else {
            panic!("expected logits");
        };
        let full = full_logits.squeeze(0)?.to_vec2::<f32>()?;
        let top_v = sparse.top_vals.to_vec2::<f32>()?;
        let top_i = sparse.top_ids.to_vec2::<u32>()?;
        for r in 0..5 {
            let mut expected: Vec<(f32, u32)> = full[r]
                .iter()
                .enumerate()
                .map(|(idx, &v)| (v, idx as u32))
                .collect();
            expected.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for k in 0..SPARSE_VERIFY_TOPK {
                assert!((top_v[r][k] - expected[k].0).abs() < 1e-5);
                assert_eq!(top_i[r][k], expected[k].1);
            }
        }
        Ok(())
    }

    #[test]
    fn multi_verify_cache_retains_mixed_slot_microbatches_under_odd_concurrency() {
        assert_eq!(MAX_CACHED_MULTI_VERIFY_GRAPHS, 6);
        let mk_key = |n_slots: u8, epoch0: u64| MultiVerifyKey {
            n_slots,
            head: MultiHeadMode::SparseTopK,
            tap_count: 3,
            taps: [8, 16, 22, 0, 0],
            mla: 16u32,
            slots: std::array::from_fn(|i| {
                (i < n_slots as usize).then_some(MultiVerifySlotKey {
                    epoch: epoch0 + i as u64,
                    rows: 4,
                })
            }),
        };

        let mut cache: MultiVerifyCache<u32, usize> = MultiVerifyCache::default();
        let keys: Vec<_> = (0..MAX_CACHED_MULTI_VERIFY_GRAPHS)
            .map(|i| mk_key(((i % MAX_MULTI_SPEC_SLOTS) + 1) as u8, 1 + i as u64 * 10))
            .collect();
        for (i, &k) in keys.iter().enumerate() {
            assert!(cache.take_evicted_for_capture(&k).is_empty());
            cache.insert_lru(k, i);
        }

        // All cached keys stay resident without thrashing.
        for _ in 0..4 {
            for (i, &k) in keys.iter().enumerate() {
                assert_eq!(cache.get_lru(&k), Some(i));
            }
        }
        // Touch key 0 so key 1 becomes the LRU entry.
        assert_eq!(cache.get_lru(&keys[0]), Some(0));

        let extra = mk_key(8, 999);
        let evicted = cache.take_evicted_for_capture(&extra);
        assert_eq!(evicted, vec![1]);
        cache.insert_lru(extra, 99);
        assert_eq!(cache.get_lru(&keys[0]), Some(0));
        assert_eq!(cache.get_lru(&keys[1]), None);
        assert_eq!(cache.get_lru(&extra), Some(99));
    }

    #[test]
    fn batched_drafter_lru_retains_mixed_slot_microbatches_without_thrashing() {
        assert_eq!(MAX_CACHED_BATCHED_DRAFTER_GRAPHS, 8);
        let mk_key = |n_slots: u8, s0: u64| BatchedDrafterKey {
            drafter_ptr: 0xdead_beef,
            n_slots,
            mode: BatchedDrafterMode::Sampled(3),
            state_ids: std::array::from_fn(|i| {
                if i < n_slots as usize {
                    s0 + i as u64
                } else {
                    0
                }
            }),
        };

        let mut lru: BatchedDrafterLru<usize> = BatchedDrafterLru::new();
        let keys: Vec<_> = (0..MAX_CACHED_BATCHED_DRAFTER_GRAPHS)
            .map(|i| {
                mk_key(
                    ((i % (MAX_MULTI_SPEC_SLOTS - 1)) + 2) as u8,
                    1 + i as u64 * 16,
                )
            })
            .collect();
        for (i, &k) in keys.iter().enumerate() {
            assert!(lru.prepare_evictions(&k).is_empty());
            lru.put_back(k, i);
        }

        for _ in 0..4 {
            for (i, &k) in keys.iter().enumerate() {
                let entry = lru.take_hit(&k).expect("key stays resident in LRU");
                assert_eq!(entry, i);
                lru.put_back(k, entry);
            }
        }
        // Touch key 0 so key 1 is oldest.
        let e0 = lru.take_hit(&keys[0]).expect("key 0 hit");
        lru.put_back(keys[0], e0);

        let extra = mk_key(8, 900);
        let evicted = lru.prepare_evictions(&extra);
        assert_eq!(evicted, vec![1]);
        lru.put_back(extra, 99);
        assert!(lru.take_hit(&keys[0]).is_some());
        assert!(lru.take_hit(&keys[1]).is_none());
        assert_eq!(lru.take_hit(&extra), Some(99));
    }

    #[test]
    fn multi_slot_batched_verify_handles_8_slots_with_64_rows() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_hybrid_config();
        let model = build_tiny_model(&cfg, &dev)?;

        let mut batched_caches: Vec<Glm5NextCache> = (0..MAX_MULTI_SPEC_SLOTS)
            .map(|_| Glm5NextCache::with_capacity(&cfg, 64, Glm5NextKvFormat::F16))
            .collect::<Result<Vec<_>>>()?;
        let mut ref_caches = batched_caches.clone();

        let mut verify_blocks = Vec::with_capacity(MAX_MULTI_SPEC_SLOTS);
        let mut accepts = Vec::with_capacity(MAX_MULTI_SPEC_SLOTS);
        for i in 0..MAX_MULTI_SPEC_SLOTS {
            let p_len = 2 + (i % 3);
            let prompt: Vec<u32> = (0..p_len).map(|j| ((i * 5 + j + 1) % 40) as u32).collect();
            let blk: Vec<u32> = (0..MAX_VERIFY_ROWS)
                .map(|j| ((i * 3 + j + 10) % 44) as u32)
                .collect();
            let p_t = Tensor::from_slice(&prompt, (1, p_len), &dev)?;
            model.forward_stage(Glm5NextStageIn::Ids(&p_t), &mut batched_caches[i])?;
            model.forward_stage(Glm5NextStageIn::Ids(&p_t), &mut ref_caches[i])?;
            verify_blocks.push(blk);
            accepts.push(1 + (i % MAX_VERIFY_ROWS));
        }

        let mut cat_tokens = Vec::with_capacity(MAX_MULTI_VERIFY_ROWS);
        let mut slices = Vec::with_capacity(MAX_MULTI_SPEC_SLOTS);
        for blk in &verify_blocks {
            slices.push(MultiSlotSlice {
                offset: cat_tokens.len(),
                rows: blk.len(),
            });
            cat_tokens.extend_from_slice(blk);
        }
        assert_eq!(cat_tokens.len(), MAX_MULTI_VERIFY_ROWS);
        let cat_ids = Tensor::from_vec(cat_tokens, (1, MAX_MULTI_VERIFY_ROWS), &dev)?;
        let (stage_out, taps) = {
            let mut cache_refs: Vec<&mut Glm5NextCache> = batched_caches.iter_mut().collect();
            model.forward_stage_multi_verify(
                Glm5NextStageIn::Ids(&cat_ids),
                &slices,
                &mut cache_refs,
                &[0, 1],
                VerifyHead::Logits,
            )?
        };
        assert_eq!(taps.len(), 2);
        let Glm5NextStageOut::Logits(batched_logits) = stage_out else {
            panic!("expected logits");
        };

        for i in 0..MAX_MULTI_SPEC_SLOTS {
            let mut tmp_cache = ref_caches[i].clone();
            let mut seq_rows = Vec::with_capacity(verify_blocks[i].len());
            for &tok in &verify_blocks[i] {
                let t = Tensor::from_slice(&[tok], (1, 1), &dev)?;
                let Glm5NextStageOut::Logits(l) =
                    model.forward_stage(Glm5NextStageIn::Ids(&t), &mut tmp_cache)?
                else {
                    unreachable!()
                };
                seq_rows.push(l);
            }
            let seq_logits = Tensor::cat(&seq_rows, 1)?;
            let slice_logits = batched_logits.narrow(1, slices[i].offset, slices[i].rows)?;
            let diff = (&slice_logits - &seq_logits)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-4, "8-slot verify slot {i} diff {diff}");

            batched_caches[i].commit_multi_slot_verified(accepts[i])?;
            for &tok in &verify_blocks[i][..accepts[i]] {
                let t = Tensor::from_slice(&[tok], (1, 1), &dev)?;
                model.forward_stage(Glm5NextStageIn::Ids(&t), &mut ref_caches[i])?;
            }
            let next_tok = Tensor::from_slice(&[(30 + i) as u32], (1, 1), &dev)?;
            let Glm5NextStageOut::Logits(post_batched) =
                model.forward_stage(Glm5NextStageIn::Ids(&next_tok), &mut batched_caches[i])?
            else {
                unreachable!()
            };
            let Glm5NextStageOut::Logits(post_ref) =
                model.forward_stage(Glm5NextStageIn::Ids(&next_tok), &mut ref_caches[i])?
            else {
                unreachable!()
            };
            let post_diff = (&post_batched - &post_ref)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                post_diff < 1e-4,
                "8-slot post-commit slot {i} diff {post_diff}"
            );
        }

        // Verify rows > MAX_MULTI_VERIFY_ROWS (8 * 9 = 72 > 64) is rejected.
        let over_slices: Vec<MultiSlotSlice> = (0..MAX_MULTI_SPEC_SLOTS)
            .map(|i| MultiSlotSlice {
                offset: i * (MAX_VERIFY_ROWS + 1),
                rows: MAX_VERIFY_ROWS + 1,
            })
            .collect();
        let over_ids = Tensor::zeros(
            (1, MAX_MULTI_SPEC_SLOTS * (MAX_VERIFY_ROWS + 1)),
            DType::U32,
            &dev,
        )?;
        let mut cache_refs: Vec<&mut Glm5NextCache> = batched_caches.iter_mut().collect();
        assert!(model
            .forward_stage_multi_verify(
                Glm5NextStageIn::Ids(&over_ids),
                &over_slices,
                &mut cache_refs,
                &[0, 1],
                VerifyHead::Logits,
            )
            .is_err());
        Ok(())
    }

    #[test]
    fn capture_oom_cooldown_blocks_immediate_retry_and_expires() {
        let mut cache: MultiVerifyCache<u8, usize> = MultiVerifyCache::default();
        assert!(!cache.tick_cooldown());
        cache.note_capture_oom();
        for _ in 0..crate::models::glm5_next::spec::GRAPH_CAPTURE_OOM_COOLDOWN_STEPS {
            assert!(cache.tick_cooldown());
        }
        assert!(!cache.tick_cooldown());
    }
}
