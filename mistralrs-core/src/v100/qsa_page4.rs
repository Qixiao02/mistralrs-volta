// Ported from flash-attention-v100 in 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM) at 3d56d991,
// BSD 3-Clause, Copyright (c) 2025, D.Skryabin; modified. See THIRD_PARTY_NOTICES.md.
//! 1Cat's grouped sparse QSA page4 prefill on SM70 (its PR #387 route), kept as a baseline: a planner unions the
//! selected 4-key blocks of eight adjacent queries into 32-key tiles, and the q8 grouped verifier attends all six q
//! heads of a KV head over them; see `src/cuda/v100/qsa_page4.cu`.

use candle_core::{DType, Device, Result, Tensor};

use crate::cuda::qwen4_exp::dev_ptr;
use crate::v100::qsa_grouped::GroupedQsaArgs;

/// 1Cat sends a batch to its page4 route from 64 rows (`SM70_QSA_TUNING.xqa_page4_min_rows`).
const MIN_ROWS: usize = 64;
// q, k, v and out move in 16-byte vectors of 8 f16 lanes.
const F16_PER_VECTOR: usize = 8;

mod ffi {
    use core::ffi::c_void;

    // Mirrors `MistralrsV100QsaPage4Plan` in src/cuda/v100/qsa_page4.cu field for field.
    #[repr(C)]
    pub(super) struct Plan {
        pub selected: *const i32,
        pub n_selected: *const i32,
        pub pages: *mut i32,
        pub token_masks: *mut u32,
        pub seq_lens: *mut i32,
        pub tokens: i32,
        pub kv_len: i32,
        pub topk: i32,
        pub width: i32,
    }

    // Mirrors `MistralrsV100QsaPage4Attention` in src/cuda/v100/qsa_page4.cu field for field.
    #[repr(C)]
    pub(super) struct Attention {
        pub q: *const c_void,
        pub k: *const c_void,
        pub v: *const c_void,
        pub pages: *const i32,
        pub token_masks: *const u32,
        pub seq_lens: *const i32,
        pub out: *mut c_void,
        pub width: i32,
        pub tokens: i32,
        pub kv_heads: i32,
        pub scale: f32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_page4_supported(
            ratio: i32,
            head_dim: i32,
            group: i32,
            topk: i32,
            block_size: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_qsa_page4_groups_for_group(tokens: i32, group: i32) -> i32;
        pub(super) fn mistralrs_v100_qsa_page4_plan_width_for_group(topk: i32, group: i32) -> i32;
        pub(super) fn mistralrs_v100_qsa_page4_plan_dcp_group(
            args: *const Plan,
            group: i32,
            dcp_parity: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_page4_attention_group(
            args: *const Attention,
            group: i32,
            stream: i64,
        ) -> i32;
    }
}

/// Each group's planned 4-key pages in attention order: i32 `pages` and u32 `token_masks` (4 key bits per query)
/// `[groups, width]`, valid for the first `seq_lens[g] / 4` entries of i32 `seq_lens [groups]`.
pub(crate) struct Page4Plan {
    pub pages: Tensor,
    pub token_masks: Tensor,
    pub seq_lens: Tensor,
}

/// A prompt chunk that 1Cat's grouped page4 route takes: at least `MIN_ROWS` f16 query rows of six q heads per
/// KV head over the paged f16 cache, ratio-4 blocks and at most 512 selected per query, on an SM70 build.
struct Page4Launch {
    tokens: usize,
    kv_heads: usize,
    group: usize,
}

impl Page4Launch {
    fn admit(args: &GroupedQsaArgs<'_>) -> Result<Option<Self>> {
        let (tokens, q_heads, head_dim) = args.q.dims3()?;
        let &[_, kv_heads, chunks, block_size, lanes] = args.key_cache.dims() else {
            return Ok(None);
        };
        let (_, topk) = args.selected.dims2()?;
        if [
            args.q.dtype(),
            args.key_cache.dtype(),
            args.value_cache.dtype(),
        ] != [DType::F16; 3]
            || args.selected.dtype() != DType::I32
            || args.n_selected.dtype() != DType::I32
            || args.selected.dim(0)? != tokens
            || args.n_selected.dim(0)? != tokens
            || tokens < MIN_ROWS
            || args.kv_len < tokens
            || chunks * lanes != head_dim
            || kv_heads == 0
            || q_heads % kv_heads != 0
            || !mistralrs_paged_attn::v100_flash_prefill_available(args.q.device())
        {
            return Ok(None);
        }
        let group = q_heads / kv_heads;
        let supported = unsafe {
            ffi::mistralrs_v100_qsa_page4_supported(
                c_int(args.ratio, "ratio")?,
                c_int(head_dim, "head_dim")?,
                c_int(group, "group")?,
                c_int(topk, "topk")?,
                c_int(block_size, "block_size")?,
            )
        };
        Ok(supported.then_some(Self {
            tokens,
            kv_heads,
            group,
        }))
    }
}

fn stream(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

fn c_int(value: usize, name: &str) -> Result<i32> {
    i32::try_from(value)
        .map_err(|_| candle_core::Error::msg(format!("v100 page4 QSA: {name} exceeds i32")))
}

/// 1Cat's grouped page4 planner: per group of eight adjacent queries, the union of their selected blocks and
/// incomplete tails by the m-tiles that see them, ordered by first query then block, each category padded to
/// whole 32-key tiles.
pub(crate) fn plan_for_group(
    selected: &Tensor,
    n_selected: &Tensor,
    kv_len: usize,
    group: usize,
) -> Result<Page4Plan> {
    let (tokens, topk) = selected.dims2()?;
    let device = selected.device();
    let tokens_i32 = c_int(tokens, "tokens")?;
    let topk_i32 = c_int(topk, "topk")?;
    let group_i32 = c_int(group, "group")?;
    let groups = unsafe { ffi::mistralrs_v100_qsa_page4_groups_for_group(tokens_i32, group_i32) };
    let width = unsafe { ffi::mistralrs_v100_qsa_page4_plan_width_for_group(topk_i32, group_i32) };
    let (selected, n_selected) = (selected.contiguous()?, n_selected.contiguous()?);
    let shape = (
        usize::try_from(groups).map_err(candle_core::Error::wrap)?,
        usize::try_from(width).map_err(candle_core::Error::wrap)?,
    );
    // Safety: the planner writes every seq_len and the pages below it, and the attention reads no further.
    let (pages, token_masks, seq_lens) = unsafe {
        (
            Tensor::empty(shape, DType::I32, device)?,
            Tensor::empty(shape, DType::U32, device)?,
            Tensor::empty(shape.0, DType::I32, device)?,
        )
    };
    let args = ffi::Plan {
        selected: dev_ptr(&selected)? as *const i32,
        n_selected: dev_ptr(&n_selected)? as *const i32,
        pages: dev_ptr(&pages)? as *mut i32,
        token_masks: dev_ptr(&token_masks)? as *mut u32,
        seq_lens: dev_ptr(&seq_lens)? as *mut i32,
        tokens: tokens_i32,
        kv_len: c_int(kv_len, "kv_len")?,
        topk: topk_i32,
        width,
    };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_page4_plan_dcp_group(&args, group_i32, -1, stream(device)?)
    };
    if status != 0 {
        candle_core::bail!("v100 page4 QSA plan failed with CUDA status {status}");
    }
    Ok(Page4Plan {
        pages,
        token_masks,
        seq_lens,
    })
}

#[allow(dead_code)]
pub(crate) fn plan(selected: &Tensor, n_selected: &Tensor, kv_len: usize) -> Result<Page4Plan> {
    plan_for_group(selected, n_selected, kv_len, 6)
}

/// The sequence's K and V as contiguous `[rows, kv_heads, 256]` f16, `kv_len` rounded up to whole blocks since the
/// kernel reads every key of a planned page; keys past `kv_len` are masked and zeroed before use.
fn gather_rows(args: &GroupedQsaArgs<'_>) -> Result<(Tensor, Tensor)> {
    let rows = args.kv_len.next_multiple_of(args.ratio);
    let cu_kv = Tensor::from_vec(
        vec![0u32, u32::try_from(rows).map_err(candle_core::Error::wrap)?],
        2,
        args.q.device(),
    )?;
    mistralrs_paged_attn::gather_kv_cache(
        args.key_cache,
        args.value_cache,
        None,
        None,
        args.block_table,
        &cu_kv,
        rows,
        DType::F16,
    )
}

/// `[tokens, q_heads, 256]` attention of each query over its selected blocks plus its incomplete tail through
/// 1Cat's page4 planner and grouped verifier, or `None` for a chunk 1Cat's route would not take.
pub(crate) fn attention(args: &GroupedQsaArgs<'_>) -> Result<Option<Tensor>> {
    let Some(launch) = Page4Launch::admit(args)? else {
        return Ok(None);
    };
    let device = args.q.device();
    let plan = plan_for_group(args.selected, args.n_selected, args.kv_len, launch.group)?;
    // 1Cat's paged K/V is token-major; ours keeps 32 tokens per dim in V, so the kernel reads gathered rows.
    let (k, v) = gather_rows(args)?;
    let q = args.q.contiguous()?;
    let q = if q.layout().start_offset().is_multiple_of(F16_PER_VECTOR) {
        q
    } else {
        q.copy()?
    };
    // Safety: the kernel writes every head of every token row.
    let out = unsafe { Tensor::empty(q.dims(), DType::F16, device)? };
    let call = ffi::Attention {
        q: dev_ptr(&q)? as *const _,
        k: dev_ptr(&k)? as *const _,
        v: dev_ptr(&v)? as *const _,
        pages: dev_ptr(&plan.pages)? as *const i32,
        token_masks: dev_ptr(&plan.token_masks)? as *const u32,
        seq_lens: dev_ptr(&plan.seq_lens)? as *const i32,
        out: dev_ptr(&out)? as *mut _,
        width: c_int(plan.pages.dim(1)?, "width")?,
        tokens: c_int(launch.tokens, "tokens")?,
        kv_heads: c_int(launch.kv_heads, "kv_heads")?,
        scale: args.scale,
    };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_page4_attention_group(
            &call,
            c_int(launch.group, "group")?,
            stream(device)?,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 page4 QSA attention failed with CUDA status {status}");
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use half::f16;

    use super::*;
    use crate::cuda::qwen4_exp::{
        qsa_attention_scalar, PagedView, QsaAttentionArgs, QsaShape, TokenLayout,
    };

    const BLOCK_SIZE: usize = 32;
    const RATIO: usize = 4;
    const HEAD_DIM: usize = 256;
    // Paged keys split head dims into 16-byte runs: [pages, kv_heads, 256 / 8, block_size, 8].
    const K_SPLIT: usize = 8;
    // The planner's contract: query i of a group owns CTA rows [6i, 6i + 6), split into 16-row m-tiles.
    const GROUP_QUERIES: usize = 8;
    const GROUP_QUERIES_GQA8: usize = 4;
    const HEADS_PER_KV: usize = 6;
    const HEADS_PER_KV_GQA4: usize = 4;
    const HEADS_PER_KV_GQA8: usize = 8;
    const M_TILE_ROWS: usize = 16;
    const CATEGORIES: u32 = 8;
    const TILE_PAGES: usize = 8;
    const NIBBLE: usize = 4;
    const OWNER_QUERY_SHIFT: u32 = 29;
    // Only the indexer reads these; the attention kernels compared here ignore them.
    const HALF_ROT: usize = 32;
    const INDEX_HEADS: usize = 4;
    const MAX_ABS_TOLERANCE: f32 = 2e-3;
    const MIN_COSINE: f64 = 0.9999;
    // Blocks a row swaps for fresh ones against the previous row: ~82% adjacent overlap, as 1Cat measured.
    const RESELECT: usize = 92;
    const SPARE_PAGES: usize = 3;
    // Wide enough queries that a few keys dominate a row, so one wrong key shows.
    const Q_RANGE: f32 = 4.0;
    const TP4_TOPK: usize = 512;
    const MAX_TOPK: usize = 513;

    #[derive(Clone, Copy, Debug)]
    struct Case {
        kv_len: usize,
        tokens: usize,
        topk: usize,
        q_heads: usize,
        kv_heads: usize,
    }

    impl Case {
        fn tp4(kv_len: usize, tokens: usize) -> Self {
            Self {
                kv_len,
                tokens,
                topk: TP4_TOPK,
                q_heads: HEADS_PER_KV,
                kv_heads: 1,
            }
        }

        fn gqa4(kv_len: usize, tokens: usize) -> Self {
            Self {
                kv_len,
                tokens,
                topk: TP4_TOPK,
                q_heads: HEADS_PER_KV_GQA4,
                kv_heads: 1,
            }
        }

        fn tp2_gqa8(kv_len: usize, tokens: usize) -> Self {
            Self {
                kv_len,
                tokens,
                topk: TP4_TOPK,
                q_heads: HEADS_PER_KV_GQA8,
                kv_heads: 1,
            }
        }
    }

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }

        fn shuffle<T>(&mut self, xs: &mut [T]) {
            for i in (1..xs.len()).rev() {
                let j = self.below(i + 1);
                xs.swap(i, j);
            }
        }
    }

    fn sm70_device() -> Result<Option<Device>> {
        let device = Device::new_cuda(0)?;
        if mistralrs_paged_attn::v100_flash_prefill_available(&device) {
            Ok(Some(device))
        } else {
            eprintln!("[v100] page4 QSA tests need an SM70 build and device; skipping");
            Ok(None)
        }
    }

    /// i32 `selected` and `n_selected` shaped like the indexer's: every complete block while they fit, else `topk`
    /// blocks in arbitrary order drifting by `RESELECT` per row.
    fn selections(case: &Case, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let Case {
            kv_len,
            tokens,
            topk,
            ..
        } = *case;
        let mut selected = vec![-1i32; tokens * topk];
        let mut n_selected = vec![0i32; tokens];
        let mut current: Vec<usize> = Vec::new();
        let mut member = vec![false; kv_len / RATIO + 1];
        for t in 0..tokens {
            let complete = (kv_len - tokens + t + 1) / RATIO;
            let row = &mut selected[t * topk..(t + 1) * topk];
            if complete <= topk {
                for (b, x) in row.iter_mut().take(complete).enumerate() {
                    *x = b as i32;
                }
                n_selected[t] = complete as i32;
                continue;
            }
            for _ in 0..RESELECT.min(current.len()) {
                let i = rng.below(current.len());
                member[current.swap_remove(i)] = false;
            }
            while current.len() < topk {
                let b = rng.below(complete);
                if !member[b] {
                    member[b] = true;
                    current.push(b);
                }
            }
            let mut order = current.clone();
            rng.shuffle(&mut order);
            for (x, &b) in row.iter_mut().zip(&order) {
                *x = b as i32;
            }
            n_selected[t] = topk as i32;
        }
        (selected, n_selected)
    }

    struct Inputs {
        q: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        block_table: Tensor,
        selected: Tensor,
        n_selected: Tensor,
    }

    fn poison(cache: &Tensor, dead: &Tensor) -> Result<Tensor> {
        let nan = Tensor::full(f32::NAN, (), cache.device())?
            .to_dtype(cache.dtype())?
            .broadcast_as(cache.shape())?;
        dead.broadcast_as(cache.shape())?.where_cond(&nan, cache)
    }

    /// Random q and K/V behind a shuffled page table; slots past `kv_len` and spare pages hold NaN, which must not
    /// reach an output.
    fn inputs(case: &Case, rng: &mut Rng, dev: &Device) -> Result<Inputs> {
        let used = case.kv_len.div_ceil(BLOCK_SIZE);
        let pages = used + SPARE_PAGES;
        let mut table = (0..pages).collect::<Vec<_>>();
        rng.shuffle(&mut table);
        let mut dead = vec![1u8; pages * BLOCK_SIZE];
        for pos in 0..case.kv_len {
            dead[table[pos / BLOCK_SIZE] * BLOCK_SIZE + pos % BLOCK_SIZE] = 0;
        }
        let dead = Tensor::from_vec(dead, (pages, BLOCK_SIZE), dev)?;
        let k_shape = (
            pages,
            case.kv_heads,
            HEAD_DIM / K_SPLIT,
            BLOCK_SIZE,
            K_SPLIT,
        );
        let v_shape = (pages, case.kv_heads, HEAD_DIM, BLOCK_SIZE);
        let k = Tensor::rand(-1f32, 1.0, k_shape, dev)?.to_dtype(DType::F16)?;
        let v = Tensor::rand(-1f32, 1.0, v_shape, dev)?.to_dtype(DType::F16)?;
        let table = table[..used].iter().map(|&p| p as u32).collect::<Vec<_>>();
        let (selected, n_selected) = selections(case, rng);
        Ok(Inputs {
            q: Tensor::rand(
                -Q_RANGE,
                Q_RANGE,
                (case.tokens, case.q_heads, HEAD_DIM),
                dev,
            )?
            .to_dtype(DType::F16)?,
            key_cache: poison(&k, &dead.reshape((pages, 1, 1, BLOCK_SIZE, 1))?)?,
            value_cache: poison(&v, &dead.reshape((pages, 1, 1, BLOCK_SIZE))?)?,
            block_table: Tensor::from_vec(table, (1, used), dev)?,
            selected: Tensor::from_vec(selected, (case.tokens, case.topk), dev)?,
            n_selected: Tensor::from_vec(n_selected, case.tokens, dev)?,
        })
    }

    fn args<'a>(case: &Case, x: &'a Inputs) -> GroupedQsaArgs<'a> {
        GroupedQsaArgs {
            q: &x.q,
            key_cache: &x.key_cache,
            value_cache: &x.value_cache,
            block_table: &x.block_table,
            kv_len: case.kv_len,
            selected: &x.selected,
            n_selected: &x.n_selected,
            ratio: RATIO,
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            staging: None,
        }
    }

    fn scalar_reference(case: &Case, x: &Inputs, dev: &Device) -> Result<Tensor> {
        let kv_lens = Tensor::from_vec(vec![case.kv_len as u32], 1, dev)?;
        let layout = TokenLayout::from_host(&[(0, case.tokens)], &[case.kv_len], case.tokens, dev)?;
        let paged = PagedView {
            block_tables: &x.block_table,
            kv_lens: &kv_lens,
            block_size: BLOCK_SIZE,
        };
        let shape = QsaShape {
            ratio: RATIO,
            topk: case.topk,
            half_rot: HALF_ROT,
            n_index_heads: INDEX_HEADS,
        };
        qsa_attention_scalar(QsaAttentionArgs {
            q: &x.q,
            key_cache: &x.key_cache,
            value_cache: &x.value_cache,
            layout: &layout,
            paged: &paged,
            selected: &x.selected,
            n_selected: &x.n_selected,
            shape: &shape,
            n_kv_heads: case.kv_heads,
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        })
    }

    fn queries_for_group(heads_per_kv: usize) -> usize {
        if heads_per_kv == HEADS_PER_KV_GQA8 {
            GROUP_QUERIES_GQA8
        } else {
            GROUP_QUERIES
        }
    }

    /// The m-tiles of a CTA holding a query that sees some key of the page.
    fn category(mask: u32, heads_per_kv: usize) -> u32 {
        (0..queries_for_group(heads_per_kv))
            .filter(|&i| (mask >> (NIBBLE * i)) & 0xf != 0)
            .fold(0, |c, i| {
                let first = i * heads_per_kv;
                let last = first + heads_per_kv - 1;
                c | 1 << (first / M_TILE_ROWS) | 1 << (last / M_TILE_ROWS)
            })
    }

    /// The planner's contract: per group, every block some query sees with its key bits, ordered by m-tile
    /// category and then by (first query, block), each category padded with (0, 0) to whole 8-page tiles.
    fn host_plan(case: &Case, selected: &[i32], n_selected: &[i32]) -> Vec<Vec<(i32, u32)>> {
        let heads_per_kv = case.q_heads / case.kv_heads;
        let group_queries = queries_for_group(heads_per_kv);
        (0..case.tokens.div_ceil(group_queries))
            .map(|grp| {
                let t0 = grp * group_queries;
                // block -> (key bits, owner)
                let mut seen_by = HashMap::<usize, (u32, u32)>::new();
                for i in 0..group_queries.min(case.tokens - t0) {
                    let t = t0 + i;
                    let seen = case.kv_len - case.tokens + t + 1;
                    let mut add = |block: usize, keys: u32| {
                        let page = seen_by.entry(block).or_insert((0, u32::MAX));
                        page.0 |= keys << (NIBBLE * i);
                        page.1 = page.1.min(((i as u32) << OWNER_QUERY_SHIFT) | block as u32);
                    };
                    let n = (n_selected[t] as usize).min(seen / RATIO);
                    for &b in &selected[t * case.topk..][..n] {
                        add(b as usize, 0xf);
                    }
                    if !seen.is_multiple_of(RATIO) {
                        add(seen / RATIO, (1u32 << (seen % RATIO)) - 1);
                    }
                }
                let mut order = seen_by
                    .into_iter()
                    .map(|(block, (mask, owner))| {
                        (category(mask, heads_per_kv), owner, block as i32, mask)
                    })
                    .collect::<Vec<_>>();
                order.sort_unstable();
                let mut plan = Vec::new();
                for c in 1..CATEGORIES {
                    plan.extend(order.iter().filter(|e| e.0 == c).map(|e| (e.2, e.3)));
                    plan.resize(plan.len().next_multiple_of(TILE_PAGES), (0, 0));
                }
                plan
            })
            .collect()
    }

    fn host_f32(t: &Tensor) -> Result<Vec<f32>> {
        t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
    }

    fn bits(t: &Tensor) -> Result<Vec<u16>> {
        Ok(t.flatten_all()?
            .to_vec1::<f16>()?
            .iter()
            .map(|x| x.to_bits())
            .collect())
    }

    /// Max |a - b| and the cosine of the flattened outputs.
    fn agreement(a: &[f32], b: &[f32]) -> (f32, f64) {
        let max_abs = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let dot = a
            .iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum::<f64>();
        let norm = |x: &[f32]| x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        (max_abs, dot / (norm(a) * norm(b)))
    }

    #[test]
    fn plan_matches_the_1cat_planner_contract() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let cases = [
            // a partial last group
            Case {
                topk: 16,
                ..Case::tp4(700, 37)
            },
            // a whole prompt in one chunk: early rows keep every complete block
            Case {
                topk: 16,
                ..Case::tp4(100, 100)
            },
            Case::tp4(9001, 21),
            Case::tp4(32766, 64),
            Case {
                topk: 16,
                ..Case::gqa4(700, 37)
            },
            Case::gqa4(32766, 64),
            Case {
                topk: 16,
                ..Case::tp2_gqa8(700, 37)
            },
            Case::tp2_gqa8(32766, 64),
        ];
        for case in cases {
            let mut rng = Rng::new(case.kv_len as u64);
            let (sel, nsel) = selections(&case, &mut rng);
            let selected = Tensor::from_vec(sel.clone(), (case.tokens, case.topk), &dev)?;
            let n_selected = Tensor::from_vec(nsel.clone(), case.tokens, &dev)?;
            let group = case.q_heads / case.kv_heads;
            let plan = plan_for_group(&selected, &n_selected, case.kv_len, group)?;
            let pages = plan.pages.to_vec2::<i32>()?;
            let masks = plan.token_masks.to_vec2::<u32>()?;
            let seq_lens = plan.seq_lens.to_vec1::<i32>()?;
            for (grp, want) in host_plan(&case, &sel, &nsel).iter().enumerate() {
                let n = seq_lens[grp] as usize / RATIO;
                let got = pages[grp][..n]
                    .iter()
                    .copied()
                    .zip(masks[grp][..n].iter().copied())
                    .collect::<Vec<_>>();
                assert_eq!(&got, want, "{case:?} group {grp}");
            }
        }
        Ok(())
    }

    #[test]
    fn page4_matches_the_scalar_and_grouped_kernels_and_repeats_bitwise() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let cases = [
            Case::tp4(8189, 64),
            Case::tp4(8189, 1000),
            Case::tp4(8189, 4096),
            Case::tp4(32766, 64),
            Case::tp4(32766, 1000),
            Case::tp4(32766, 4096),
            // a partial last group, two kv heads, and few keys per row so each one matters
            Case {
                kv_len: 2003,
                tokens: 333,
                topk: 8,
                q_heads: 2 * HEADS_PER_KV,
                kv_heads: 2,
            },
            Case::gqa4(8189, 64),
            Case::gqa4(32766, 333),
            Case {
                kv_len: 2003,
                tokens: 333,
                topk: 8,
                q_heads: 2 * HEADS_PER_KV_GQA4,
                kv_heads: 2,
            },
            Case::tp2_gqa8(8189, 64),
            Case::tp2_gqa8(32766, 333),
            Case {
                kv_len: 2003,
                tokens: 333,
                topk: 8,
                q_heads: 2 * HEADS_PER_KV_GQA8,
                kv_heads: 2,
            },
        ];
        for case in cases {
            let mut rng = Rng::new((case.kv_len * 31 + case.tokens) as u64);
            let x = inputs(&case, &mut rng, &dev)?;
            let args = args(&case, &x);
            let got = attention(&args)?.expect("the page4 kernel takes these shapes");
            let g = host_f32(&got)?;
            assert!(
                g.iter().all(|v| v.is_finite()),
                "{case:?}: non-finite output"
            );
            let scalar = scalar_reference(&case, &x, &dev)?;
            let grouped = crate::v100::qsa_grouped::attention(&args)?
                .expect("the grouped kernel takes these shapes");
            for (name, want) in [("scalar", &scalar), ("grouped", &grouped)] {
                let (max_abs, cosine) = agreement(&g, &host_f32(want)?);
                eprintln!(
                    "[v100] page4 QSA vs {name} {case:?}: max_abs={max_abs:.2e} cosine={cosine:.7}"
                );
                assert!(
                    max_abs <= MAX_ABS_TOLERANCE && cosine >= MIN_COSINE,
                    "{case:?} vs {name}: max_abs={max_abs} cosine={cosine}"
                );
            }
            let again = attention(&args)?.expect("the page4 kernel takes these shapes");
            assert_eq!(bits(&got)?, bits(&again)?, "{case:?}: repeated run differs");
        }
        Ok(())
    }

    #[test]
    fn page4_tp2_group8_geometry_and_support() {
        assert!(unsafe {
            ffi::mistralrs_v100_qsa_page4_supported(
                RATIO as i32,
                HEAD_DIM as i32,
                HEADS_PER_KV_GQA8 as i32,
                TP4_TOPK as i32,
                BLOCK_SIZE as i32,
            )
        });
        assert_eq!(
            unsafe { ffi::mistralrs_v100_qsa_page4_groups_for_group(65, HEADS_PER_KV_GQA8 as i32) },
            17
        );
        assert_eq!(
            unsafe { ffi::mistralrs_v100_qsa_page4_groups_for_group(65, HEADS_PER_KV_GQA4 as i32) },
            9
        );
        assert_eq!(
            unsafe {
                ffi::mistralrs_v100_qsa_page4_plan_width_for_group(
                    TP4_TOPK as i32,
                    HEADS_PER_KV_GQA8 as i32,
                )
            },
            4 * (TP4_TOPK as i32 + 1) + 56
        );
    }

    #[test]
    fn admission_follows_the_1cat_route() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let refused = [
            Case::tp4(4000, MIN_ROWS - 1),
            Case {
                q_heads: 2 * HEADS_PER_KV,
                ..Case::tp4(4000, MIN_ROWS)
            },
            Case {
                q_heads: 2 * HEADS_PER_KV_GQA8,
                ..Case::tp2_gqa8(4000, MIN_ROWS)
            },
            Case {
                topk: MAX_TOPK + 1,
                ..Case::tp4(4000, MIN_ROWS)
            },
        ];
        for case in refused {
            let x = inputs(&case, &mut Rng::new(case.tokens as u64), &dev)?;
            assert!(attention(&args(&case, &x))?.is_none(), "{case:?}");
        }
        Ok(())
    }

    #[test]
    fn pairfast384_i8g64_tp2_group8_matches_scalar_reference() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let case = Case {
            kv_len: 4099,
            tokens: 131,
            topk: TP4_TOPK,
            q_heads: HEADS_PER_KV_GQA8,
            kv_heads: 1,
        };
        let mut rng = Rng::new(0x2808);
        let x = inputs(&case, &mut rng, &dev)?;
        let pages = x.key_cache.dim(0)?;
        let keys = x.key_cache.transpose(2, 3)?.contiguous()?.reshape((
            pages,
            case.kv_heads,
            BLOCK_SIZE,
            HEAD_DIM,
        ))?;
        let values = x.value_cache.transpose(2, 3)?.contiguous()?;
        let packed = crate::v100::qsa_int8_test::quantize_pages(&keys, &values)?;
        let ref_k = packed
            .reference_key
            .reshape((
                pages,
                case.kv_heads,
                BLOCK_SIZE,
                HEAD_DIM / K_SPLIT,
                K_SPLIT,
            ))?
            .transpose(2, 3)?
            .contiguous()?;
        let ref_v = packed.reference_value.transpose(2, 3)?.contiguous()?;
        let ref_inputs = Inputs {
            q: x.q.clone(),
            key_cache: ref_k,
            value_cache: ref_v,
            block_table: x.block_table.clone(),
            selected: x.selected.clone(),
            n_selected: x.n_selected.clone(),
        };
        let want = scalar_reference(&case, &ref_inputs, &dev)?;
        let pf_args = GroupedQsaArgs {
            q: &x.q,
            key_cache: &packed.key,
            value_cache: &packed.value,
            block_table: &x.block_table,
            kv_len: case.kv_len,
            selected: &x.selected,
            n_selected: &x.n_selected,
            ratio: RATIO,
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            staging: None,
        };
        let (got, lse) = crate::v100::qsa_backend::pairfast384_i8g64(&pf_args, None)?
            .expect("PairFast must admit TP2 group=8 without DCP");
        assert!(lse.is_none());
        let (max_abs, cosine) = agreement(&host_f32(&got)?, &host_f32(&want)?);
        assert!(
            max_abs <= MAX_ABS_TOLERANCE && cosine >= MIN_COSINE,
            "TP2 group=8 PairFast mismatch: max_abs={max_abs} cosine={cosine}"
        );
        Ok(())
    }
}
