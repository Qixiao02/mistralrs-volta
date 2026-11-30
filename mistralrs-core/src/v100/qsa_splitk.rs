// Ported from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM) at 3d56d991, Apache License 2.0; modified.
// See THIRD_PARTY_NOTICES.md.
//! QSA decode attention the way 1Cat runs it on SM70: split-K over 16-key tiles of each query's key list, an exp2
//! online softmax per split and a base-2 LSE merge; see `src/cuda/v100/qsa_splitk.cu`.

use std::sync::Once;

use candle_core::{DType, Result, Tensor};

use crate::cuda::qwen4_exp::{dev_ptr, Q4Paged, Q4Tokens, QsaAttentionArgs, ATTN_HEAD_DIM};

// 1Cat's SM70 tile width in key columns.
const BLOCK_N: usize = 16;
// Keys of a selected block, loaded together from one page.
const KEYS: usize = 4;
// `_qsa_sparse_launch_profile` over kv-head programs (query rows x kv heads): up to SMALL_PROGRAMS (SMALL_PROGRAMS_WIDE
// once a group pads past WIDE_GROUP heads), under FEW_PROGRAMS, up to MANY_PROGRAMS, up to MOST_PROGRAMS, beyond.
const SMALL_PROGRAMS: usize = 8;
const SMALL_PROGRAMS_WIDE: usize = 4;
const WIDE_GROUP: usize = 8;
const FEW_PROGRAMS: usize = 32;
const MANY_PROGRAMS: usize = 256;
const MOST_PROGRAMS: usize = 512;
const SPLITS_SMALL: usize = 64;
const SPLITS_FEW: usize = 32;
const SPLITS_MANY: usize = 8;
const SPLITS_MOST: usize = 4;
const SPLITS_BEYOND: usize = 1;
// `_use_sm70_qsa_two_warp_partial`: up to 16 rows of six-head groups.
const TWO_WARP_MAX_ROWS: usize = 16;
const TWO_WARP_GROUP: usize = 6;
// q, K and V move in 16-byte vectors.
const VEC_ALIGN_BYTES: u64 = 16;

/// Warps of the partial kernel's CTA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warps {
    Two = 2,
    Four = 4,
}

/// The split-K launch 1Cat picks on SM70, from shapes alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Launch {
    pub splits: usize,
    pub warps: Warps,
}

impl Launch {
    /// The pre-Ampere profile (16-column tiles on four warps) with the two-warp gate, its split target capped at the
    /// largest power of two not above the tile count.
    pub(crate) fn sm70(
        rows: usize,
        n_kv_heads: usize,
        group: usize,
        topk: usize,
        ratio: usize,
    ) -> Self {
        let programs = rows * n_kv_heads;
        let small = if group.next_power_of_two() <= WIDE_GROUP {
            SMALL_PROGRAMS
        } else {
            SMALL_PROGRAMS_WIDE
        };
        let target = if programs <= small {
            SPLITS_SMALL
        } else if programs < FEW_PROGRAMS {
            SPLITS_FEW
        } else if programs <= MANY_PROGRAMS {
            SPLITS_MANY
        } else if programs <= MOST_PROGRAMS {
            SPLITS_MOST
        } else {
            SPLITS_BEYOND
        };
        let tiles = (topk * ratio + ratio - 1).div_ceil(BLOCK_N).max(1);
        let warps = if (1..=TWO_WARP_MAX_ROWS).contains(&rows) && group == TWO_WARP_GROUP {
            Warps::Two
        } else {
            Warps::Four
        };
        Self {
            splits: target.min(1 << tiles.ilog2()),
            warps,
        }
    }
}

#[repr(C)]
struct SplitkArgs {
    q: u64,
    k_cache: u64,
    v_cache: u64,
    tokens: Q4Tokens,
    paged: Q4Paged,
    selected: u64,
    n_selected: u64,
    out: u64,
    part_out: u64,
    part_lse: u64,
    topk: i32,
    ratio: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    cache_blocks: i32,
    splits: i32,
    warps: i32,
    scale: f32,
    flashinfer_layout: i32,
    dtype: i32,
}

mod ffi {
    use super::SplitkArgs;

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_splitk_heads() -> i32;
        pub(super) fn mistralrs_v100_qsa_splitk_attention(args: SplitkArgs, stream: i64) -> i32;
    }
}

fn fallback(reason: &'static str) -> Result<Option<Tensor>> {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            "[v100] QSA split-K attention leaves this call to the per-query kernel ({reason})"
        );
    });
    Ok(None)
}

/// [`crate::cuda::qwen4_exp::qsa_attention`] as 1Cat's SM70 split-K computes it, or `None` outside the port's shapes:
/// f16/bf16 caches of the query's dtype, six q heads per kv head, 4-key blocks inside a page.
pub(crate) fn attention(args: &QsaAttentionArgs<'_>) -> Result<Option<Tensor>> {
    let q = args.q.contiguous()?;
    let (n_tokens, n_q_heads, head_dim) = q.dims3()?;
    let dtype = match q.dtype() {
        DType::F16 => 0,
        DType::BF16 => 1,
        _ => return fallback("dtype"),
    };
    let group = unsafe { ffi::mistralrs_v100_qsa_splitk_heads() } as usize;
    let block_size = args.paged.block_size;
    if head_dim != ATTN_HEAD_DIM
        || args.n_kv_heads == 0
        || n_q_heads != args.n_kv_heads * group
        || args.shape.ratio != KEYS
        || block_size < KEYS
        || !block_size.is_multiple_of(KEYS)
        || !q.device().is_cuda()
        || args.key_cache.dtype() != q.dtype()
        || args.value_cache.dtype() != q.dtype()
    {
        return fallback("shape");
    }
    for t in [&q, args.key_cache, args.value_cache] {
        if !dev_ptr(t)?.is_multiple_of(VEC_ALIGN_BYTES) {
            return fallback("unaligned");
        }
    }
    let launch = Launch::sm70(
        n_tokens,
        args.n_kv_heads,
        group,
        args.shape.topk,
        args.shape.ratio,
    );
    let device = q.device();
    let split = launch.splits > 1;
    // Safety: every split writes its partial output and LSE (one split writes the output) and the merge writes the
    // output.
    let (out, part_out, part_lse) = unsafe {
        (
            Tensor::empty(q.dims(), q.dtype(), device)?,
            split
                .then(|| {
                    Tensor::empty(
                        (launch.splits, n_tokens, n_q_heads, ATTN_HEAD_DIM),
                        DType::F32,
                        device,
                    )
                })
                .transpose()?,
            split
                .then(|| Tensor::empty((launch.splits, n_tokens, n_q_heads), DType::F32, device))
                .transpose()?,
        )
    };
    let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), dev_ptr);
    let a = SplitkArgs {
        q: dev_ptr(&q)?,
        k_cache: dev_ptr(args.key_cache)?,
        v_cache: dev_ptr(args.value_cache)?,
        tokens: args.layout.ffi()?,
        paged: args.paged.ffi()?,
        selected: dev_ptr(args.selected)?,
        n_selected: dev_ptr(args.n_selected)?,
        out: dev_ptr(&out)?,
        part_out: opt_ptr(part_out.as_ref())?,
        part_lse: opt_ptr(part_lse.as_ref())?,
        topk: args.shape.topk as i32,
        ratio: args.shape.ratio as i32,
        n_q_heads: n_q_heads as i32,
        n_kv_heads: args.n_kv_heads as i32,
        cache_blocks: args.key_cache.dim(0)? as i32,
        splits: launch.splits as i32,
        warps: launch.warps as i32,
        scale: args.scale,
        flashinfer_layout: i32::from(args.key_cache.rank() == 4),
        dtype,
    };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_splitk_attention(
            a,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 QSA split-K attention failed with CUDA status {status}");
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::{attention, Launch, Warps};
    use crate::cuda::qwen4_exp::{
        qsa_attention_scalar, PagedView, QsaAttentionArgs, QsaShape, TokenLayout,
    };

    const HEAD_DIM: usize = 256;
    const BLOCK_SIZE: usize = 32;
    const RATIO: usize = 4;
    const TOPK: usize = 512;
    // q heads per kv head: one rank of Qwen3.8-Flash-Next under TP4 has 6 and 1.
    const GROUP: usize = 6;
    const HALF_ROT: usize = 32;
    const INDEX_HEADS: usize = 4;
    const SCALE: f32 = 0.0625;
    // Paged keys split head dims into 16-byte runs: [pages, kv_heads, 256 / 8, block_size, 8].
    const K_SPLIT: usize = 8;
    const SPARE_PAGES: usize = 3;
    const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    // 1.5K keeps every block selected, 8K to 127K select 512 of them; each length ends in a partial block.
    const KV_LENS: [usize; 4] = [1539, 8193, 32770, 130_051];
    const DECODE_ROWS: [usize; 3] = [1, 2, 8];
    const PROMPT_ROWS: usize = 64;
    const PADDING_ROWS: usize = 2;
    // Past 512 kv-head programs the profile keeps one split, which writes the output itself.
    const SINGLE_SPLIT_ROWS: usize = 520;
    const MAX_ABS_DIFF: f32 = 2e-3;
    const MIN_COSINE: f64 = 0.9999;

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }

        fn shuffle<T>(&mut self, items: &mut [T]) {
            for i in (1..items.len()).rev() {
                let j = self.below(i + 1);
                items.swap(i, j);
            }
        }
    }

    struct Spec<'a> {
        kv_lens: &'a [usize],
        // Query rows per sequence, the last positions of its kv
        rows: usize,
        padding: usize,
        kv_heads: usize,
        token_major: bool,
    }

    struct Case {
        q: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        block_tables: Tensor,
        kv_lens: Tensor,
        selected: Tensor,
        n_selected: Tensor,
        layout: TokenLayout,
        kv_heads: usize,
    }

    fn poison(cache: &Tensor, dead: &Tensor) -> Result<Tensor> {
        let nan = Tensor::full(f32::NAN, (), cache.device())?
            .to_dtype(cache.dtype())?
            .broadcast_as(cache.shape())?;
        dead.broadcast_as(cache.shape())?.where_cond(&nan, cache)
    }

    impl Case {
        fn build(device: &Device, spec: &Spec<'_>, rng: &mut Rng) -> Result<Self> {
            let dtype = DType::F16;
            let kv_heads = spec.kv_heads;
            let n_seqs = spec.kv_lens.len();
            let pages = spec
                .kv_lens
                .iter()
                .map(|len| len.div_ceil(BLOCK_SIZE))
                .collect::<Vec<_>>();
            let max_pages = pages.iter().copied().max().unwrap_or(0);
            let n_pages = pages.iter().sum::<usize>() + SPARE_PAGES;
            let mut order = (0..n_pages).collect::<Vec<_>>();
            rng.shuffle(&mut order);
            let mut order = order.into_iter();
            let mut tables = vec![0u32; n_seqs * max_pages];
            let mut dead = vec![0u8; n_pages * BLOCK_SIZE];
            for (s, (&len, &n)) in spec.kv_lens.iter().zip(&pages).enumerate() {
                for b in 0..n {
                    tables[s * max_pages + b] = order.next().expect("a page per block") as u32;
                }
                // Slots past the sequence end hold NaN, so any read of them reaches the output
                for pos in len..n * BLOCK_SIZE {
                    let page = tables[s * max_pages + pos / BLOCK_SIZE] as usize;
                    dead[page * BLOCK_SIZE + pos % BLOCK_SIZE] = 1;
                }
            }
            let dead = Tensor::from_vec(dead, (n_pages, BLOCK_SIZE), device)?;
            let (key_cache, value_cache) = if spec.token_major {
                let shape = (n_pages, kv_heads, BLOCK_SIZE, HEAD_DIM);
                let dead = dead.reshape((n_pages, 1, BLOCK_SIZE, 1))?;
                let k = Tensor::randn(0f32, 1.0, shape, device)?.to_dtype(dtype)?;
                let v = Tensor::rand(-1f32, 1.0, shape, device)?.to_dtype(dtype)?;
                (poison(&k, &dead)?, poison(&v, &dead)?)
            } else {
                let k_shape = (n_pages, kv_heads, HEAD_DIM / K_SPLIT, BLOCK_SIZE, K_SPLIT);
                let v_shape = (n_pages, kv_heads, HEAD_DIM, BLOCK_SIZE);
                let k = Tensor::randn(0f32, 1.0, k_shape, device)?.to_dtype(dtype)?;
                let v = Tensor::rand(-1f32, 1.0, v_shape, device)?.to_dtype(dtype)?;
                (
                    poison(&k, &dead.reshape((n_pages, 1, 1, BLOCK_SIZE, 1))?)?,
                    poison(&v, &dead.reshape((n_pages, 1, 1, BLOCK_SIZE))?)?,
                )
            };
            let n_tokens = n_seqs * spec.rows + spec.padding;
            let mut selected = vec![-1i32; n_tokens * TOPK];
            let mut n_selected = vec![0i32; n_tokens];
            for (s, &len) in spec.kv_lens.iter().enumerate() {
                for local in 0..spec.rows {
                    let t = s * spec.rows + local;
                    let blocks = (len - spec.rows + local + 1) / RATIO;
                    let mut picks = (0..blocks as i32).collect::<Vec<_>>();
                    // Past the budget the selection reaches attention in no particular order
                    if blocks > TOPK {
                        rng.shuffle(&mut picks);
                        picks.truncate(TOPK);
                    }
                    selected[t * TOPK..t * TOPK + picks.len()].copy_from_slice(&picks);
                    n_selected[t] = picks.len() as i32;
                }
            }
            let layout = if spec.rows == 1 && spec.padding == 0 {
                TokenLayout::rectangular(n_seqs, 1)
            } else {
                let seqs = (0..n_seqs)
                    .map(|s| (s * spec.rows, spec.rows))
                    .collect::<Vec<_>>();
                TokenLayout::from_host(&seqs, spec.kv_lens, n_tokens, device)?
            };
            let kv_lens = spec.kv_lens.iter().map(|&l| l as u32).collect::<Vec<_>>();
            Ok(Self {
                q: Tensor::randn(0f32, 1.0, (n_tokens, kv_heads * GROUP, HEAD_DIM), device)?
                    .to_dtype(dtype)?,
                key_cache,
                value_cache,
                block_tables: Tensor::from_vec(tables, (n_seqs, max_pages), device)?,
                kv_lens: Tensor::from_vec(kv_lens, n_seqs, device)?,
                selected: Tensor::from_vec(selected, (n_tokens, TOPK), device)?,
                n_selected: Tensor::from_vec(n_selected, n_tokens, device)?,
                layout,
                kv_heads,
            })
        }

        fn run(&self, split_k: bool) -> Result<Tensor> {
            let paged = PagedView {
                block_tables: &self.block_tables,
                kv_lens: &self.kv_lens,
                block_size: BLOCK_SIZE,
            };
            let shape = QsaShape {
                ratio: RATIO,
                topk: TOPK,
                half_rot: HALF_ROT,
                n_index_heads: INDEX_HEADS,
            };
            let args = QsaAttentionArgs {
                q: &self.q,
                key_cache: &self.key_cache,
                value_cache: &self.value_cache,
                layout: &self.layout,
                paged: &paged,
                selected: &self.selected,
                n_selected: &self.n_selected,
                shape: &shape,
                n_kv_heads: self.kv_heads,
                scale: SCALE,
            };
            if split_k {
                attention(&args)?
                    .ok_or_else(|| candle_core::Error::msg("left on the per-query kernel"))
            } else {
                qsa_attention_scalar(args)
            }
        }
    }

    fn rows(t: &Tensor) -> Result<Vec<Vec<f32>>> {
        t.to_dtype(DType::F32)?
            .reshape(((), HEAD_DIM))?
            .to_vec2::<f32>()
    }

    fn bits(t: &Tensor) -> Result<Vec<u32>> {
        Ok(t.to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    fn check(case: &Case, what: &str) -> Result<()> {
        let want = rows(&case.run(false)?)?;
        let got = case.run(true)?;
        assert_eq!(
            bits(&got)?,
            bits(&case.run(true)?)?,
            "{what}: reruns differ"
        );
        let got = rows(&got)?;
        let mut max_abs = 0f32;
        let mut min_cos = 1f64;
        for (w, g) in want.iter().zip(&got) {
            assert!(
                w.iter().chain(g).all(|v| v.is_finite()),
                "{what}: non-finite output"
            );
            let (mut dot, mut ww, mut gg) = (0f64, 0f64, 0f64);
            for (&a, &b) in w.iter().zip(g) {
                max_abs = max_abs.max((a - b).abs());
                dot += f64::from(a) * f64::from(b);
                ww += f64::from(a) * f64::from(a);
                gg += f64::from(b) * f64::from(b);
            }
            // Padding rows are zero from both kernels
            if ww > 0.0 || gg > 0.0 {
                min_cos = min_cos.min(dot / (ww.sqrt() * gg.sqrt()).max(f64::MIN_POSITIVE));
            }
        }
        eprintln!("[v100] QSA split-K {what}: max |diff| {max_abs:.2e}, min cosine {min_cos:.7}");
        assert!(
            max_abs <= MAX_ABS_DIFF && min_cos >= MIN_COSINE,
            "{what}: max |diff| {max_abs}, min cosine {min_cos}"
        );
        Ok(())
    }

    fn decode_lens(kv: usize, rows: usize) -> Vec<usize> {
        // Neighbouring rows end at different offsets in their last block
        (0..rows).map(|r| kv - r).collect()
    }

    #[test]
    fn launch_follows_the_sm70_profile() {
        let tp4 = |rows| Launch::sm70(rows, 1, GROUP, TOPK, RATIO);
        let want = |splits, warps| Launch { splits, warps };
        assert_eq!(tp4(1), want(64, Warps::Two));
        assert_eq!(tp4(8), want(64, Warps::Two));
        assert_eq!(tp4(9), want(32, Warps::Two));
        assert_eq!(tp4(16), want(32, Warps::Two));
        assert_eq!(tp4(17), want(32, Warps::Four));
        assert_eq!(tp4(32), want(8, Warps::Four));
        assert_eq!(tp4(PROMPT_ROWS), want(8, Warps::Four));
        assert_eq!(tp4(257), want(4, Warps::Four));
        assert_eq!(tp4(SINGLE_SPLIT_ROWS), want(1, Warps::Four));
        // Few tiles cap the splits: 8 blocks are 35 columns, three tiles.
        assert_eq!(Launch::sm70(1, 1, GROUP, 8, RATIO), want(2, Warps::Two));
        // Two kv heads double the programs.
        assert_eq!(Launch::sm70(5, 2, GROUP, TOPK, RATIO), want(32, Warps::Two));
    }

    #[test]
    fn decode_and_prompt_rows_match_the_per_query_kernel() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED);
        for kv in KV_LENS {
            for rows in DECODE_ROWS {
                let kv_lens = decode_lens(kv, rows);
                let spec = Spec {
                    kv_lens: &kv_lens,
                    rows: 1,
                    padding: 0,
                    kv_heads: 1,
                    token_major: false,
                };
                let case = Case::build(&device, &spec, &mut rng)?;
                check(&case, &format!("decode {rows} x {kv}"))?;
            }
            let spec = Spec {
                kv_lens: &[kv],
                rows: PROMPT_ROWS,
                padding: PADDING_ROWS,
                kv_heads: 1,
                token_major: false,
            };
            check(
                &Case::build(&device, &spec, &mut rng)?,
                &format!("prompt tail {PROMPT_ROWS} x {kv}"),
            )?;
        }
        Ok(())
    }

    #[test]
    fn token_major_two_kv_heads_and_one_split_match_the_per_query_kernel() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED.rotate_left(17));
        let kv = KV_LENS[1];
        let kv_lens = decode_lens(kv, DECODE_ROWS[2]);
        let specs = [
            (
                "token-major decode",
                Spec {
                    kv_lens: &kv_lens,
                    rows: 1,
                    padding: 0,
                    kv_heads: 1,
                    token_major: true,
                },
            ),
            (
                "token-major prompt tail",
                Spec {
                    kv_lens: &[kv],
                    rows: PROMPT_ROWS,
                    padding: PADDING_ROWS,
                    kv_heads: 1,
                    token_major: true,
                },
            ),
            (
                "two kv heads decode",
                Spec {
                    kv_lens: &kv_lens[..DECODE_ROWS[1]],
                    rows: 1,
                    padding: 0,
                    kv_heads: 2,
                    token_major: false,
                },
            ),
            (
                "one split",
                Spec {
                    kv_lens: &[kv],
                    rows: SINGLE_SPLIT_ROWS,
                    padding: 0,
                    kv_heads: 1,
                    token_major: false,
                },
            ),
        ];
        for (what, spec) in &specs {
            check(&Case::build(&device, spec, &mut rng)?, what)?;
        }
        Ok(())
    }
}
