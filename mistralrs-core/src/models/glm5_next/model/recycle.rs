//! Handing a finished sequence's state and decode graphs to the next sequence, and growing a state in place.

use std::{num::NonZeroUsize, ops::Range};

use candle_core::{IndexOp, Result, Tensor, TensorId};

use super::{Glm5NextCache, Glm5NextModel};
use crate::models::glm5_next::{
    config::{Glm5NextConfig, Glm5NextLayerType},
    kda::Glm5NextKdaCache,
    layer::Glm5NextLayerCache,
};
#[cfg(feature = "v100")]
use crate::{
    models::glm5_next::mla::Glm5NextMlaCache,
    v100::glm5_mla::{LatentCache, KPOOL},
};

/// The buffers of a cache that its decode graphs point into, by identity.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::models::glm5_next) struct StateBuffers(Vec<Option<TensorId>>);

fn kda_states(kda: &Glm5NextKdaCache) -> [&Option<Tensor>; 4] {
    [&kda.conv_q, &kda.conv_k, &kda.conv_v, &kda.recurrent_state]
}

// The first `rows` rows of every sequence of `src` (`[sequences, rows, width]`) into `dst`, which holds more rows.
fn copy_rows(src: &Tensor, dst: &Tensor, rows: usize) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    for seq in 0..src.dim(0)? {
        dst.i(seq)?
            .slice_set(&src.i(seq)?.narrow(0, 0, rows)?, 0, 0)?;
    }
    Ok(())
}

// The rows the layer wrote go to a store of `tokens` tokens; the old store is freed before the next layer allocates.
#[cfg(feature = "v100")]
fn move_store(mla: &mut Glm5NextMlaCache, tokens: usize) -> Result<()> {
    if mla.grow_tiered(tokens)? {
        return Ok(());
    }
    let seqlen = mla.seqlen();
    let Some(store) = mla.latent_store_mut() else {
        return Ok(());
    };
    let device = store.latent().device().clone();
    let grown = LatentCache::new_with_dcp(
        &device,
        store.batch(),
        tokens,
        store.format(),
        store.dcp_size(),
        store.dcp_rank(),
    )?;
    copy_rows(store.latent(), grown.latent(), store.dcp_local_rows(seqlen))?;
    copy_rows(store.kpool(), grown.kpool(), seqlen / KPOOL)?;
    grown.ring().slice_set(store.ring(), 0, 0)?;
    device.synchronize()?;
    *store = grown;
    Ok(())
}

impl Glm5NextCache {
    /// Empties the cache for another sequence without moving a buffer, so the decode graphs captured over it stay
    /// valid: KDA states are zeroed where they are, and MLA stores keep rows that no step reads past its position.
    pub fn recycle(&mut self) -> Result<()> {
        for layer in &mut self.layers {
            match layer {
                Glm5NextLayerCache::Kda(kda) => {
                    kda_states(kda)
                        .into_iter()
                        .flatten()
                        .try_for_each(Tensor::zero_set)?;
                    kda.recycle_in_place()?;
                }
                Glm5NextLayerCache::Mla(mla) => mla.reset(),
            }
        }
        self.seqlen = 0;
        Ok(())
    }

    /// Moves every MLA layer to a store of `tokens` tokens per sequence, more than it has, one layer at a time. The
    /// decode graphs point into the old stores and go with them.
    pub fn grow(&mut self, tokens: usize) -> Result<()> {
        self.bump_epoch();
        #[cfg(feature = "v100")]
        self.graphs.clear();
        for layer in &mut self.layers {
            if let Glm5NextLayerCache::Mla(mla) = layer {
                #[cfg(feature = "v100")]
                move_store(mla, tokens)?;
                mla.set_capacity(tokens);
            }
        }
        self.mla_tokens = tokens;
        Ok(())
    }

    pub(in crate::models::glm5_next) fn state_buffers(&mut self) -> StateBuffers {
        let mut ids = Vec::new();
        for layer in &mut self.layers {
            match layer {
                Glm5NextLayerCache::Kda(kda) => {
                    ids.extend(kda_states(kda).map(|state| state.as_ref().map(Tensor::id)));
                }
                #[cfg(feature = "v100")]
                Glm5NextLayerCache::Mla(mla) => {
                    let store = mla.latent_store_mut();
                    ids.extend(store.map_or([None; 3], |store| {
                        [store.latent(), store.kpool(), store.ring()]
                            .map(|buffer| Some(buffer.id()))
                    }));
                }
                #[cfg(not(feature = "v100"))]
                Glm5NextLayerCache::Mla(_) => {}
            }
        }
        StateBuffers(ids)
    }
}

// The stages before and after this one count as one each, as in `stage_split_profile`.
fn fewest_stage_mla_layers(cfg: &Glm5NextConfig, layers: &Range<usize>) -> NonZeroUsize {
    [
        0..layers.start,
        layers.clone(),
        layers.end..cfg.num_hidden_layers,
    ]
    .into_iter()
    .filter_map(|stage| {
        let mla = stage
            .filter(|&layer| cfg.layer_type(layer) == Glm5NextLayerType::MlaAttention)
            .count();
        NonZeroUsize::new(mla)
    })
    .min()
    .unwrap_or(NonZeroUsize::MIN)
}

impl Glm5NextModel {
    /// The fewest MLA layers a stage of this model's split holds, among the stages that hold any. A cache grows one
    /// MLA layer at a time, so on that stage the largest share of its positions, one part in this many, exists twice
    /// meanwhile; every stage computes the same number.
    pub fn fewest_stage_mla_layers(&self) -> NonZeroUsize {
        fewest_stage_mla_layers(&self.cfg, &self.spec.layers)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device};

    use super::*;
    use crate::models::glm5_next::{
        model::tests::{tiny_comm, tiny_config, tiny_tensors, TinyWeights},
        Glm5NextKvFormat,
    };

    const KDA: Glm5NextLayerType = Glm5NextLayerType::LinearAttention;
    const MLA: Glm5NextLayerType = Glm5NextLayerType::MlaAttention;
    const FIRST: [u32; 9] = [1, 5, 9, 2, 30, 7, 7, 12, 3];
    const SECOND: [u32; 6] = [4, 4, 19, 23, 8, 15];
    const DECODE: [u32; 5] = [6, 28, 11, 2, 17];

    fn tiny_model() -> Result<Glm5NextModel> {
        let dev = Device::Cpu;
        let cfg = tiny_config(vec![KDA, MLA, KDA, MLA]);
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        Glm5NextModel::new(&cfg, vb, &tiny_comm(&dev)?, DType::F32)
    }

    // The logits of `prompt` and of every token of `decode` after it.
    fn run(
        model: &Glm5NextModel,
        cache: &mut Glm5NextCache,
        prompt: &[u32],
        decode: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        std::iter::once(prompt)
            .chain(decode.chunks(1))
            .map(|tokens| {
                let ids = Tensor::new(tokens, &Device::Cpu)?.unsqueeze(0)?;
                model.forward(&ids, cache)?.flatten_all()?.to_vec1::<f32>()
            })
            .collect()
    }

    #[test]
    fn a_recycled_cache_answers_like_a_new_one_from_the_buffers_it_had() -> Result<()> {
        let model = tiny_model()?;
        let mut used = model.new_cache_with_capacity(32, Glm5NextKvFormat::F16)?;
        run(&model, &mut used, &FIRST, &DECODE)?;
        let buffers = used.state_buffers();
        used.recycle()?;
        assert_eq!(used.seqlen, 0);
        assert_eq!(used.state_buffers(), buffers);
        for layer in &used.layers {
            if let Glm5NextLayerCache::Kda(kda) = layer {
                for state in kda_states(kda).into_iter().flatten() {
                    assert_eq!(state.abs()?.sum_all()?.to_scalar::<f32>()?, 0.0);
                }
            }
        }
        let recycled = run(&model, &mut used, &SECOND, &DECODE)?;
        let mut new = model.new_cache_with_capacity(32, Glm5NextKvFormat::F16)?;
        assert_eq!(recycled, run(&model, &mut new, &SECOND, &DECODE)?);
        assert_eq!(used.seqlen, SECOND.len() + DECODE.len());
        used.reset();
        assert_ne!(used.state_buffers(), buffers);
        Ok(())
    }

    #[test]
    fn a_cache_that_never_ran_recycles_to_itself() -> Result<()> {
        let model = tiny_model()?;
        let mut cache = model.new_cache_with_capacity(32, Glm5NextKvFormat::F16)?;
        cache.recycle()?;
        let mut new = model.new_cache_with_capacity(32, Glm5NextKvFormat::F16)?;
        assert_eq!(
            run(&model, &mut cache, &FIRST, &DECODE)?,
            run(&model, &mut new, &FIRST, &DECODE)?
        );
        Ok(())
    }

    #[test]
    fn a_grown_cache_holds_more_and_answers_the_same() -> Result<()> {
        let model = tiny_model()?;
        let mut grown = model.new_cache_with_capacity(16, Glm5NextKvFormat::F16)?;
        let mut large = model.new_cache_with_capacity(48, Glm5NextKvFormat::F16)?;
        let mut got = run(&model, &mut grown, &FIRST, &DECODE[..2])?;
        assert_eq!(grown.mla_capacity(), 16);
        grown.grow(48)?;
        assert_eq!((grown.mla_capacity(), grown.seqlen), (48, FIRST.len() + 2));
        assert_eq!(grown.chunk_rows(1), large.chunk_rows(1));
        got.extend(
            DECODE[2..]
                .chunks(1)
                .map(|token| run(&model, &mut grown, token, &[]).map(|mut out| out.remove(0)))
                .collect::<Result<Vec<_>>>()?,
        );
        assert_eq!(got, run(&model, &mut large, &FIRST, &DECODE)?);
        Ok(())
    }

    #[test]
    fn a_move_copies_the_written_rows_of_every_sequence_and_nothing_else() -> Result<()> {
        let dev = Device::Cpu;
        let (sequences, old_rows, new_rows, width, written) = (2, 6, 10, 3, 4);
        let values: Vec<f32> = (0..sequences * old_rows * width)
            .map(|at| at as f32 + 1.0)
            .collect();
        let src = Tensor::from_vec(values.clone(), (sequences, old_rows, width), &dev)?;
        let dst = Tensor::zeros((sequences, new_rows, width), DType::F32, &dev)?;
        copy_rows(&src, &dst, written)?;
        let moved = dst.to_vec3::<f32>()?;
        for seq in 0..sequences {
            for row in 0..new_rows {
                for col in 0..width {
                    let want = if row < written {
                        values[(seq * old_rows + row) * width + col]
                    } else {
                        0.0
                    };
                    assert_eq!(moved[seq][row][col], want, "sequence {seq} row {row}");
                }
            }
        }
        let untouched = Tensor::zeros((sequences, new_rows, width), DType::F32, &dev)?;
        copy_rows(&src, &untouched, 0)?;
        assert_eq!(untouched.abs()?.sum_all()?.to_scalar::<f32>()?, 0.0);
        let bytes = Tensor::zeros((1, new_rows, width), DType::U8, &dev)?;
        copy_rows(&src.narrow(0, 0, 1)?.to_dtype(DType::U8)?, &bytes, old_rows)?;
        assert_eq!(
            bytes.i((0, old_rows - 1, width - 1))?.to_scalar::<u8>()?,
            18
        );
        Ok(())
    }

    #[test]
    fn the_stage_with_the_fewest_mla_layers_sets_the_share_of_a_move() {
        let glm53: Vec<Glm5NextLayerType> = (0..45)
            .map(|layer| if layer % 4 == 3 { MLA } else { KDA })
            .collect();
        let cfg = tiny_config(glm53);
        let share = |layers: Range<usize>| fewest_stage_mla_layers(&cfg, &layers).get();
        assert_eq!((share(0..24), share(24..45)), (5, 5));
        assert_eq!(share(0..45), 11);
        assert_eq!((share(0..20), share(20..45)), (5, 5));
        assert_eq!((share(0..3), share(3..45)), (11, 11));
        let two = tiny_config(vec![KDA, KDA]);
        assert_eq!(fewest_stage_mla_layers(&two, &(0..1)).get(), 1);
    }

    #[cfg(feature = "v100")]
    mod v100_hf {
        use std::{path::Path, sync::Arc};

        use candle_core::{DType, Device, Result, Tensor};
        use mistralrs_quant::{Comm, Id};

        use crate::{
            models::glm5_next::{
                hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE, HF_LAYERS_PREFIX},
                layer::Glm5NextRoutedExperts,
                prefix_cache::{Glm5PrefixCache, Glm5PrefixCacheConfig, PrefixMatch},
                stage::Glm5NextStageSpec,
                Glm5NextCache, Glm5NextKvFormat, Glm5NextModel,
            },
            pipeline::cuda_graph::cuda_graph_capture_count,
        };

        const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
        // Three dense KDA layers and the first MLA MoE layer.
        const LAYERS: usize = 4;
        const TOP_LEVEL: [&str; 3] = [
            "model.language_model.embed_tokens.",
            "model.language_model.norm.",
            "lm_head.",
        ];
        const SOURCE_EXTENSION: &str = "source.json";
        const VERIFIED_MARKER: &str = "\"full_file_sha256_verified\": true";
        const FORMATS: [Glm5NextKvFormat; 2] = [Glm5NextKvFormat::F16, Glm5NextKvFormat::I8G64];
        const CACHE_TOKENS: usize = 256;
        const SMALL_CACHE_TOKENS: usize = 64;
        const FIRST: [u32; 7] = [9707, 11, 1879, 3837, 13, 576, 2000];
        const SECOND: [u32; 5] = [1879, 9707, 13, 11, 3837];
        const DECODE: [u32; 8] = [576, 3837, 11, 9707, 13, 2000, 1879, 576];
        // Decode steps a cache takes before its replays start: an eager one, then the capture.
        const WARM_STEPS: usize = 2;
        const GROW_AFTER: usize = 3;
        const PREFIX_TOKENS: usize = 20;
        const PROMPT_TOKENS: usize = 24;
        // A replay against an eager step of the same state.
        const GRAPH_TOLERANCE: f32 = 5e-2;

        // The first layers of the HF checkpoint as a whole model on GPU 0 at TP1; None when this machine lacks them.
        fn first_layers() -> anyhow::Result<Option<Glm5NextModel>> {
            mistralrs_quant::v100_set_enabled(true);
            let dir = Path::new(HF_DIR);
            if !dir.join(HF_INDEX_FILE).exists() {
                return Ok(None);
            }
            let ckpt = Glm5NextHfCheckpoint::open(dir)?;
            let hf = ckpt.config()?;
            let layer_prefixes: Vec<String> = (0..LAYERS)
                .map(|layer| format!("{HF_LAYERS_PREFIX}{layer}."))
                .collect();
            let prefixes: Vec<&str> = layer_prefixes
                .iter()
                .map(String::as_str)
                .chain(TOP_LEVEL)
                .collect();
            let files = ckpt.files_with_prefixes(&prefixes);
            let complete = files.iter().all(|file| {
                std::fs::read_to_string(file.with_extension(SOURCE_EXTENSION))
                    .is_ok_and(|text| text.contains(VERIFIED_MARKER))
            });
            if !complete {
                return Ok(None);
            }
            let mut cfg = hf.model.clone();
            cfg.num_hidden_layers = LAYERS;
            cfg.layer_types.truncate(LAYERS);
            let dev = Device::new_cuda(0)?;
            let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
            let vb = ckpt.var_builder_from(&files, &cfg, DType::F16, &dev)?;
            let experts = Glm5NextRoutedExperts::ModelOptNvfp4(
                hf.quantization.clone().expect("ModelOpt config"),
            );
            let spec = Glm5NextStageSpec::whole(LAYERS);
            Ok(Some(Glm5NextModel::new_stage(
                &cfg,
                vb,
                &comm,
                DType::F16,
                &experts,
                &spec,
            )?))
        }

        // The logits of every pass as f32 bits; a pass of one token replays the cache's graph when `graph`.
        fn run(
            model: &Glm5NextModel,
            cache: &mut Glm5NextCache,
            passes: &[&[u32]],
            graph: bool,
        ) -> Result<Vec<Vec<u32>>> {
            passes
                .iter()
                .map(|tokens| -> Result<Vec<u32>> {
                    let ids = Tensor::new(*tokens, model.device())?.unsqueeze(0)?;
                    let logits = if graph {
                        model.forward_graph(&ids, cache)?
                    } else {
                        model.forward(&ids, cache)?
                    };
                    let values = logits
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    Ok(values.into_iter().map(f32::to_bits).collect())
                })
                .collect()
        }

        fn passes<'a>(prompt: &'a [u32], decode: &'a [u32]) -> Vec<&'a [u32]> {
            std::iter::once(prompt).chain(decode.chunks(1)).collect()
        }

        fn max_diff(a: &[u32], b: &[u32]) -> f32 {
            std::iter::zip(a, b)
                .map(|(x, y)| (f32::from_bits(*x) - f32::from_bits(*y)).abs())
                .fold(0.0, f32::max)
        }

        // Eager passes must agree bit for bit. With graphs, a pass one cache replays and the other runs eagerly is
        // held to the graph tolerance, and the passes both replay, from `replays` on, to the bits again.
        fn assert_same(
            got: &[Vec<u32>],
            want: &[Vec<u32>],
            graph: bool,
            replays: usize,
            what: &str,
        ) {
            assert_eq!(got.len(), want.len());
            for (pass, (got, want)) in std::iter::zip(got, want).enumerate() {
                let diff = max_diff(got, want);
                println!(
                    "[glm5-recycle] {what} pass {pass}: max diff {diff:.3e}, same bits {}",
                    got == want
                );
                if graph && (1..replays).contains(&pass) {
                    assert!(diff <= GRAPH_TOLERANCE, "{what} pass {pass}: {diff:.3e}");
                } else {
                    assert!(got == want, "{what} pass {pass}: {diff:.3e}");
                }
            }
        }

        #[test]
        #[ignore]
        fn hf_glm53_recycled_cache_is_bit_identical_to_a_new_one() -> anyhow::Result<()> {
            let Some(model) = first_layers()? else {
                return Ok(());
            };
            for format in FORMATS {
                for graph in [false, true] {
                    let what = format!("{format:?} graph {graph}");
                    let mut used = model.new_cache_with_capacity(CACHE_TOKENS, format)?;
                    run(&model, &mut used, &passes(&FIRST, &DECODE), graph)?;
                    assert_eq!(used.has_decode_graph(), graph);
                    let buffers = used.state_buffers();
                    used.recycle()?;
                    assert_eq!(used.state_buffers(), buffers);
                    assert_eq!(used.has_decode_graph(), graph);
                    let captures = cuda_graph_capture_count();
                    let recycled = run(&model, &mut used, &passes(&SECOND, &DECODE), graph)?;
                    assert_eq!(cuda_graph_capture_count(), captures, "{what}");
                    let mut new = model.new_cache_with_capacity(CACHE_TOKENS, format)?;
                    let fresh = run(&model, &mut new, &passes(&SECOND, &DECODE), graph)?;
                    assert_same(&recycled, &fresh, graph, 1 + WARM_STEPS, &what);
                }
            }
            Ok(())
        }

        #[test]
        #[ignore]
        fn hf_glm53_grown_cache_is_bit_identical_to_a_large_one() -> anyhow::Result<()> {
            let Some(model) = first_layers()? else {
                return Ok(());
            };
            for format in FORMATS {
                for graph in [false, true] {
                    let what = format!("{format:?} graph {graph}");
                    let mut grown = model.new_cache_with_capacity(SMALL_CACHE_TOKENS, format)?;
                    let before = passes(&FIRST, &DECODE[..GROW_AFTER]);
                    let mut got = run(&model, &mut grown, &before, graph)?;
                    assert_eq!(grown.has_decode_graph(), graph);
                    grown.grow(CACHE_TOKENS)?;
                    assert_eq!(grown.mla_capacity(), CACHE_TOKENS);
                    assert!(!grown.has_decode_graph(), "{what}");
                    let rest: &[u32] = &DECODE[GROW_AFTER..];
                    let after: Vec<&[u32]> = rest.chunks(1).collect();
                    got.extend(run(&model, &mut grown, &after, graph)?);
                    assert_eq!(grown.has_decode_graph(), graph);
                    let mut large = model.new_cache_with_capacity(CACHE_TOKENS, format)?;
                    let want = run(&model, &mut large, &passes(&FIRST, &DECODE), graph)?;
                    assert_same(&got, &want, graph, 1 + GROW_AFTER + WARM_STEPS, &what);
                }
            }
            Ok(())
        }

        #[test]
        #[ignore]
        fn hf_glm53_prefix_restore_into_a_recycled_cache_keeps_its_graph() -> anyhow::Result<()> {
            let Some(model) = first_layers()? else {
                return Ok(());
            };
            let prompt: Vec<u32> = (0..PROMPT_TOKENS)
                .map(|at| FIRST[at % FIRST.len()] + at as u32)
                .collect();
            let prefix = &prompt[..PREFIX_TOKENS];
            for format in FORMATS {
                let mut prefixes = Glm5PrefixCache::new(
                    model.config(),
                    &(0..LAYERS),
                    model.device().clone(),
                    Glm5PrefixCacheConfig {
                        kv_format: format,
                        ..Glm5PrefixCacheConfig::default()
                    },
                );
                let mut cache = model.new_cache_with_capacity(CACHE_TOKENS, format)?;
                run(&model, &mut cache, &[prefix], true)?;
                prefixes.save_checkpoint(prefix, &cache, None, false)?;
                let tokens: &[u32] = &DECODE;
                let decode: Vec<&[u32]> = tokens.chunks(1).collect();
                run(&model, &mut cache, &decode, true)?;
                assert!(cache.has_decode_graph());
                cache.recycle()?;
                let PrefixMatch::Partial { len } =
                    prefixes.lookup(&prompt, CACHE_TOKENS, &mut cache)?
                else {
                    anyhow::bail!("the prefix of {PREFIX_TOKENS} tokens was not found");
                };
                assert_eq!((len, cache.seqlen), (PREFIX_TOKENS, PREFIX_TOKENS));
                assert!(cache.has_decode_graph(), "{format:?}");
                let captures = cuda_graph_capture_count();
                let rest = passes(&prompt[PREFIX_TOKENS..], &DECODE);
                let warm = run(&model, &mut cache, &rest, true)?;
                assert_eq!(cuda_graph_capture_count(), captures, "{format:?}");

                let mut restored = model.new_cache_with_capacity(CACHE_TOKENS, format)?;
                let PrefixMatch::Partial { .. } =
                    prefixes.lookup(&prompt, CACHE_TOKENS, &mut restored)?
                else {
                    anyhow::bail!("the prefix of {PREFIX_TOKENS} tokens was not found again");
                };
                assert!(!restored.has_decode_graph());
                let want = run(&model, &mut restored, &rest, true)?;
                assert_same(
                    &warm,
                    &want,
                    true,
                    1 + WARM_STEPS,
                    &format!("{format:?} restore"),
                );
            }
            Ok(())
        }
    }
}
