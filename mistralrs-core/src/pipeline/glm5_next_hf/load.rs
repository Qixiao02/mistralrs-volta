//! Builds the pipeline from an HF NVFP4 checkpoint directory: this rank's communicator and device, the layers of its stage,
//! the embedding on host memory and the tokenizer side.

use std::{path::PathBuf, sync::Arc, time::Instant};

use anyhow::{bail, ensure, Result};
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::{distributed::AllGather, Comm, Id, QuantizedConfig};
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::{info, warn};

use super::{
    inputs::Glm5NextStepProcessor,
    options::{Glm5NextLoadPath, Glm5NextOptions, RamCacheCap},
    pipeline::{dummy_cache, Glm5NextHfPipeline, TieredAdmissionSpec},
    plan::{handoff_spec, kv_positions, segment_for, DEFAULT_MAX_SEQ_LEN, STAGES},
    runner::{Glm5NextRunner, PassModel, RunnerConfig},
    stage_model::Glm5NextStageModel,
};
use crate::{
    distributed,
    models::glm5_next::{
        chunk_policy,
        hf_weights::Glm5NextHfCheckpoint,
        layer::Glm5NextRoutedExperts,
        load_stats::{digests_enable, take_digest_lines, LoadMark},
        mla::cold_tier::{
            configure_kpool_island_sharding, configure_shared_cold_arena_budget_mib,
            configure_shared_cold_arena_shm, kpool_shard_island_world,
            resolve_cold_ram_budget_bytes_for, resolve_max_hot_seqs, tiered_pool_config,
            HotWindowPolicy, TieredPoolSpec, BLOCKS_PER_SUPER_SLAB, MAX_TIERED_HOT_SEQS,
            SUPER_SLAB_BYTES,
        },
        prefix_cache::{host_mem_available_bytes, should_advise_legacy_ram_cache, AutoHostRamCtx},
        stage::{Glm5NextStageSpec, STREAM_DTYPE},
        vision::{Glm5NextImageProcessorConfig, Glm5NextVisionTower},
        Glm5NextLayerType, Glm5NextModel,
    },
    paged_attention::{KvCacheLayout, ModelConfigMetadata},
    pipeline::{
        chat_template::{calculate_eos_tokens, GenerationConfig},
        llg::build_llg_factory,
        ChatTemplate, GeneralMetadata, Modalities, ModelKind, Pipeline, SupportedModality,
    },
    pipeline_parallel::{link::with_links, pipeline_stage, StageVoteRing, MAX_VOTE_RANKS},
    v100::glm5_mla_tier::{BLOCK_TOKENS, MAX_TIER_TOKENS},
};

pub struct LoadArgs {
    pub dir: PathBuf,
    pub tokenizer: Tokenizer,
    pub chat_template: ChatTemplate,
    pub generation_config: Option<GenerationConfig>,
    pub model_id: String,
    pub kind: ModelKind,
    pub max_model_len: Option<usize>,
    pub options: Glm5NextOptions,
}

/// Positions of a KV pool the exchange of minimums carries exactly: they travel as f32.
pub(super) const MAX_POOL_POSITIONS: usize = (1 << 24) - 1;
pub(super) const MAX_TIERED_KV_TOKENS: usize = 8_388_608;
const MIB_BYTES: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TieredPoolPlanInput {
    pub tier_spec: TieredPoolSpec,
    pub mla_layers: usize,
    pub max_stage_mla_layers: usize,
    pub free_bytes: Option<u64>,
    pub non_kv_reserve_bytes: u64,
    pub cold_ram_bytes: usize,
    pub max_hot_seqs: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TieredKvPoolPlan {
    pub tier_spec: TieredPoolSpec,
    pub per_position_hbm: usize,
    pub hot_ring_reserve_bytes: u64,
    pub cold_pool_cache_reserve_bytes: u64,
    pub hbm_kpool_positions: usize,
    pub host_ram_positions: usize,
    pub local_positions: usize,
    pub admission_bytes_per_position: usize,
    pub hot_ring_admission_bytes: usize,
    pub cold_bytes_per_admission_position: usize,
    pub cold_ram_bytes: usize,
    pub max_hot_seqs: usize,
}

pub(super) fn resolve_tiered_kv_pool_plan(input: TieredPoolPlanInput) -> TieredKvPoolPlan {
    let local_mla_layers = input.mla_layers.max(1);
    let stage_mla_layers = input.max_stage_mla_layers.max(1);
    let max_hot_seqs = input.max_hot_seqs.clamp(1, MAX_TIERED_HOT_SEQS);
    let per_position_hbm = input.tier_spec.kpool_bytes_per_token_per_layer * local_mla_layers;
    let hot_ring_per_seq_bytes =
        (input.tier_spec.hot_ring_bytes_per_layer as u64) * (local_mla_layers as u64);
    let hot_ring_reserve_bytes = (max_hot_seqs as u64)
        .saturating_mul(hot_ring_per_seq_bytes)
        .saturating_add(input.tier_spec.shared_compact_workspace_bytes as u64);
    let cold_pool_cache_reserve_bytes = input.tier_spec.cold_pool_cache_bytes as u64;
    let hbm_kpool_positions = match input.free_bytes {
        Some(free) => kv_positions(
            free,
            input
                .non_kv_reserve_bytes
                .saturating_add(hot_ring_reserve_bytes)
                .saturating_add(cold_pool_cache_reserve_bytes),
            per_position_hbm,
        ),
        None => MAX_TIERED_KV_TOKENS,
    };
    let max_cold_slabs = input.cold_ram_bytes / SUPER_SLAB_BYTES;
    let max_cold_slots = max_cold_slabs.saturating_mul(BLOCKS_PER_SUPER_SLAB);
    let host_ram_positions = (max_cold_slots / local_mla_layers).saturating_mul(BLOCK_TOKENS);
    let local_positions = hbm_kpool_positions
        .min(host_ram_positions)
        .min(MAX_TIERED_KV_TOKENS);
    TieredKvPoolPlan {
        tier_spec: input.tier_spec,
        per_position_hbm,
        hot_ring_reserve_bytes,
        cold_pool_cache_reserve_bytes,
        hbm_kpool_positions,
        host_ram_positions,
        local_positions,
        admission_bytes_per_position: input.tier_spec.kpool_bytes_per_token_per_layer
            * stage_mla_layers,
        hot_ring_admission_bytes: input.tier_spec.hot_ring_bytes_per_layer * stage_mla_layers,
        cold_bytes_per_admission_position: input.tier_spec.cold_bytes_per_token_per_layer
            * stage_mla_layers,
        cold_ram_bytes: input.cold_ram_bytes,
        max_hot_seqs,
    }
}

/// Writes the recorded tensor hashes of this rank to `<dir>/digest-stage<S>-rank<R>.txt`.
fn write_digests(dir: &std::path::Path, stage: Option<usize>, rank: usize) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let file = dir.join(format!(
        "digest-stage{}-rank{rank}.txt",
        stage.map_or_else(|| "none".to_string(), |s| s.to_string())
    ));
    let mut lines = take_digest_lines().join("\n");
    lines.push('\n');
    std::fs::write(&file, lines)?;
    info!("GLM-5.3 rank {rank}: tensor hashes in {}", file.display());
    Ok(())
}

// The smallest value any rank of this stage holds, on every rank.
fn gather_min(gather: &AllGather, device: &Device, value: usize) -> Result<usize> {
    let mine = Tensor::from_slice(&[value.min(MAX_POOL_POSITIONS) as f32], 1, device)?;
    let all = gather.all_gather(&mine)?.to_vec1::<f32>()?;
    Ok(all.into_iter().fold(f32::MAX, f32::min) as usize)
}

/// The KV positions that every rank of every stage can hold, so that all of them admit the same sequences.
fn agree_kv_positions(
    local: usize,
    comm: &Comm,
    device: &Device,
    gather: Option<&AllGather>,
) -> Result<usize> {
    let mut agreed = local.min(MAX_POOL_POSITIONS);
    if let Some(gather) = gather {
        agreed = gather_min(gather, device, agreed)?;
    }
    if pipeline_stage().is_some() && comm.rank() == 0 {
        agreed = usize::try_from(with_links(|links| links.all_min(agreed as u64))?)?;
    }
    if let Some(gather) = gather {
        let contribution = if comm.rank() == 0 {
            agreed
        } else {
            MAX_POOL_POSITIONS
        };
        agreed = gather_min(gather, device, contribution)?;
    }
    Ok(agreed)
}

#[cfg(feature = "cuda")]
fn free_device_bytes(device: &Device) -> Result<Option<u64>> {
    let Device::Cuda(dev) = device else {
        return Ok(None);
    };
    let (free, _total) = dev
        .cuda_stream()
        .context()
        .mem_get_info()
        .map_err(candle_core::Error::wrap)?;
    Ok(Some(free as u64))
}

#[cfg(not(feature = "cuda"))]
fn free_device_bytes(_device: &Device) -> Result<Option<u64>> {
    Ok(None)
}

/// This process's device and its communicator in the tensor-parallel group of its stage.
fn rank_device(engine_device: &Device) -> Result<(Device, Arc<Comm>)> {
    let world = distributed::tensor_parallel_size();
    let device = if world > 1 {
        Device::new_cuda(distributed::tensor_parallel_rank())?
    } else {
        engine_device.clone()
    };
    let comm = if world > 1 {
        distributed::establish_tensor_parallel_comm(&device, 1, world, false)?
    } else {
        Comm::from_device(Id::new(), &device, 0, 1)?
    };
    Ok((device, Arc::new(comm)))
}

pub fn load_pipeline(
    args: LoadArgs,
    engine_device: &Device,
) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
    let (device, comm) = rank_device(engine_device)?;
    Ok(Arc::new(Mutex::new(assemble(args, device, comm)?)))
}

/// Loads this rank's share of the model on `device` and wraps it in a pipeline.
pub fn assemble(args: LoadArgs, device: Device, comm: Arc<Comm>) -> Result<Glm5NextHfPipeline> {
    let LoadArgs {
        dir,
        tokenizer,
        chat_template,
        generation_config,
        model_id,
        kind,
        max_model_len,
        options,
    } = args;
    let checkpoint = Glm5NextHfCheckpoint::open(&dir)?;
    let hf = checkpoint.config()?;
    let Some(quant @ QuantizedConfig::ModelOpt { .. }) = &hf.quantization else {
        bail!(
            "GLM-5.3 checkpoint {} needs ModelOpt NVFP4 routed experts",
            dir.display()
        );
    };
    let cfg = &hf.model;
    let spec = match pipeline_stage() {
        Some(stage) => segment_for(stage, cfg.num_hidden_layers)?,
        None => Glm5NextStageSpec::whole(cfg.num_hidden_layers),
    };
    ensure!(
        !spec.layers.is_empty() && spec.layers.end <= cfg.num_hidden_layers,
        "the layers {:?} do not fit the model's {} layers",
        spec.layers,
        cfg.num_hidden_layers
    );
    let act_dtype = if device.is_cpu() {
        DType::F32
    } else {
        DType::F16
    };
    let requested_len = max_model_len
        .unwrap_or(DEFAULT_MAX_SEQ_LEN)
        .min(cfg.max_position_embeddings);
    info!(
        "GLM-5.3 rank {} of {}: layers {:?}{}{}, requested length {requested_len}, options {options}",
        comm.rank(),
        comm.world_size(),
        spec.layers,
        if spec.embed { ", embedding" } else { "" },
        if spec.head { ", output head" } else { "" },
    );

    let begin = Instant::now();
    let mark = LoadMark::now();
    if options.digest_dir.is_some() {
        digests_enable();
    }
    let (vb, experts) = match options.load {
        Glm5NextLoadPath::Direct if cfg!(feature = "v100") && device.is_cuda() => {
            let (vb, loader) = checkpoint.direct_var_builder(cfg, act_dtype, &device)?;
            (
                vb,
                Glm5NextRoutedExperts::ModelOptNvfp4Direct {
                    quant: quant.clone(),
                    loader,
                },
            )
        }
        _ => (
            checkpoint.var_builder(cfg, act_dtype, &device)?,
            Glm5NextRoutedExperts::ModelOptNvfp4(quant.clone()),
        ),
    };
    #[allow(unused_mut)]
    let mut model = Glm5NextModel::new_stage(cfg, vb, &comm, act_dtype, &experts, &spec)?;
    #[cfg(feature = "v100")]
    if spec.embed && device.is_cuda() {
        model.move_embedding_to_host()?;
    }
    let vision_cfg = hf
        .vision
        .clone()
        .filter(|_| !checkpoint.vision_files().is_empty());
    let has_vision = vision_cfg.is_some();
    let vision_proc_cfg = match &vision_cfg {
        Some(vcfg) => Some(Glm5NextImageProcessorConfig::from_checkpoint_dir(
            &dir,
            Some(vcfg),
        )?),
        None => None,
    };
    if let (true, Some(vcfg), Some(proc_cfg)) = (spec.embed, &vision_cfg, &vision_proc_cfg) {
        let v_begin = Instant::now();
        let v_vb = checkpoint
            .vision_var_builder(act_dtype, &device)?
            .expect("vision_files checked non-empty");
        let tower = Glm5NextVisionTower::load(vcfg, v_vb.pp("model").pp("visual"), &comm)?;
        model.set_vision(tower, proc_cfg.clone());
        info!(
            "GLM-5.3 rank {}: loaded TP-sharded vision tower (depth={}, tp={}) in {:.2} s",
            comm.rank(),
            vcfg.depth,
            comm.world_size(),
            v_begin.elapsed().as_secs_f64()
        );
    }
    let staged = pipeline_stage().is_some();
    let pld_mode = options.serve.pld.effective();
    let stage_model = match &options.drafter {
        Some(drafter_dir) => {
            #[cfg(feature = "v100")]
            {
                let loaded = Glm5NextStageModel::with_drafter_comm(
                    model,
                    &dir,
                    drafter_dir,
                    options.drafter_exec,
                    staged,
                    Some(&comm),
                )?
                .with_pld_mode(pld_mode);
                if let Some((weight_bytes, drafter_tp, w8)) = loaded.drafter_stats() {
                    info!(
                        "GLM-5.3 rank {}: loaded DFlash2 drafter from {} ({} MiB, tp={}, w8={}, spec_k={}, exec={}, pld={})",
                        comm.rank(),
                        drafter_dir.display(),
                        weight_bytes >> 20,
                        drafter_tp,
                        w8,
                        options.spec_k,
                        options.drafter_exec,
                        pld_mode
                    );
                }
                loaded
            }
            #[cfg(not(feature = "v100"))]
            {
                let _ = (drafter_dir, staged, pld_mode);
                bail!("GLM-5.3 DFlash2 speculative decoding needs the v100 build");
            }
        }
        None => {
            #[cfg(feature = "v100")]
            if pld_mode == crate::models::glm5_next::pld::PldMode::On && device.is_cuda() {
                info!(
                    "GLM-5.3 rank {}: enabled standalone PLD speculative decoding (spec_k={})",
                    comm.rank(),
                    options.spec_k
                );
                Glm5NextStageModel::with_standalone_pld(model, staged)?
            } else {
                Glm5NextStageModel::plain(model).with_pld_mode(pld_mode)
            }
            #[cfg(not(feature = "v100"))]
            {
                let _ = staged;
                Glm5NextStageModel::plain(model).with_pld_mode(pld_mode)
            }
        }
    };
    #[cfg(feature = "v100")]
    if let Device::Cuda(dev) = &device {
        crate::pipeline::cuda_graph::trim_cuda_graph_memory(&dev.cuda_stream())?;
    }
    let sync = Instant::now();
    device.synchronize()?;
    let (load_s, sync_s, report) = (
        begin.elapsed().as_secs_f64(),
        sync.elapsed().as_secs_f64(),
        mark.report(),
    );
    if let Some(dir) = &options.digest_dir {
        write_digests(
            dir,
            pipeline_stage().map(|stage| stage.index()),
            comm.rank(),
        )?;
    }
    info!(
        "GLM-5.3 rank {} loaded in {load_s:.1} s (final device sync {sync_s:.1} s); {report}",
        comm.rank()
    );

    let tp_size = comm.world_size();
    let gather = (tp_size > 1).then(|| AllGather::new(&comm, 0));
    let master_pid = if let Some(g) = gather.as_ref() {
        let pid = std::process::id();
        let hi_in = if comm.rank() == 0 {
            (pid >> 16) as usize
        } else {
            MAX_POOL_POSITIONS
        };
        let lo_in = if comm.rank() == 0 {
            (pid & 0xffff) as usize
        } else {
            MAX_POOL_POSITIONS
        };
        let hi = gather_min(g, &device, hi_in)? as u32;
        let lo = gather_min(g, &device, lo_in)? as u32;
        (hi << 16) | lo
    } else {
        std::process::id()
    };
    let stage_tag = pipeline_stage().map_or(0u64, |s| (s.index() as u64) + 1);
    let shm_session_tag = (stage_tag << 32) | u64::from(master_pid.max(1));
    let pp_p2p_ok = staged
        && agree_kv_positions(
            usize::from(crate::models::glm5_next::pp_scaled::probe_local_stage_p2p(
                tp_size,
            )),
            &comm,
            &device,
            gather.as_ref(),
        )? == 1;
    let stream_elems = cfg.mhc_expansion_rate * cfg.hidden_size;
    #[cfg(feature = "v100")]
    let (handoff, handoff_bridge) = if staged {
        let front_taps = if stage_model.uses_tapped_handoff() {
            stage_model.front_taps()
        } else {
            0
        };
        let (spec_out, bridge) = crate::models::glm5_next::pp_scaled::build_staged_handoff(
            crate::models::glm5_next::pp_scaled::StagedHandoffInit {
                pp_p2p_ok,
                stream_elems,
                front_taps,
                is_receiver: !spec.embed,
                rank: comm.rank(),
                tp_size,
                pass_rows: options.pass_rows.get(),
                handoff: options.handoff,
                device: &device,
                comm: &comm,
                gather: gather.as_ref(),
            },
        )?;
        (spec_out, Some(bridge))
    } else {
        (handoff_spec(stream_elems, STREAM_DTYPE)?, None)
    };
    #[cfg(not(feature = "v100"))]
    let handoff = handoff_spec(stream_elems, STREAM_DTYPE)?;

    let mla_layers = spec
        .layers
        .clone()
        .filter(|&layer| cfg.layer_type(layer) == Glm5NextLayerType::MlaAttention)
        .count();
    let max_stage_mla_layers = if staged {
        let other_mla_layers = (0..cfg.num_hidden_layers)
            .filter(|layer| {
                !spec.layers.contains(layer)
                    && cfg.layer_type(*layer) == Glm5NextLayerType::MlaAttention
            })
            .count();
        mla_layers.max(other_mla_layers)
    } else {
        mla_layers
    };
    let dcp_size = stage_model.inner().tp_plan().dcp_size;
    let token_bytes = options.kv.token_bytes_for_dcp(dcp_size);
    let per_position = token_bytes * mla_layers.max(1);
    let pass_cost_bytes = chunk_policy::PassCost::for_tp(cfg, stage_model.inner().tp_plan())
        .bytes(options.pass_rows.get());
    let pass_cost_mib = pass_cost_bytes.div_ceil(MIB_BYTES as u64);
    let (runtime_reserve_mib, non_kv_reserve_mib) =
        if options.headroom_mib == super::options::DEFAULT_HEADROOM_MIB {
            let rt = chunk_policy::RUNTIME_GRAPH_RESERVE_MIB as u64;
            (rt, rt + pass_cost_mib)
        } else {
            let total = options.headroom_mib as u64;
            (total.saturating_sub(pass_cost_mib), total)
        };
    let mem_available_bytes = host_mem_available_bytes();
    let num_stages = if staged { STAGES } else { 1 };
    let free_bytes = free_device_bytes(&device)?;
    let tiered_plan = match tiered_pool_config(options.kv, dcp_size, HotWindowPolicy::from_env()) {
        Some(base_spec) => {
            let local_cold_ram =
                resolve_cold_ram_budget_bytes_for(tp_size, num_stages, mem_available_bytes);
            let agreed_cold_mib =
                agree_kv_positions(local_cold_ram / MIB_BYTES, &comm, &device, gather.as_ref())?;
            let cold_ram_bytes = agreed_cold_mib.saturating_mul(MIB_BYTES);
            let host_cap_hint = ((cold_ram_bytes / SUPER_SLAB_BYTES)
                .saturating_mul(BLOCKS_PER_SUPER_SLAB)
                / mla_layers.max(1))
            .saturating_mul(BLOCK_TOKENS);
            let kv_hint = options.kv_tokens.map_or(host_cap_hint, |v| v.get());
            let shard_world = kpool_shard_island_world(tp_size, Some(kv_hint));
            let tier_spec = base_spec.with_kpool_shard_world(shard_world);
            let max_hot_seqs = resolve_max_hot_seqs().clamp(1, MAX_TIERED_HOT_SEQS);
            Some(resolve_tiered_kv_pool_plan(TieredPoolPlanInput {
                tier_spec,
                mla_layers,
                max_stage_mla_layers,
                free_bytes,
                non_kv_reserve_bytes: non_kv_reserve_mib << 20,
                cold_ram_bytes,
                max_hot_seqs,
            }))
        }
        None => None,
    };
    if let Some(plan) = &tiered_plan {
        configure_shared_cold_arena_shm(&device, comm.rank(), tp_size, shm_session_tag)?;
        configure_shared_cold_arena_budget_mib(&device, plan.cold_ram_bytes / MIB_BYTES)?;
        let shard_world = plan.tier_spec.kpool_shard_world.max(1);
        configure_kpool_island_sharding(&device, comm.rank() % shard_world, shard_world)?;
    }
    let (admission_bytes_per_position, tiered_admission, local_positions) = match &tiered_plan {
        Some(plan) => (
            plan.admission_bytes_per_position,
            Some(TieredAdmissionSpec {
                hot_gpu_tokens: plan.tier_spec.hot_gpu_tokens,
                hot_ring_bytes: plan.hot_ring_admission_bytes,
                cold_bytes_per_position: plan.cold_bytes_per_admission_position,
            }),
            plan.local_positions,
        ),
        None => {
            let local_pos = match free_bytes {
                Some(free) => kv_positions(free, non_kv_reserve_mib << 20, per_position),
                None => MAX_POOL_POSITIONS,
            };
            (token_bytes * max_stage_mla_layers.max(1), None, local_pos)
        }
    };
    let pool = agree_kv_positions(local_positions, &comm, &device, gather.as_ref())?;
    let kv_tokens = options
        .kv_tokens
        .map_or(pool, |wanted| wanted.get().min(pool));
    if let Some(plan) = &tiered_plan {
        let hot_ring_mib = plan.hot_ring_reserve_bytes.div_ceil(MIB_BYTES as u64);
        let cold_ram_mib = plan.cold_ram_bytes / MIB_BYTES;
        anyhow::ensure!(
            kv_tokens > 0,
            "no KV positions fit under tiered cold KV (runtime={runtime_reserve_mib} MiB, pass={pass_cost_mib} MiB, hot_rings={hot_ring_mib} MiB for max_hot_seqs={}, cold_ram={cold_ram_mib} MiB)",
            plan.max_hot_seqs,
        );
    } else {
        anyhow::ensure!(
            kv_tokens > 0,
            "no device memory is left for the KV cache after the {non_kv_reserve_mib} MiB reserve ({runtime_reserve_mib} MiB runtime + {pass_cost_mib} MiB pass)",
        );
    }
    let max_seq_len = match &tiered_plan {
        Some(_) => requested_len.min(kv_tokens).min(MAX_TIER_TOKENS),
        None => requested_len.min(kv_tokens),
    };
    if let Some(plan) = &tiered_plan {
        let hot_ring_mib = plan.hot_ring_reserve_bytes.div_ceil(MIB_BYTES as u64);
        let pool_cache_mib = plan
            .cold_pool_cache_reserve_bytes
            .div_ceil(MIB_BYTES as u64);
        let cold_ram_mib = plan.cold_ram_bytes / MIB_BYTES;
        info!(
            "GLM-5.3 rank {}: tiered KV pool {kv_tokens} positions (kpool={} B/pos, kpool_shard={}, hot_window={} tok, max_hot_seqs={}, hot_ring_reserve={} MiB, pool_cache={} MiB, cold_ram={} MiB, hbm_cap={}, host_cap={}), max_seq_len={max_seq_len}",
            comm.rank(),
            plan.per_position_hbm,
            plan.tier_spec.kpool_shard_world,
            plan.tier_spec.hot_gpu_tokens,
            plan.max_hot_seqs,
            hot_ring_mib,
            pool_cache_mib,
            cold_ram_mib,
            plan.hbm_kpool_positions,
            plan.host_ram_positions,
        );
    } else {
        info!(
            "GLM-5.3 rank {}: KV pool {kv_tokens} positions ({} B each here, this rank could hold {local_positions}), max_seq_len={max_seq_len}",
            comm.rank(),
            per_position
        );
    }
    // Agreed whatever the switches say, so every rank of every stage takes part in the same exchanges.
    let kv_hbm_bytes = match &tiered_plan {
        Some(plan) => (kv_tokens as u64)
            .saturating_mul(plan.per_position_hbm as u64)
            .saturating_add(plan.hot_ring_reserve_bytes)
            .saturating_add(plan.cold_pool_cache_reserve_bytes),
        None => (kv_tokens as u64).saturating_mul(per_position as u64),
    };
    let local_pass_mib = free_bytes.map_or(MAX_POOL_POSITIONS, |free| {
        (free
            .saturating_sub(kv_hbm_bytes)
            .saturating_sub(runtime_reserve_mib << 20)
            >> 20) as usize
    });
    let agreed_pass_mib = agree_kv_positions(local_pass_mib, &comm, &device, gather.as_ref())?;
    stage_model
        .inner()
        .declare_pass_budget(chunk_policy::PassBudget::from_mib(agreed_pass_mib))?;
    let mut eos = calculate_eos_tokens(&chat_template, generation_config.as_ref(), &tokenizer);
    for &id in &hf.eos_token_ids {
        if !eos.contains(&id) {
            eos.push(id);
        }
    }
    let step_eos = eos.clone();
    let serve = if stage_model.state_ops().is_none() {
        options.serve.with_ungrowable_floor()
    } else {
        options.serve
    };
    let think_ids = match (
        tokenizer.token_to_id(super::think_guard::THINK_OPEN_TOKEN),
        tokenizer.token_to_id(super::think_guard::THINK_CLOSE_TOKEN),
    ) {
        (Some(open), Some(close)) if open != close => {
            Some(super::think_guard::ThinkIds { open, close })
        }
        _ => None,
    };
    let think_policy = super::think_guard::ThinkPolicy {
        ids: think_ids,
        max_tokens: crate::perf_flags::max_think_tokens(),
        detect_loop: crate::perf_flags::think_loop_breaker_enabled(),
        adaptive_spec_k: crate::perf_flags::adaptive_spec_k_enabled(),
    };
    if comm.rank() == 0 && spec.head {
        info!(
            "GLM-5.3 think policy: ids={:?}, max_tokens={:?}, detect_loop={}, adaptive_spec_k={}",
            think_policy.ids,
            think_policy.max_tokens,
            think_policy.detect_loop,
            think_policy.adaptive_spec_k
        );
    }
    let tp_vote_ring = if tp_size > 1 && tp_size <= MAX_VOTE_RANKS {
        let session = format!("glm5_tp_{master_pid}");
        Some(StageVoteRing::open(&session, tp_size, comm.rank())?)
    } else {
        None
    };
    let local_ram_cache_mib = options.ram_cache.resolve_mib(AutoHostRamCtx {
        model_cfg: cfg,
        spec_layers: &spec.layers,
        kv_format: options.kv,
        tp_size,
        num_stages,
        is_cuda: device.is_cuda(),
        mem_available_bytes,
    });
    let effective_ram_cache_mib = match options.ram_cache {
        RamCacheCap::Auto => {
            agree_kv_positions(local_ram_cache_mib, &comm, &device, gather.as_ref())?
        }
        RamCacheCap::Mib(mib) => mib,
    };
    if comm.rank() == 0 && spec.head {
        if options.ram_cache == RamCacheCap::Auto {
            info!(
                "GLM-5.3 Host-RAM prefix cache auto-sized to {} MiB/rank (MemAvailable={} GiB)",
                effective_ram_cache_mib,
                mem_available_bytes.unwrap_or(0) >> 30,
            );
        } else if should_advise_legacy_ram_cache(
            options.ram_cache,
            requested_len,
            mem_available_bytes,
        ) {
            warn!(
                "GLM-5.3 Host-RAM prefix cache is ram_cache={} MiB/rank with max_model_len={} on a {} GiB MemAvailable host; consider ram_cache=auto or ram_cache=16384 for full long-prompt prefix hits",
                effective_ram_cache_mib,
                requested_len,
                mem_available_bytes.unwrap_or(0) >> 30,
            );
        }
    }
    let llg_factory = build_llg_factory(tokenizer.clone())?;
    let tool_draft_vocab = Arc::new(super::tool_json_draft::ToolDraftVocab::from_llg(
        &llg_factory,
        &step_eos,
    ));
    let mut runner = Glm5NextRunner::new(
        stage_model,
        RunnerConfig {
            kv: options.kv,
            handoff: options.handoff,
            pass_rows: options.pass_rows.get(),
            shared_rows: options.shared_rows.get(),
            depth: options.depth,
            head: options.head,
            decode: options.decode,
            microbatches: options.microbatches,
            kv_tokens,
            gpu_cache_mib: options.gpu_cache_mib,
            ram_cache_mib: effective_ram_cache_mib,
            serve,
            spec_k: options.spec_k,
        },
        comm.rank(),
        tp_size,
        gather,
    )
    .with_think_policy(think_policy)
    .with_tool_draft_vocab(tool_draft_vocab);
    if let Some(ring) = tp_vote_ring {
        if staged {
            runner.set_stage_vote_ring(ring);
        } else {
            runner.set_vote_ring(ring);
        }
    }
    #[cfg(feature = "v100")]
    let runner = runner.with_handoff_bridge(handoff_bridge);
    let mut processor = Glm5NextStepProcessor::new(
        max_seq_len,
        runner.reserve_policy(),
        runner.length_caps(),
        step_eos,
    );
    if let Some(proc_cfg) = vision_proc_cfg {
        processor = processor.with_vision(proc_cfg, hf.vision_tokens, spec.embed);
    }
    let input_modalities = if has_vision {
        vec![SupportedModality::Text, SupportedModality::Vision]
    } else {
        vec![SupportedModality::Text]
    };
    let generation_defaults = generation_config
        .as_ref()
        .and_then(GenerationConfig::generation_defaults);
    let metadata = Arc::new(GeneralMetadata {
        max_seq_len,
        llg_factory: Some(llg_factory),
        no_kv_cache: false,
        no_prefix_cache: true,
        num_hidden_layers: cfg.num_hidden_layers,
        eos_tok: eos,
        kind,
        is_xlora: false,
        activation_dtype: act_dtype,
        sliding_window: None,
        cache_config: None,
        cache_engine: None,
        model_metadata: Some(Arc::new(ModelConfigMetadata {
            max_seq_len,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: 1,
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: cfg.qk_head_dim(),
            v_head_dim: cfg.v_head_dim,
            kv_cache_layout: KvCacheLayout::Standard,
        })),
        modalities: Modalities {
            input: input_modalities,
            output: vec![SupportedModality::Text],
        },
        loaded_for_uqff_write: false,
    });
    Ok(Glm5NextHfPipeline {
        runner,
        tokenizer: Arc::new(tokenizer),
        chat_template: Arc::new(chat_template),
        model_id,
        metadata,
        generation_defaults,
        processor: Arc::new(processor),
        dummy_cache: dummy_cache(),
        handoff,
        options,
        tp_size,
        pp_p2p_ok,
        has_vision,
        admission_bytes_per_position,
        tiered_admission,
        pending_tokens: std::sync::Mutex::new(None),
    })
}

#[cfg(test)]
mod tests {
    use super::{resolve_tiered_kv_pool_plan, TieredPoolPlanInput, MIB_BYTES};
    use crate::models::glm5_next::{
        config::Glm5NextKvFormat,
        mla::cold_tier::{
            resolve_cold_ram_budget_bytes_from, tiered_pool_config, HotWindowPolicy,
            BLOCKS_PER_SUPER_SLAB, SHARED_COMPACT_WORKSPACE_RESERVE_BYTES, SUPER_SLAB_BYTES,
        },
    };
    use crate::v100::glm5_mla_tier::BLOCK_TOKENS;

    #[test]
    fn tiered_kv_pool_plan_unlocks_2m_tokens_within_htp8_v100_vram() {
        let tier_spec =
            tiered_pool_config(Glm5NextKvFormat::I8G64, 1, HotWindowPolicy::Tokens(32_768))
                .expect("explicit 32K window activates tiered KV");
        let mla_layers = 11usize;
        let max_hot_seqs = 8usize;
        // 8x V100 32GB after weights: ~5.5 GiB free device RAM, ~1.9 GiB runtime+pass headroom.
        let free_bytes = 5_530u64 * (MIB_BYTES as u64);
        let non_kv_reserve = 1_892u64 * (MIB_BYTES as u64);
        let cold_ram_bytes = resolve_cold_ram_budget_bytes_from(Some("16384"), 8, None);

        let plan = resolve_tiered_kv_pool_plan(TieredPoolPlanInput {
            tier_spec,
            mla_layers,
            max_stage_mla_layers: mla_layers,
            free_bytes: Some(free_bytes),
            non_kv_reserve_bytes: non_kv_reserve,
            cold_ram_bytes,
            max_hot_seqs,
        });
        assert_eq!(plan.per_position_hbm, 64 * mla_layers);
        assert_eq!(plan.admission_bytes_per_position, 64 * mla_layers);
        assert_eq!(
            plan.hot_ring_reserve_bytes,
            (max_hot_seqs as u64) * (35 * 540_672 * mla_layers) as u64
                + SHARED_COMPACT_WORKSPACE_RESERVE_BYTES as u64
        );
        assert!(plan.hbm_kpool_positions >= 2_097_152);
        assert_eq!(
            plan.host_ram_positions,
            ((16_384 * MIB_BYTES / SUPER_SLAB_BYTES) * BLOCKS_PER_SUPER_SLAB / mla_layers)
                * BLOCK_TOKENS
        );
        assert!(plan.local_positions >= 2_097_152);
    }

    #[test]
    fn tiered_kv_pool_plan_clamps_to_smaller_of_hbm_and_host_ram() {
        let tier_spec =
            tiered_pool_config(Glm5NextKvFormat::I8G64, 1, HotWindowPolicy::Tokens(32_768))
                .expect("explicit 32K window activates tiered KV");
        let mla_layers = 11usize;
        let gib = 1024u64 * 1024 * 1024;
        // Auto cold budget on 250 GiB / 8 ranks = 8000 MiB/rank (~1.116M cold positions).
        let auto_cold = resolve_cold_ram_budget_bytes_from(None, 8, Some(250 * gib));
        let host_bound = resolve_tiered_kv_pool_plan(TieredPoolPlanInput {
            tier_spec,
            mla_layers,
            max_stage_mla_layers: mla_layers,
            free_bytes: Some(6_000 * (MIB_BYTES as u64)),
            non_kv_reserve_bytes: 1_892 * (MIB_BYTES as u64),
            cold_ram_bytes: auto_cold,
            max_hot_seqs: 8,
        });
        assert_eq!(host_bound.local_positions, host_bound.host_ram_positions);
        assert!(host_bound.local_positions > 1_048_576);
        assert!(host_bound.local_positions < 2_097_152);

        // Tight HBM free budget clamps below host RAM capacity.
        let hbm_bound = resolve_tiered_kv_pool_plan(TieredPoolPlanInput {
            tier_spec,
            mla_layers,
            max_stage_mla_layers: mla_layers,
            free_bytes: Some(3_000 * (MIB_BYTES as u64)),
            non_kv_reserve_bytes: 1_892 * (MIB_BYTES as u64),
            cold_ram_bytes: auto_cold,
            max_hot_seqs: 8,
        });
        assert_eq!(hbm_bound.hbm_kpool_positions, 0);
        assert_eq!(hbm_bound.local_positions, 0);
    }

    #[test]
    fn tiered_kv_pool_plan_unlocks_8m_tokens_for_16x512k_with_island_kpool_and_shm_dedup() {
        use super::MAX_TIERED_KV_TOKENS;
        use crate::models::glm5_next::mla::cold_tier::{
            cold_shm_arena_count_from, kpool_shard_island_world_from, MAX_TIERED_HOT_SEQS,
        };
        use crate::v100::glm5_mla_tier::MAX_TIER_TOKENS;

        let base_spec =
            tiered_pool_config(Glm5NextKvFormat::I8G64, 1, HotWindowPolicy::Tokens(8_192))
                .expect("explicit 8K window activates tiered KV");
        let shard_world = kpool_shard_island_world_from(None, 8, Some(MAX_TIERED_KV_TOKENS));
        assert_eq!(shard_world, 4);
        let tier_spec = base_spec.with_kpool_shard_world(shard_world);
        assert_eq!(tier_spec.kpool_bytes_per_token_per_layer, 16);

        let mla_layers = 11usize;
        // 8x V100 HTP8 after weights: ~5.4 GiB free HBM, ~1.89 GiB runtime+pass headroom.
        let free_bytes = 5_400u64 * (MIB_BYTES as u64);
        let non_kv_reserve = 1_892u64 * (MIB_BYTES as u64);
        // 16x512K = 8M tokens needs ~64 GiB cold arena per island (2 islands on HTP8 with shm dedup).
        let cold_ram_bytes = resolve_cold_ram_budget_bytes_from(Some("65536"), 2, None);

        let plan = resolve_tiered_kv_pool_plan(TieredPoolPlanInput {
            tier_spec,
            mla_layers,
            max_stage_mla_layers: mla_layers,
            free_bytes: Some(free_bytes),
            non_kv_reserve_bytes: non_kv_reserve,
            cold_ram_bytes,
            max_hot_seqs: 32,
        });
        assert_eq!(plan.max_hot_seqs, MAX_TIERED_HOT_SEQS);
        assert_eq!(plan.per_position_hbm, 16 * mla_layers);
        assert_eq!(
            plan.cold_pool_cache_reserve_bytes,
            tier_spec.cold_pool_cache_bytes as u64
        );
        assert!(plan.hbm_kpool_positions >= MAX_TIERED_KV_TOKENS);
        assert!(plan.host_ram_positions >= MAX_TIERED_KV_TOKENS);
        assert_eq!(plan.local_positions, MAX_TIERED_KV_TOKENS);
        // Per-sequence max_seq_len remains safely clamped to MAX_TIER_TOKENS (1M).
        let max_seq_len = 2_097_152usize
            .min(plan.local_positions)
            .min(MAX_TIER_TOKENS);
        assert_eq!(max_seq_len, MAX_TIER_TOKENS);
        assert_eq!(
            cold_shm_arena_count_from(Some("0"), 8, 1),
            8,
            "disabled shm dedup keeps 8 private arenas"
        );
    }
}
