use std::{
    collections::HashMap,
    mem::size_of,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex,
    },
};

use candle_core::{DType, Device, Result, Tensor};

use super::{
    qsa::{HostQsaLayerSnapshot, QsaSessionBuffers},
    HostSessionAuxiliaryOwner, HostSessionAuxiliaryState, HostSessionContext,
    HostSessionPauseInputs, PausedHostSession,
};
use crate::{
    kv_cache::{
        HybridCache, HybridCacheConfig, HybridLayerType, RecurrentLayerConfig, RecurrentStateSpec,
    },
    paged_attention::{
        CacheConfig, CacheEngine, KVCacheManager, KvCacheLayout, KvSessionLayerLayout,
        KvSessionLayout, KvSessionPlan, ModelConfigMetadata, PagedCacheType,
    },
    sequence::{host_session_test_sequence, Sequence, SequenceState},
};

const SEQUENCE_ID: usize = 0;
const WRONG_SEQUENCE_ID: usize = 99;
const TOKEN_COUNT: usize = 8;
const COMPUTED_TOKENS: usize = TOKEN_COUNT - 1;
const PAGE_TOKENS: usize = 4;
const PHYSICAL_PAGES: usize = 8;
const MODEL_LAYERS: usize = 4;
const ATTENTION_LAYERS: [usize; 2] = [1, 3];
const PLE_LAYER: usize = 2;
const KV_WIDTH: usize = 2;
const ALLOCATION_HEAD_DIM: usize = 8;
const MODEL_HIDDEN_SIZE: usize = 16;
const MODEL_KV_HEADS: usize = 1;
const MODEL_QUERY_HEADS: usize = 2;
const KV_GROUP_ID: u32 = 0;
const QSA_RATIO: usize = 4;
const QSA_WIDTH: usize = 4;
const RAW_WIDTH: usize = 2 * QSA_WIDTH;
const GDN_HEADS: usize = 2;
const GDN_KEY_DIM: usize = 2;
const GDN_VALUE_DIM: usize = 3;
const CONV_DIM: usize = 2;
const GDN_CONV_WIDTH: usize = 3;
const PLE_CONV_WIDTH: usize = 2;
const PLE_STATE_WIDTH: usize = 3;
const CONV_BITS: u16 = 0x8000;
const GDN_VALUE: f32 = 3.5;
const PLE_VALUE: f32 = 9.25;
const KEY_VALUES: [f32; 2] = [11., 17.];
const VALUE_VALUES: [f32; 2] = [13., 19.];
const QSA_KEY_VALUE: f32 = 23.;
const QSA_RAW_VALUE: f32 = 29.;
const QSA_TAIL_VALUE: f32 = 31.;
const QSA_ROPE_VALUE: f32 = 37.;
const EXPECTED_KV_BYTES: usize =
    ATTENTION_LAYERS.len() * COMPUTED_TOKENS * KV_WIDTH * 2 * size_of::<f32>();
const EXPECTED_RECURRENT_BYTES: usize =
    CONV_DIM * (GDN_CONV_WIDTH + PLE_CONV_WIDTH) * size_of::<half::f16>()
        + (GDN_HEADS * GDN_KEY_DIM * GDN_VALUE_DIM + PLE_STATE_WIDTH) * size_of::<f32>();
const EXPECTED_QSA_BYTES: usize =
    (ATTENTION_LAYERS.len() * (COMPUTED_TOKENS / QSA_RATIO) * QSA_WIDTH
        + COMPUTED_TOKENS * RAW_WIDTH
        + (QSA_RATIO - 1) * QSA_WIDTH
        + QSA_WIDTH)
        * size_of::<f32>();

struct AuxiliaryLayer {
    keys: Tensor,
    raw: Option<Tensor>,
    tail: Option<(Tensor, Tensor)>,
}

impl AuxiliaryLayer {
    fn buffers(&self) -> QsaSessionBuffers<'_> {
        QsaSessionBuffers {
            block_keys: &self.keys,
            raw: self.raw.as_ref(),
            tail: self.tail.as_ref().map(|(raw, rope)| (raw, rope)),
            ratio: QSA_RATIO,
        }
    }

    fn aliases(&self) -> Vec<Tensor> {
        let mut aliases = vec![self.keys.clone()];
        aliases.extend(self.raw.iter().cloned());
        if let Some((raw, rope)) = &self.tail {
            aliases.extend([raw.clone(), rope.clone()]);
        }
        aliases
    }
}

struct AuxiliaryFixture {
    layers: Vec<AuxiliaryLayer>,
    reject_last_validation: AtomicBool,
    restore_calls: AtomicUsize,
}

struct AuxiliarySnapshot(Vec<HostQsaLayerSnapshot>);

impl HostSessionAuxiliaryState for AuxiliarySnapshot {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn bytes(&self) -> usize {
        self.0.iter().map(HostQsaLayerSnapshot::bytes).sum()
    }
}

impl HostSessionAuxiliaryOwner for AuxiliaryFixture {
    fn capture_host_session_auxiliary(
        &self,
        context: &HostSessionContext,
    ) -> Result<Box<dyn HostSessionAuxiliaryState>> {
        let layers = self
            .layers
            .iter()
            .map(|layer| layer.buffers().capture(context))
            .collect::<Result<Vec<_>>>()?;
        Ok(Box::new(AuxiliarySnapshot(layers)))
    }

    fn validate_host_session_auxiliary(
        &self,
        context: &HostSessionContext,
        state: &dyn HostSessionAuxiliaryState,
    ) -> Result<()> {
        let snapshot = state
            .as_any()
            .downcast_ref::<AuxiliarySnapshot>()
            .ok_or_else(|| candle_core::Error::msg("unexpected auxiliary snapshot type"))?;
        if snapshot.0.len() != self.layers.len() {
            candle_core::bail!("auxiliary layer count changed");
        }
        for (index, (live, saved)) in self.layers.iter().zip(&snapshot.0).enumerate() {
            live.buffers().validate_restore(context, saved)?;
            if index + 1 == self.layers.len() && self.reject_last_validation.load(Ordering::Relaxed)
            {
                candle_core::bail!("injected final auxiliary layer validation failure");
            }
        }
        Ok(())
    }

    fn restore_host_session_auxiliary(
        &self,
        context: &HostSessionContext,
        state: &dyn HostSessionAuxiliaryState,
    ) -> Result<()> {
        self.validate_host_session_auxiliary(context, state)?;
        let snapshot = state.as_any().downcast_ref::<AuxiliarySnapshot>().unwrap();
        for (live, saved) in self.layers.iter().zip(&snapshot.0) {
            live.buffers().restore_in_place(context, saved)?;
        }
        self.restore_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

struct Fixture {
    engine: CacheEngine,
    manager: KVCacheManager,
    recurrent: Mutex<HybridCache>,
    auxiliary: AuxiliaryFixture,
    context: HostSessionContext,
    kv_aliases: Vec<(Tensor, Tensor)>,
    recurrent_aliases: Vec<(Tensor, Tensor)>,
}

impl Fixture {
    fn new() -> Result<Self> {
        let model = ModelConfigMetadata {
            max_seq_len: TOKEN_COUNT,
            num_layers: MODEL_LAYERS,
            hidden_size: MODEL_HIDDEN_SIZE,
            num_kv_heads: MODEL_KV_HEADS,
            num_attn_heads: MODEL_QUERY_HEADS,
            sliding_window: None,
            k_head_dim: ALLOCATION_HEAD_DIM,
            v_head_dim: ALLOCATION_HEAD_DIM,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let engine = CacheEngine::new(
            &model,
            &CacheConfig {
                block_size: PAGE_TOKENS,
                num_gpu_blocks: PHYSICAL_PAGES,
                cache_type: PagedCacheType::Native,
                kv_cache_group_ids: vec![KV_GROUP_ID],
            },
            DType::F32,
            &Device::Cpu,
            vec![],
        )?;
        let empty = Tensor::zeros(0, DType::F32, &Device::Cpu)?;
        let mut cache = vec![(empty.clone(), empty); MODEL_LAYERS];
        let mut kv_aliases = Vec::new();
        for (index, &layer) in ATTENTION_LAYERS.iter().enumerate() {
            let key = Tensor::full(
                KEY_VALUES[index],
                (PHYSICAL_PAGES, 1, 1, PAGE_TOKENS, KV_WIDTH),
                &Device::Cpu,
            )?;
            let value = Tensor::full(
                VALUE_VALUES[index],
                (PHYSICAL_PAGES, 1, KV_WIDTH, PAGE_TOKENS),
                &Device::Cpu,
            )?;
            cache[layer] = (key.clone(), value.clone());
            kv_aliases.push((key, value));
        }
        *engine.get_kv_cache() = cache;
        let mut manager =
            KVCacheManager::new(PHYSICAL_PAGES, PAGE_TOKENS, false, vec![KV_GROUP_ID]);
        let block_ids = manager
            .allocate_slots(SEQUENCE_ID, TOKEN_COUNT, &[])
            .expect("fixture has enough pages");
        let config = HybridCacheConfig {
            layer_types: vec![
                HybridLayerType::Recurrent,
                HybridLayerType::Attention,
                HybridLayerType::Recurrent,
                HybridLayerType::Attention,
            ],
            max_seq_len: TOKEN_COUNT,
            recurrent: RecurrentLayerConfig {
                conv_dim: CONV_DIM,
                conv_width: GDN_CONV_WIDTH,
                state: RecurrentStateSpec::Gdn {
                    heads: GDN_HEADS,
                    key_dim: GDN_KEY_DIM,
                    value_dim: GDN_VALUE_DIM,
                },
                recurrent_dtype: Some(DType::F32),
            },
        };
        let mut overrides = HashMap::new();
        overrides.insert(
            PLE_LAYER,
            RecurrentLayerConfig {
                conv_dim: CONV_DIM,
                conv_width: PLE_CONV_WIDTH,
                state: RecurrentStateSpec::Opaque {
                    dims: vec![PLE_STATE_WIDTH],
                },
                recurrent_dtype: Some(DType::F32),
            },
        );
        let mut recurrent = HybridCache::new_with_recurrent_overrides(
            config,
            DType::F16,
            &[Device::Cpu, Device::Cpu, Device::Cpu, Device::Cpu],
            &overrides,
        )?;
        let slot_idx = recurrent.allocate_seq(SEQUENCE_ID)?;
        let mut recurrent_aliases = Vec::new();
        for (layer, cache) in recurrent.caches.iter().enumerate() {
            let Some(pool) = cache.as_recurrent_pool() else {
                continue;
            };
            let conv = pool.conv_state.narrow(0, slot_idx, 1)?;
            pool.conv_state.slice_set(
                &Tensor::from_vec(
                    vec![half::f16::from_bits(CONV_BITS); conv.elem_count()],
                    conv.shape(),
                    &Device::Cpu,
                )?,
                0,
                slot_idx,
            )?;
            let state = pool.recurrent_state.narrow(0, slot_idx, 1)?;
            pool.recurrent_state.slice_set(
                &Tensor::full(
                    if layer == PLE_LAYER {
                        PLE_VALUE
                    } else {
                        GDN_VALUE
                    },
                    state.shape(),
                    &Device::Cpu,
                )?,
                0,
                slot_idx,
            )?;
            recurrent_aliases.push((pool.conv_state.clone(), pool.recurrent_state.clone()));
        }
        let keys_shape = (PHYSICAL_PAGES * PAGE_TOKENS / QSA_RATIO, QSA_WIDTH);
        let auxiliary = AuxiliaryFixture {
            layers: vec![
                AuxiliaryLayer {
                    keys: Tensor::full(QSA_KEY_VALUE, keys_shape, &Device::Cpu)?,
                    raw: Some(Tensor::full(
                        QSA_RAW_VALUE,
                        (PHYSICAL_PAGES * PAGE_TOKENS, RAW_WIDTH),
                        &Device::Cpu,
                    )?),
                    tail: None,
                },
                AuxiliaryLayer {
                    keys: Tensor::full(QSA_KEY_VALUE, keys_shape, &Device::Cpu)?,
                    raw: None,
                    tail: Some((
                        Tensor::full(
                            QSA_TAIL_VALUE,
                            (slot_idx + 1, QSA_RATIO - 1, QSA_WIDTH),
                            &Device::Cpu,
                        )?,
                        Tensor::full(QSA_ROPE_VALUE, (slot_idx + 1, QSA_WIDTH), &Device::Cpu)?,
                    )),
                },
            ],
            reject_last_validation: AtomicBool::new(false),
            restore_calls: AtomicUsize::new(0),
        };
        Ok(Self {
            engine,
            manager,
            recurrent: Mutex::new(recurrent),
            auxiliary,
            context: HostSessionContext {
                sequence_id: SEQUENCE_ID,
                slot_idx,
                kv: KvSessionPlan {
                    block_size: PAGE_TOKENS,
                    computed_tokens: COMPUTED_TOKENS,
                    block_ids,
                    layers: ATTENTION_LAYERS
                        .iter()
                        .map(|&layer| KvSessionLayerLayout {
                            layer,
                            layout: KvSessionLayout::Standard,
                        })
                        .collect(),
                },
            },
            kv_aliases,
            recurrent_aliases,
        })
    }

    fn sequence(&self) -> Sequence {
        let mut sequence = host_session_test_sequence();
        assert_eq!(*sequence.id(), SEQUENCE_ID);
        assert_eq!(sequence.get_toks().len(), TOKEN_COUNT);
        sequence.set_state(SequenceState::RunningCompletion);
        sequence.set_num_computed_tokens(COMPUTED_TOKENS);
        sequence.set_recurrent_state_idx(Some(self.context.slot_idx));
        sequence
    }

    fn capture<'a>(&'a self, sequence: &'a mut Sequence) -> Result<PausedHostSession<'a>> {
        self.capture_with_context(sequence, self.context.clone())
    }

    fn capture_with_context<'a>(
        &'a self,
        sequence: &'a mut Sequence,
        context: HostSessionContext,
    ) -> Result<PausedHostSession<'a>> {
        PausedHostSession::capture(HostSessionPauseInputs {
            sequence,
            context,
            kv_cache: &self.engine,
            kv_manager: &self.manager,
            recurrent: self.recurrent.lock().unwrap(),
            auxiliary: &self.auxiliary,
        })
    }

    fn all_aliases(&self) -> Vec<Tensor> {
        self.kv_aliases
            .iter()
            .chain(&self.recurrent_aliases)
            .flat_map(|(first, second)| [first.clone(), second.clone()])
            .chain(
                self.auxiliary
                    .layers
                    .iter()
                    .flat_map(AuxiliaryLayer::aliases),
            )
            .collect()
    }

    fn zero_live_state(&self) -> Result<()> {
        for alias in self.all_aliases() {
            alias.zero_set()?;
        }
        Ok(())
    }

    fn assert_live_state_zero(&self) -> Result<()> {
        for alias in self.all_aliases() {
            assert!(tensor_bits(&alias)?.iter().all(|&bits| bits == 0));
        }
        Ok(())
    }
}

fn tensor_bits(tensor: &Tensor) -> Result<Vec<u32>> {
    let flat = tensor.flatten_all()?;
    match tensor.dtype() {
        DType::F16 => Ok(flat
            .to_vec1::<half::f16>()?
            .into_iter()
            .map(|value| u32::from(value.to_bits()))
            .collect()),
        DType::F32 => Ok(flat
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect()),
        _ => candle_core::bail!("unexpected fixture dtype"),
    }
}

fn assert_f32_value(tensor: &Tensor, expected: f32) -> Result<()> {
    assert!(tensor_bits(tensor)?
        .iter()
        .all(|&bits| bits == expected.to_bits()));
    Ok(())
}

#[test]
fn host_session_rejects_cuda_graph_continuations() {
    assert!(super::validate_synchronous_pause(true, true).is_err());
    assert!(super::validate_synchronous_pause(true, false).is_ok());
    assert!(super::validate_synchronous_pause(false, true).is_ok());
    assert!(super::validate_synchronous_pause(false, false).is_ok());
}

#[test]
fn host_session_joint_resume_restores_original_aliases_and_sequence() -> Result<()> {
    let fixture = Fixture::new()?;
    let mut sequence = fixture.sequence();
    let tokens = sequence.get_toks().to_vec();
    let recurrent_before = fixture
        .recurrent_aliases
        .iter()
        .map(|(conv, state)| {
            Ok((
                tensor_bits(&conv.narrow(0, fixture.context.slot_idx, 1)?)?,
                tensor_bits(&state.narrow(0, fixture.context.slot_idx, 1)?)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let paused = fixture.capture(&mut sequence)?;
    assert_eq!(paused.context(), &fixture.context);
    assert_eq!(
        paused.bytes(),
        EXPECTED_KV_BYTES + EXPECTED_RECURRENT_BYTES + EXPECTED_QSA_BYTES
    );
    fixture.zero_live_state()?;
    fixture.assert_live_state_zero()?;
    paused.resume()?;
    assert_eq!(sequence.get_toks(), tokens);
    assert_eq!(sequence.num_computed_tokens(), COMPUTED_TOKENS);
    assert_eq!(
        sequence.recurrent_state_idx(),
        Some(fixture.context.slot_idx)
    );
    assert_eq!(sequence.getstate(), SequenceState::RunningCompletion);
    for (index, (key, value)) in fixture.kv_aliases.iter().enumerate() {
        for (logical, &physical) in fixture.context.kv.block_ids.iter().enumerate() {
            let valid = (COMPUTED_TOKENS - logical * PAGE_TOKENS).min(PAGE_TOKENS);
            assert_f32_value(
                &key.narrow(0, physical, 1)?.narrow(3, 0, valid)?,
                KEY_VALUES[index],
            )?;
            assert_f32_value(
                &value.narrow(0, physical, 1)?.narrow(3, 0, valid)?,
                VALUE_VALUES[index],
            )?;
            if valid != PAGE_TOKENS {
                assert_f32_value(
                    &key.narrow(0, physical, 1)?
                        .narrow(3, valid, PAGE_TOKENS - valid)?,
                    0.,
                )?;
            }
        }
    }
    for ((conv, state), (conv_before, state_before)) in
        fixture.recurrent_aliases.iter().zip(recurrent_before)
    {
        assert_eq!(
            tensor_bits(&conv.narrow(0, fixture.context.slot_idx, 1)?)?,
            conv_before
        );
        assert_eq!(
            tensor_bits(&state.narrow(0, fixture.context.slot_idx, 1)?)?,
            state_before
        );
    }
    for layer in &fixture.auxiliary.layers {
        let physical = fixture.context.kv.block_ids[0];
        assert_f32_value(
            &layer
                .keys
                .narrow(0, physical * PAGE_TOKENS / QSA_RATIO, 1)?,
            QSA_KEY_VALUE,
        )?;
        if let Some(raw) = &layer.raw {
            for (logical, &physical) in fixture.context.kv.block_ids.iter().enumerate() {
                let valid = (COMPUTED_TOKENS - logical * PAGE_TOKENS).min(PAGE_TOKENS);
                assert_f32_value(
                    &raw.narrow(0, physical * PAGE_TOKENS, valid)?,
                    QSA_RAW_VALUE,
                )?;
            }
        }
        if let Some((raw, rope)) = &layer.tail {
            assert_f32_value(&raw.narrow(0, fixture.context.slot_idx, 1)?, QSA_TAIL_VALUE)?;
            assert_f32_value(
                &rope.narrow(0, fixture.context.slot_idx, 1)?,
                QSA_ROPE_VALUE,
            )?;
        }
    }
    assert_eq!(fixture.auxiliary.restore_calls.load(Ordering::Relaxed), 1);
    Ok(())
}

#[test]
fn host_session_final_auxiliary_validation_failure_prevents_every_restore() -> Result<()> {
    let fixture = Fixture::new()?;
    let mut sequence = fixture.sequence();
    let paused = fixture.capture(&mut sequence)?;
    fixture.zero_live_state()?;
    fixture
        .auxiliary
        .reject_last_validation
        .store(true, Ordering::Relaxed);
    assert!(paused.resume().is_err());
    fixture.assert_live_state_zero()?;
    assert_eq!(sequence.getstate(), SequenceState::Error);
    assert_eq!(fixture.auxiliary.restore_calls.load(Ordering::Relaxed), 0);
    Ok(())
}

#[test]
fn host_session_abandoned_pause_cannot_return_to_scheduling() -> Result<()> {
    let fixture = Fixture::new()?;
    let mut sequence = fixture.sequence();
    drop(fixture.capture(&mut sequence)?);
    assert_eq!(sequence.getstate(), SequenceState::Error);
    assert_eq!(fixture.auxiliary.restore_calls.load(Ordering::Relaxed), 0);
    Ok(())
}

#[test]
fn host_session_rejects_other_sequence_slot_position_and_page_lease() -> Result<()> {
    let fixture = Fixture::new()?;
    let mut sequence = fixture.sequence();
    let mut wrong = fixture.context.clone();
    wrong.sequence_id = WRONG_SEQUENCE_ID;
    assert!(fixture.capture_with_context(&mut sequence, wrong).is_err());
    let mut wrong = fixture.context.clone();
    wrong.slot_idx += 1;
    assert!(fixture.capture_with_context(&mut sequence, wrong).is_err());
    let mut wrong = fixture.context.clone();
    wrong.kv.computed_tokens -= 1;
    assert!(fixture.capture_with_context(&mut sequence, wrong).is_err());
    let mut wrong = fixture.context.clone();
    wrong.kv.block_ids.reverse();
    assert!(fixture.capture_with_context(&mut sequence, wrong).is_err());
    Ok(())
}
