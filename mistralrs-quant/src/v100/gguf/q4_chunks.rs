use std::{collections::HashMap, sync::Mutex};

use candle_core::{cuda::cudarc::driver::sys::CUstream, DType, Error, Result, Tensor};

use crate::{
    gguf::{archive::GgufDType, capability::IqRoute, packed::PackedWeight},
    v100::device_ptr,
};

const BUDGET_ENV: &str = "MISTRALRS_V100_GGUF_Q4_CHUNKS_MB";
const MEBIBYTE: usize = 1024 * 1024;
const MIN_ROWS: usize = 1024;
const BLOCK_VALUES: usize = 256;

#[derive(Debug, Default)]
pub(super) struct Budget {
    remaining: Mutex<HashMap<usize, usize>>,
}

impl Budget {
    fn claim(&self, context: usize, bytes: usize) -> Result<bool> {
        let mut remaining = self.remaining.lock().unwrap();
        let available = match remaining.entry(context) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let value = match std::env::var(BUDGET_ENV) {
                    Ok(value) => Some(value),
                    Err(std::env::VarError::NotPresent) => None,
                    Err(error) => return Err(Error::wrap(error)),
                };
                entry.insert(parse_budget(value.as_deref())?)
            }
        };
        if bytes > *available {
            return Ok(false);
        }
        *available -= bytes;
        Ok(true)
    }
}

fn parse_budget(value: Option<&str>) -> Result<usize> {
    let Some(value) = value else {
        return Ok(0);
    };
    value
        .parse::<usize>()
        .ok()
        .and_then(|mb| mb.checked_mul(MEBIBYTE))
        .ok_or_else(|| Error::msg(format!("invalid {BUDGET_ENV} value {value:?}")))
}

pub(super) fn eligible(weight: &PackedWeight, route: &IqRoute) -> bool {
    weight.dtype() == GgufDType::Q4_K
        && weight.shape().len() == 2
        && weight.shape()[0] >= MIN_ROWS
        && weight.column_offset == 0
        && weight.cols().is_multiple_of(BLOCK_VALUES)
        && route.dense_gemv.is_some()
        && !route.audit
        && !route.reference_bank
}

extern "C" {
    fn mistralrs_v100_gguf_q4_chunk_pack(
        planes: *const u8,
        chunks: *mut u8,
        row_bytes: u64,
        n: i32,
        k: i32,
        stream: CUstream,
    ) -> i32;
}

pub(super) fn prepare(
    raw: &Tensor,
    weight: &PackedWeight,
    budget: &Budget,
) -> Result<Option<Tensor>> {
    let device = raw.device().as_cuda_device()?;
    let stream = device.cuda_stream();
    if !budget.claim(stream.context().cu_ctx() as usize, raw.elem_count())? {
        return Ok(None);
    }
    let chunks = unsafe { Tensor::empty(raw.elem_count(), DType::U8, raw.device())? };
    let status = unsafe {
        mistralrs_v100_gguf_q4_chunk_pack(
            device_ptr::<u8>(raw)? as *const u8,
            device_ptr::<u8>(&chunks)? as *mut u8,
            weight.row_bytes as u64,
            weight.shape()[0] as i32,
            weight.cols() as i32,
            stream.cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("V100 Q4_K chunk pack failed with CUDA status {status}");
    }
    stream.synchronize().map_err(Error::wrap)?;
    tracing::info!(
        bytes = chunks.elem_count(),
        shape = ?weight.shape(),
        "Cached V100 Q4_K decode chunks alongside canonical GGUF planes"
    );
    Ok(Some(chunks))
}

#[cfg(test)]
mod tests {
    use super::super::{Context, PackedGpu};
    use super::*;
    use crate::gguf::{
        capability::{DenseGemv, IqPolicy, IqProfile, IqRole, PrefillGemm, DENSE_GEMV_MAX_TOKENS},
        packed::PackedGguf,
        residency::ExpertResidency,
    };
    use candle_core::Device;
    use half::f16;

    const CHECK_ROWS: usize = 1057;
    const CHECK_COLS: usize = 1280;
    const CHECK_TOKENS: [usize; 5] = [1, 2, 8, 9, 16];
    const SCALE_BYTES: [u8; 4] = [0x00, 0x24, 0x00, 0x20];
    const RNG_SEED: u64 = 0x15f2_a0c7_9473_b8de;
    const INPUT_SCALE: f32 = 0.05;
    const RANDOM_DENOMINATOR: f32 = 16_777_216.0;

    #[test]
    fn budget_defaults_off_and_rejects_invalid_or_overflowing_values() -> Result<()> {
        assert_eq!(parse_budget(None)?, 0);
        assert_eq!(parse_budget(Some("0"))?, 0);
        assert_eq!(parse_budget(Some("2"))?, 2 * MEBIBYTE);
        let overflow = usize::MAX.to_string();
        for value in ["-1", "invalid", overflow.as_str()] {
            assert!(parse_budget(Some(value)).is_err());
        }
        Ok(())
    }

    #[test]
    fn cache_budget_is_separate_for_each_cuda_context_and_never_overruns() -> Result<()> {
        let budget = Budget {
            remaining: Mutex::new(HashMap::from([(1, MEBIBYTE), (2, MEBIBYTE)])),
        };
        assert!(budget.claim(1, MEBIBYTE)?);
        assert!(!budget.claim(1, 1)?);
        assert!(!budget.claim(2, MEBIBYTE + 1)?);
        assert!(budget.claim(2, MEBIBYTE)?);
        Ok(())
    }

    #[test]
    fn only_dense_whole_block_q4_mma_routes_are_cached() -> Result<()> {
        let weight = PackedWeight::new(
            GgufDType::Q4_K,
            vec![MIN_ROWS, BLOCK_VALUES],
            vec![0; MIN_ROWS * GgufDType::Q4_K.type_size().unwrap()],
        )?;
        let route =
            IqPolicy::new(IqProfile::TensorCoreGemvAll).route(GgufDType::Q4_K, IqRole::Dense);
        assert!(eligible(&weight, &route));
        for rejected in [
            IqRoute {
                audit: true,
                ..route
            },
            IqRoute {
                reference_bank: true,
                ..route
            },
            IqRoute {
                dense_gemv: None,
                ..route
            },
        ] {
            assert!(!eligible(&weight, &rejected));
        }
        let mut narrowed = weight.clone();
        narrowed.column_offset = 1;
        assert!(!eligible(&narrowed, &route));
        narrowed = weight.clone();
        narrowed.shape[0] = MIN_ROWS - 1;
        assert!(!eligible(&narrowed, &route));
        narrowed = weight.clone();
        narrowed.shape[1] = BLOCK_VALUES - 1;
        assert!(!eligible(&narrowed, &route));
        narrowed = weight.clone();
        narrowed.shape.insert(0, 1);
        assert!(!eligible(&narrowed, &route));
        narrowed = weight;
        narrowed.dtype = GgufDType::Q5_K;
        assert!(!eligible(&narrowed, &route));
        assert_eq!(route.dense_gemv, Some(DenseGemv::Batched));
        Ok(())
    }

    #[test]
    #[ignore = "requires an SM70 CUDA device"]
    fn sm70_q4_chunks_preserve_dense_prefill_and_embedding() -> Result<()> {
        let device = Device::new_cuda(0)?;
        assert!(crate::v100::sm70(&device));
        let cuda_context = device.as_cuda_device()?.cuda_stream().context().cu_ctx() as usize;
        let random = |state: &mut u64| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        };
        let bits = |tensor: Tensor| -> Result<Vec<u32>> {
            let values = tensor
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert!(values.iter().all(|value| value.is_finite()));
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        let mut seed = RNG_SEED;
        let block_bytes = GgufDType::Q4_K.type_size().unwrap();
        let mut bytes = vec![0; CHECK_ROWS * CHECK_COLS / BLOCK_VALUES * block_bytes];
        for block in bytes.chunks_exact_mut(block_bytes) {
            block[..SCALE_BYTES.len()].copy_from_slice(&SCALE_BYTES);
            for byte in &mut block[SCALE_BYTES.len()..] {
                *byte = random(&mut seed) as u8;
            }
        }
        let weight = PackedWeight::new(GgufDType::Q4_K, vec![CHECK_ROWS, CHECK_COLS], bytes)?;
        let cache_bytes = weight.row_tiled_len();
        let context = |allowance| {
            let mut context = Context::new(
                IqPolicy::new(IqProfile::TensorCoreGemvAll).with_prefill(PrefillGemm::Tile),
            );
            context.q4_chunks_budget = Budget {
                remaining: Mutex::new(HashMap::from([(cuda_context, allowance)])),
            };
            context
        };
        let cached_context = context(cache_bytes);
        let plain_context = context(0);
        let cached = PackedGpu::new(
            &weight,
            &device,
            &cached_context,
            Some("blk.0.ffn_gate.weight"),
            ExpertResidency::Device,
        )?;
        let plain = PackedGpu::new(
            &weight,
            &device,
            &plain_context,
            Some("blk.0.ffn_gate.weight"),
            ExpertResidency::Device,
        )?;
        assert!(cached.q4_chunks.is_some());
        assert!(plain.q4_chunks.is_none());
        assert_eq!(cached.memory().decode_copy_bytes, cache_bytes);
        assert_eq!(plain.memory().decode_copy_bytes, 0);
        assert_eq!(cached.memory().device_plane_bytes, cache_bytes);
        let pair_context = context(cache_bytes);
        let cached_layer = PackedGguf::new_shared(
            weight.clone(),
            None,
            &device,
            &pair_context,
            Some("blk.0.ffn_gate.weight"),
            ExpertResidency::Device,
        )?;
        let plain_layer = PackedGguf::new_shared(
            weight,
            None,
            &device,
            &plain_context,
            Some("blk.0.ffn_up.weight"),
            ExpertResidency::Device,
        )?;
        for tokens in CHECK_TOKENS {
            let values = (0..tokens * CHECK_COLS)
                .map(|_| {
                    let unit = (random(&mut seed) >> 40) as f32 / RANDOM_DENOMINATOR;
                    f16::from_f32((unit - 0.5) * INPUT_SCALE)
                })
                .collect::<Vec<_>>();
            let input = Tensor::from_vec(values, (tokens, CHECK_COLS), &device)?;
            for partial in [false, true] {
                assert_eq!(
                    bits(cached.forward(&input, None, partial)?)?,
                    bits(plain.forward(&input, None, partial)?)?,
                    "tokens={tokens} partial={partial}",
                );
            }
            if tokens <= DENSE_GEMV_MAX_TOKENS {
                let expected = bits(
                    crate::v100::gguf::moe::gate_up_silu(&input, &plain_layer, &plain_layer)?
                        .unwrap(),
                )?;
                for (gate, up) in [
                    (&cached_layer, &plain_layer),
                    (&plain_layer, &cached_layer),
                    (&cached_layer, &cached_layer),
                ] {
                    assert_eq!(
                        bits(crate::v100::gguf::moe::gate_up_silu(&input, gate, up)?.unwrap())?,
                        expected,
                        "GLU tokens={tokens}",
                    );
                }
            }
        }
        let ids = Tensor::from_vec(
            vec![0u32, (CHECK_ROWS - 1) as u32, (CHECK_ROWS / 2) as u32, 0],
            4,
            &device,
        )?;
        assert_eq!(
            bits(cached.embedding(&ids)?)?,
            bits(plain.embedding(&ids)?)?
        );
        Ok(())
    }
}
