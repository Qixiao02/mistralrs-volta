use candle_core::{Result, Tensor};

use super::{host_tensor_copy, tensor_bytes, HostSessionContext};

pub(crate) struct QsaSessionBuffers<'a> {
    pub block_keys: &'a Tensor,
    pub raw: Option<&'a Tensor>,
    pub tail: Option<(&'a Tensor, &'a Tensor)>,
    pub ratio: usize,
}

#[derive(Clone)]
struct HostQsaPage {
    keys: Option<Tensor>,
    raw: Option<Tensor>,
}

pub(crate) struct HostQsaLayerSnapshot {
    context: HostSessionContext,
    ratio: usize,
    keys_shape: Vec<usize>,
    raw_shape: Option<Vec<usize>>,
    tail_shapes: Option<(Vec<usize>, Vec<usize>)>,
    pages: Vec<HostQsaPage>,
    tail: Option<(Tensor, Tensor)>,
}

impl HostQsaLayerSnapshot {
    pub(crate) fn bytes(&self) -> usize {
        self.pages
            .iter()
            .flat_map(|page| page.keys.iter().chain(page.raw.iter()))
            .map(tensor_bytes)
            .sum::<usize>()
            + self
                .tail
                .as_ref()
                .map_or(0, |(raw, rope)| tensor_bytes(raw) + tensor_bytes(rope))
    }
}

impl QsaSessionBuffers<'_> {
    #[cfg(feature = "host-session-validation")]
    pub(crate) fn validation_tensors(
        &self,
        context: &HostSessionContext,
        prefix: &str,
    ) -> Result<Vec<super::validation::ValidationTensor>> {
        use super::validation::ValidationTensor;
        self.validate(context)?;
        let plan = &context.kv;
        let keys_per_page = plan.block_size / self.ratio;
        let mut tensors = Vec::new();
        for (logical, &physical) in plan.block_ids.iter().enumerate() {
            let valid = (plan.computed_tokens - logical * plan.block_size).min(plan.block_size);
            let keys = valid / self.ratio;
            if keys != 0 {
                tensors.push(ValidationTensor::new(
                    format!("{prefix}.keys.{physical}"),
                    "qsa_keys",
                    self.block_keys.narrow(0, physical * keys_per_page, keys)?,
                    true,
                ));
            }
            if keys < keys_per_page {
                tensors.push(ValidationTensor::new(
                    format!("{prefix}.keys.{physical}.padding"),
                    "padding",
                    self.block_keys.narrow(
                        0,
                        physical * keys_per_page + keys,
                        keys_per_page - keys,
                    )?,
                    false,
                ));
            }
            if let Some(raw) = self.raw {
                tensors.push(ValidationTensor::new(
                    format!("{prefix}.raw.{physical}"),
                    "qsa_raw",
                    raw.narrow(0, physical * plan.block_size, valid)?,
                    true,
                ));
                if valid < plan.block_size {
                    tensors.push(ValidationTensor::new(
                        format!("{prefix}.raw.{physical}.padding"),
                        "padding",
                        raw.narrow(
                            0,
                            physical * plan.block_size + valid,
                            plan.block_size - valid,
                        )?,
                        false,
                    ));
                }
            }
        }
        for neighbor in super::validation::neighbor_indices(
            self.block_keys.dim(0)? / keys_per_page,
            &plan.block_ids,
        ) {
            tensors.push(ValidationTensor::new(
                format!("{prefix}.keys.neighbor.{neighbor}"),
                "neighbor",
                self.block_keys
                    .narrow(0, neighbor * keys_per_page, keys_per_page)?,
                false,
            ));
            if let Some(raw) = self.raw {
                tensors.push(ValidationTensor::new(
                    format!("{prefix}.raw.neighbor.{neighbor}"),
                    "neighbor",
                    raw.narrow(0, neighbor * plan.block_size, plan.block_size)?,
                    false,
                ));
            }
        }
        if let Some((raw, rope)) = self.tail {
            for (label, component, live) in
                [("tail", "qsa_raw_tail", raw), ("rope", "qsa_rope", rope)]
            {
                tensors.push(ValidationTensor::new(
                    format!("{prefix}.{label}"),
                    component,
                    live.narrow(0, context.slot_idx, 1)?,
                    true,
                ));
                for neighbor in
                    super::validation::neighbor_indices(live.dim(0)?, &[context.slot_idx])
                {
                    tensors.push(ValidationTensor::new(
                        format!("{prefix}.{label}.neighbor.{neighbor}"),
                        "neighbor",
                        live.narrow(0, neighbor, 1)?,
                        false,
                    ));
                }
            }
        }
        Ok(tensors)
    }

    fn validate(&self, context: &HostSessionContext) -> Result<()> {
        let plan = &context.kv;
        if self.ratio == 0
            || plan.block_size == 0
            || !plan.block_size.is_multiple_of(self.ratio)
            || plan.computed_tokens == 0
            || plan.block_ids.len() != plan.computed_tokens.div_ceil(plan.block_size)
            || self.block_keys.rank() != 2
            || !self.block_keys.is_contiguous()
            || self.raw.is_some() == self.tail.is_some()
        {
            candle_core::bail!("invalid QSA host session geometry");
        }
        let keys_per_page = plan.block_size / self.ratio;
        for &block in &plan.block_ids {
            let end = block
                .checked_add(1)
                .and_then(|block| block.checked_mul(keys_per_page))
                .ok_or_else(|| candle_core::Error::msg("QSA session page offset overflow"))?;
            if end > self.block_keys.dim(0)? {
                candle_core::bail!("QSA session page exceeds block key storage");
            }
        }
        if let Some(raw) = self.raw {
            if raw.rank() != 2
                || !raw.is_contiguous()
                || raw.dtype() != self.block_keys.dtype()
                || !raw.device().same_device(self.block_keys.device())
                || raw.dim(0)? / plan.block_size != self.block_keys.dim(0)? / keys_per_page
            {
                candle_core::bail!("invalid QSA session raw history storage");
            }
        }
        if let Some((raw, rope)) = self.tail {
            if raw.rank() != 3
                || rope.rank() != 2
                || !raw.is_contiguous()
                || !rope.is_contiguous()
                || raw.dim(0)? != rope.dim(0)?
                || context.slot_idx >= raw.dim(0)?
                || raw.dim(1)? != self.ratio - 1
                || raw.dim(2)? != self.block_keys.dim(1)?
                || raw.dtype() != self.block_keys.dtype()
                || rope.dtype() != raw.dtype()
                || !raw.device().same_device(self.block_keys.device())
                || !rope.device().same_device(raw.device())
            {
                candle_core::bail!("invalid QSA session raw tail storage");
            }
        }
        Ok(())
    }

    pub(crate) fn capture(&self, context: &HostSessionContext) -> Result<HostQsaLayerSnapshot> {
        self.validate(context)?;
        let plan = &context.kv;
        let keys_per_page = plan.block_size / self.ratio;
        let mut pages = Vec::with_capacity(plan.block_ids.len());
        for (logical, &physical) in plan.block_ids.iter().enumerate() {
            let valid_len = (plan.computed_tokens - logical * plan.block_size).min(plan.block_size);
            let key_len = valid_len / self.ratio;
            pages.push(HostQsaPage {
                keys: (key_len != 0)
                    .then(|| {
                        host_tensor_copy(&self.block_keys.narrow(
                            0,
                            physical * keys_per_page,
                            key_len,
                        )?)
                    })
                    .transpose()?,
                raw: self
                    .raw
                    .map(|raw| {
                        host_tensor_copy(&raw.narrow(0, physical * plan.block_size, valid_len)?)
                    })
                    .transpose()?,
            });
        }
        Ok(HostQsaLayerSnapshot {
            context: context.clone(),
            ratio: self.ratio,
            keys_shape: self.block_keys.dims().to_vec(),
            raw_shape: self.raw.map(|raw| raw.dims().to_vec()),
            tail_shapes: self
                .tail
                .map(|(raw, rope)| (raw.dims().to_vec(), rope.dims().to_vec())),
            pages,
            tail: self
                .tail
                .map(|(raw, rope)| -> Result<(Tensor, Tensor)> {
                    Ok((
                        host_tensor_copy(&raw.narrow(0, context.slot_idx, 1)?)?,
                        host_tensor_copy(&rope.narrow(0, context.slot_idx, 1)?)?,
                    ))
                })
                .transpose()?,
        })
    }

    pub(crate) fn validate_restore(
        &self,
        context: &HostSessionContext,
        snapshot: &HostQsaLayerSnapshot,
    ) -> Result<()> {
        self.validate(context)?;
        if snapshot.context != *context
            || snapshot.ratio != self.ratio
            || snapshot.keys_shape != self.block_keys.dims()
            || snapshot.raw_shape != self.raw.map(|raw| raw.dims().to_vec())
            || snapshot.tail_shapes
                != self
                    .tail
                    .map(|(raw, rope)| (raw.dims().to_vec(), rope.dims().to_vec()))
            || snapshot.pages.len() != context.kv.block_ids.len()
        {
            candle_core::bail!("QSA host session snapshot identity or geometry mismatch");
        }
        let validate_host = |host: &Tensor, live: &Tensor, shape: &[usize]| {
            if host.dims() != shape
                || host.dtype() != live.dtype()
                || !host.device().is_cpu()
                || !host.is_contiguous()
            {
                candle_core::bail!("invalid QSA host session tensor");
            }
            Ok(())
        };
        for (logical, page) in snapshot.pages.iter().enumerate() {
            let valid_len = (context.kv.computed_tokens - logical * context.kv.block_size)
                .min(context.kv.block_size);
            let key_len = valid_len / self.ratio;
            match (&page.keys, key_len) {
                (Some(keys), count) if count != 0 => {
                    validate_host(keys, self.block_keys, &[count, self.block_keys.dim(1)?])?;
                }
                (None, 0) => {}
                _ => candle_core::bail!("QSA host session complete key count mismatch"),
            }
            match (&page.raw, self.raw) {
                (Some(host), Some(live)) => validate_host(host, live, &[valid_len, live.dim(1)?])?,
                (None, None) => {}
                _ => candle_core::bail!("QSA host session raw history mode mismatch"),
            }
        }
        match (&snapshot.tail, self.tail) {
            (Some((host_raw, host_rope)), Some((raw, rope))) => {
                validate_host(host_raw, raw, &[1, raw.dim(1)?, raw.dim(2)?])?;
                validate_host(host_rope, rope, &[1, rope.dim(1)?])?;
            }
            (None, None) => {}
            _ => candle_core::bail!("QSA host session raw tail mode mismatch"),
        }
        Ok(())
    }

    pub(crate) fn restore_in_place(
        &self,
        context: &HostSessionContext,
        snapshot: &HostQsaLayerSnapshot,
    ) -> Result<()> {
        self.validate_restore(context, snapshot)?;
        let mut staged = Vec::new();
        for (&physical, page) in context.kv.block_ids.iter().zip(&snapshot.pages) {
            if let Some(keys) = &page.keys {
                staged.push((
                    self.block_keys,
                    keys.to_device(self.block_keys.device())?,
                    physical * (context.kv.block_size / self.ratio),
                ));
            }
            if let (Some(raw), Some(host)) = (self.raw, &page.raw) {
                staged.push((
                    raw,
                    host.to_device(raw.device())?,
                    physical * context.kv.block_size,
                ));
            }
        }
        if let (Some((raw, rope)), Some((host_raw, host_rope))) = (self.tail, &snapshot.tail) {
            staged.push((raw, host_raw.to_device(raw.device())?, context.slot_idx));
            staged.push((rope, host_rope.to_device(rope.device())?, context.slot_idx));
        }
        for (target, source, offset) in staged {
            target.slice_set(&source, 0, offset)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::KvSessionPlan;
    use candle_core::{DType, Device};

    const PAGE: usize = 32;
    const RATIO: usize = 4;
    const WIDTH: usize = 4;
    const SLOT: usize = 1;

    fn context() -> HostSessionContext {
        HostSessionContext {
            sequence_id: 9,
            slot_idx: SLOT,
            kv: KvSessionPlan {
                block_size: PAGE,
                computed_tokens: PAGE + 3,
                block_ids: vec![3, 1],
                layers: vec![],
            },
        }
    }

    #[test]
    fn host_session_qsa_restores_keys_tail_and_noncontiguous_pages() -> Result<()> {
        let keys = Tensor::arange(
            0u32,
            u32::try_from(4 * PAGE / RATIO * WIDTH).unwrap(),
            &Device::Cpu,
        )?
        .reshape((4 * PAGE / RATIO, WIDTH))?;
        let raw = Tensor::ones((3, RATIO - 1, WIDTH), DType::U32, &Device::Cpu)?;
        let rope = Tensor::ones((3, WIDTH), DType::U32, &Device::Cpu)?;
        let alias = keys.clone();
        let buffers = QsaSessionBuffers {
            block_keys: &keys,
            raw: None,
            tail: Some((&raw, &rope)),
            ratio: RATIO,
        };
        let context = context();
        let snapshot = buffers.capture(&context)?;
        keys.zero_set()?;
        raw.zero_set()?;
        rope.zero_set()?;
        buffers.restore_in_place(&context, &snapshot)?;
        let values = alias.to_vec2::<u32>()?;
        assert_eq!(values[3 * PAGE / RATIO], vec![96, 97, 98, 99]);
        assert!(values[..3 * PAGE / RATIO].iter().flatten().all(|&v| v == 0));
        assert_eq!(
            raw.narrow(0, SLOT, 1)?.flatten_all()?.to_vec1::<u32>()?,
            vec![1; (RATIO - 1) * WIDTH]
        );
        assert_eq!(
            rope.narrow(0, SLOT, 1)?.flatten_all()?.to_vec1::<u32>()?,
            vec![1; WIDTH]
        );
        assert_eq!(
            raw.narrow(0, 0, 1)?.flatten_all()?.to_vec1::<u32>()?,
            vec![0; (RATIO - 1) * WIDTH]
        );
        Ok(())
    }

    #[test]
    fn host_session_qsa_raw_history_excludes_partial_page_padding() -> Result<()> {
        let keys = Tensor::ones((4 * PAGE / RATIO, WIDTH), DType::F32, &Device::Cpu)?;
        let raw = Tensor::ones((4 * PAGE, 2 * WIDTH), DType::F32, &Device::Cpu)?;
        let buffers = QsaSessionBuffers {
            block_keys: &keys,
            raw: Some(&raw),
            tail: None,
            ratio: RATIO,
        };
        let context = context();
        let snapshot = buffers.capture(&context)?;
        raw.zero_set()?;
        buffers.restore_in_place(&context, &snapshot)?;
        assert_eq!(
            raw.narrow(0, PAGE, 3)?.flatten_all()?.to_vec1::<f32>()?,
            vec![1.; 3 * 2 * WIDTH]
        );
        assert_eq!(
            raw.narrow(0, PAGE + 3, PAGE - 3)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![0.; (PAGE - 3) * 2 * WIDTH]
        );
        Ok(())
    }

    #[test]
    fn host_session_qsa_validates_every_page_before_writing() -> Result<()> {
        let keys = Tensor::ones((4 * PAGE / RATIO, WIDTH), DType::F32, &Device::Cpu)?;
        let raw = Tensor::ones((4 * PAGE, WIDTH), DType::F32, &Device::Cpu)?;
        let buffers = QsaSessionBuffers {
            block_keys: &keys,
            raw: Some(&raw),
            tail: None,
            ratio: RATIO,
        };
        let context = context();
        let mut snapshot = buffers.capture(&context)?;
        snapshot.pages.last_mut().unwrap().raw =
            Some(Tensor::zeros((1, WIDTH), DType::F32, &Device::Cpu)?);
        keys.zero_set()?;
        assert!(buffers.restore_in_place(&context, &snapshot).is_err());
        assert!(keys
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|&value| value == 0.));
        Ok(())
    }

    #[test]
    fn host_session_qsa_rejects_changed_owner_mapping_or_tail_mode() -> Result<()> {
        let keys = Tensor::ones((4 * PAGE / RATIO, WIDTH), DType::F32, &Device::Cpu)?;
        let raw = Tensor::ones((4 * PAGE, WIDTH), DType::F32, &Device::Cpu)?;
        let buffers = QsaSessionBuffers {
            block_keys: &keys,
            raw: Some(&raw),
            tail: None,
            ratio: RATIO,
        };
        let context = context();
        let snapshot = buffers.capture(&context)?;
        let mut wrong = context.clone();
        wrong.sequence_id += 1;
        assert!(buffers.validate_restore(&wrong, &snapshot).is_err());
        wrong = context.clone();
        wrong.kv.block_ids.reverse();
        assert!(buffers.validate_restore(&wrong, &snapshot).is_err());
        let missing = QsaSessionBuffers {
            block_keys: &keys,
            raw: None,
            tail: None,
            ratio: RATIO,
        };
        assert!(missing.validate_restore(&context, &snapshot).is_err());
        Ok(())
    }
}
