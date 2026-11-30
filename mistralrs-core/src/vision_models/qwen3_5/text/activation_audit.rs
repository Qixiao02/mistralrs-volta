use std::{
    collections::BTreeSet,
    io::Write,
    ops::Range,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        OnceLock,
    },
};

use candle_core::{DType, Error, Result, Tensor, D};
use half::{bf16, f16};
use sha2::{Digest, Sha256};

use crate::gdn::GatedDeltaNet;
use crate::pipeline::{ModelForwardContext, RecurrentBatchKind};

const DIRECTORY_ENV: &str = "MISTRALRS_V100_ACTIVATION_AUDIT_DIR";
const POSITIONS_ENV: &str = "MISTRALRS_V100_ACTIVATION_AUDIT_POSITIONS";
const DETAIL_LAYER_ENV: &str = "MISTRALRS_V100_ACTIVATION_AUDIT_DETAIL_LAYER";
const DETAIL_TAIL_ROWS_ENV: &str = "MISTRALRS_V100_ACTIVATION_AUDIT_DETAIL_TAIL_ROWS";
const DEFAULT_DETAIL_TAIL_ROWS: usize = 1;
const MAX_DETAIL_TAIL_ROWS: usize = 256;
const MULTIROW_SCHEMA_VERSION: usize = 2;

struct Audit {
    directory: PathBuf,
    positions: BTreeSet<usize>,
    counter: AtomicU64,
    rank: usize,
    pid: u32,
    detail_layer: Option<usize>,
    detail_tail_rows: usize,
}

#[derive(Clone)]
pub(super) struct ForwardAudit<'a> {
    audit: &'a Audit,
    forward_id: u64,
    query_start: usize,
    query_len: usize,
    absolute_position: usize,
    native_positions: Vec<i64>,
    detail_native_positions: Option<Vec<Vec<i64>>>,
    batch_kind: Option<RecurrentBatchKind>,
    first_prompt_chunk: bool,
    final_prompt_chunk: bool,
    packed: bool,
}

fn parse_positions(value: &str) -> std::result::Result<BTreeSet<usize>, String> {
    value
        .split(',')
        .map(|position| {
            position
                .trim()
                .parse::<usize>()
                .map_err(|error| format!("invalid {POSITIONS_ENV}: {error}"))
        })
        .collect()
}

fn parse_detail_tail_rows(value: &str) -> std::result::Result<usize, String> {
    let rows = value
        .parse::<usize>()
        .map_err(|error| format!("invalid {DETAIL_TAIL_ROWS_ENV}: {error}"))?;
    if !(DEFAULT_DETAIL_TAIL_ROWS..=MAX_DETAIL_TAIL_ROWS).contains(&rows) {
        return Err(format!(
            "{DETAIL_TAIL_ROWS_ENV} must be in {DEFAULT_DETAIL_TAIL_ROWS}..={MAX_DETAIL_TAIL_ROWS}"
        ));
    }
    Ok(rows)
}

fn detail_query_range(query_len: usize, tail_rows: usize) -> Range<usize> {
    query_len.saturating_sub(tail_rows)..query_len
}

fn detail_native_positions(
    positions: &Tensor,
    query_start: usize,
    query_len: usize,
    tail_rows: usize,
) -> Result<Vec<Vec<i64>>> {
    let range = detail_query_range(query_len, tail_rows);
    let selected = positions
        .narrow(1, range.start, range.len())?
        .squeeze(0)?
        .to_dtype(DType::I64)?
        .to_vec2::<i64>()?;
    for (row, positions) in selected.iter().enumerate() {
        let expected = i64::try_from(query_start + range.start + row).map_err(Error::wrap)?;
        if positions.is_empty() || positions.iter().any(|position| *position != expected) {
            candle_core::bail!(
                "activation detail host/native position mismatch: {expected}, {positions:?}"
            );
        }
    }
    Ok(selected)
}

impl Audit {
    fn from_env() -> std::result::Result<Option<Self>, String> {
        let Some(directory) = std::env::var_os(DIRECTORY_ENV).filter(|value| !value.is_empty())
        else {
            return Ok(None);
        };
        let positions = std::env::var(POSITIONS_ENV)
            .map_err(|error| format!("invalid {POSITIONS_ENV}: {error}"))?;
        let detail_layer = match std::env::var(DETAIL_LAYER_ENV) {
            Ok(value) => Some(
                value
                    .parse::<usize>()
                    .map_err(|error| format!("invalid {DETAIL_LAYER_ENV}: {error}"))?,
            ),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(format!("invalid {DETAIL_LAYER_ENV}: {error}")),
        };
        let detail_tail_rows = match std::env::var(DETAIL_TAIL_ROWS_ENV) {
            Ok(value) => parse_detail_tail_rows(&value)?,
            Err(std::env::VarError::NotPresent) => DEFAULT_DETAIL_TAIL_ROWS,
            Err(error) => return Err(format!("invalid {DETAIL_TAIL_ROWS_ENV}: {error}")),
        };
        Ok(Some(Self {
            directory: directory.into(),
            positions: parse_positions(&positions)?,
            counter: AtomicU64::new(0),
            rank: crate::distributed::tensor_parallel_rank(),
            pid: std::process::id(),
            detail_layer,
            detail_tail_rows,
        }))
    }
}

pub(super) fn begin(
    ctx: &ModelForwardContext<'_>,
    position_ids: &Tensor,
) -> Result<Option<ForwardAudit<'static>>> {
    static AUDIT: OnceLock<std::result::Result<Option<Audit>, String>> = OnceLock::new();
    let audit = match AUDIT.get_or_init(Audit::from_env) {
        Ok(Some(audit)) => audit,
        Ok(None) => return Ok(None),
        Err(error) => return Err(Error::msg(error.clone())),
    };
    let forward_id = audit.counter.fetch_add(1, Ordering::Relaxed);
    let ([(start, len)], [query_start]) = (ctx.context_lens(), ctx.seqlen_offsets()) else {
        return Ok(None);
    };
    let query_len = start
        .checked_add(*len)
        .ok_or_else(|| Error::msg("activation audit query length overflow"))?;
    let Some(last_query) = query_len.checked_sub(1) else {
        return Ok(None);
    };
    let absolute_position = query_start
        .checked_add(last_query)
        .ok_or_else(|| Error::msg("activation audit position overflow"))?;
    if !audit.positions.contains(&absolute_position) {
        return Ok(None);
    }
    if *len != 1 {
        candle_core::bail!("activation audit requires one selected C1 query row");
    }
    let positions = match position_ids.rank() {
        2 => position_ids.unsqueeze(D::Minus1)?,
        3 => position_ids.permute((1, 2, 0))?.contiguous()?,
        rank => candle_core::bail!("activation audit does not support position rank {rank}"),
    };
    let native_positions = ctx
        .logits(&positions)?
        .flatten_all()?
        .to_dtype(DType::I64)?
        .to_vec1::<i64>()?;
    let expected_position = i64::try_from(absolute_position).map_err(Error::wrap)?;
    if native_positions.is_empty()
        || native_positions
            .iter()
            .any(|position| *position != expected_position)
    {
        candle_core::bail!(
            "activation audit host/native position mismatch: {absolute_position}, {native_positions:?}"
        );
    }
    let detail_native_positions =
        if audit.detail_tail_rows > DEFAULT_DETAIL_TAIL_ROWS && audit.detail_layer.is_some() {
            Some(detail_native_positions(
                &positions,
                *query_start,
                query_len,
                audit.detail_tail_rows,
            )?)
        } else {
            None
        };
    Ok(Some(ForwardAudit {
        audit,
        forward_id,
        query_start: *query_start,
        query_len,
        absolute_position,
        native_positions,
        detail_native_positions,
        batch_kind: ctx.recurrent_batch_kind(),
        first_prompt_chunk: ctx.is_first_prompt_chunk(),
        final_prompt_chunk: ctx.is_final_prompt_chunk(),
        packed: ctx.flash_params().packed,
    }))
}

impl ForwardAudit<'_> {
    pub(super) fn record(
        &self,
        ctx: &ModelForwardContext<'_>,
        source: &Tensor,
        stage: &str,
        layer: Option<usize>,
    ) -> Result<()> {
        let (batch, _, hidden) = source.dims3()?;
        if batch != 1 {
            candle_core::bail!("activation audit requires a C1 activation tensor");
        }
        let selected = ctx.logits(source)?;
        if selected.dims() != [1, 1, hidden] {
            candle_core::bail!(
                "activation audit selected an unexpected shape: {:?}",
                selected.dims()
            );
        }
        self.write(source, &selected, stage, layer, 1)
    }

    fn record_detail(
        &self,
        source: &Tensor,
        query_axis: usize,
        stage: &str,
        layer: usize,
    ) -> Result<()> {
        if query_axis == 0 || source.dim(0)? != 1 || source.dim(query_axis)? < self.query_len {
            candle_core::bail!(
                "activation detail has incompatible query axis or shape: {query_axis}, {:?}",
                source.dims()
            );
        }
        let range = detail_query_range(self.query_len, self.audit.detail_tail_rows);
        let selected = source.narrow(query_axis, range.start, range.len())?;
        self.write(source, &selected, stage, Some(layer), query_axis)
    }

    fn write(
        &self,
        source: &Tensor,
        selected: &Tensor,
        stage: &str,
        layer: Option<usize>,
        query_axis: usize,
    ) -> Result<()> {
        let physical_query_len = source.dim(query_axis)?;
        let flat = selected.contiguous()?.flatten_all()?;
        let (extension, dtype, bytes, nonfinite) = match source.dtype() {
            DType::F16 => {
                let values = flat.to_vec1::<f16>()?;
                let nonfinite = values.iter().filter(|value| !value.is_finite()).count();
                let bytes = values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                ("f16", "F16_LE", bytes, nonfinite)
            }
            DType::BF16 => {
                let values = flat.to_vec1::<bf16>()?;
                let nonfinite = values.iter().filter(|value| !value.is_finite()).count();
                let bytes = values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                ("bf16", "BF16_LE", bytes, nonfinite)
            }
            DType::F32 => {
                let values = flat.to_vec1::<f32>()?;
                let nonfinite = values.iter().filter(|value| !value.is_finite()).count();
                let bytes = values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                ("f32", "F32_LE", bytes, nonfinite)
            }
            dtype => candle_core::bail!("activation audit does not support {dtype:?}"),
        };
        let layer_name = layer.map_or_else(|| "none".to_owned(), |layer| format!("{layer:03}"));
        let stem = format!(
            "rank{}-pid{}-forward{:06}-pos{}-{stage}-layer{layer_name}",
            self.audit.rank, self.audit.pid, self.forward_id, self.absolute_position
        );
        let data_file = format!("{stem}.{extension}");
        let detail = stage != "embedding" && stage != "residual" && stage != "final_norm";
        let mut metadata = serde_json::json!({
            "schema_version": 1,
            "model": "qwen3_5_text",
            "rank": self.audit.rank,
            "pid": self.audit.pid,
            "forward_id": self.forward_id,
            "stage": stage,
            "layer": layer,
            "detail": detail,
            "query_axis": query_axis,
            "query_start": self.query_start,
            "query_len": self.query_len,
            "physical_query_len": physical_query_len,
            "absolute_position": self.absolute_position,
            "native_positions": self.native_positions,
            "is_prompt": self.batch_kind.map(|kind| kind == RecurrentBatchKind::Prefill),
            "batch_kind": self.batch_kind.map(|kind| format!("{kind:?}")),
            "first_prompt_chunk": self.first_prompt_chunk,
            "final_prompt_chunk": self.final_prompt_chunk,
            "packed": self.packed,
            "source_shape": source.dims(),
            "shape": selected.dims(),
            "dtype": dtype,
            "nonfinite_values": nonfinite,
            "data_file": data_file,
            "data_bytes": bytes.len(),
            "data_sha256": format!("{:x}", Sha256::digest(&bytes)),
        });
        if detail && self.audit.detail_tail_rows > DEFAULT_DETAIL_TAIL_ROWS {
            let rows = selected.dim(query_axis)?;
            let range = detail_query_range(self.query_len, rows);
            metadata["schema_version"] = MULTIROW_SCHEMA_VERSION.into();
            metadata["detail_tail_rows_limit"] = self.audit.detail_tail_rows.into();
            metadata["selected_query_range"] = serde_json::json!([range.start, range.end]);
            metadata["selected_query_row_offset"] = range.start.into();
            metadata["selected_query_row_count"] = rows.into();
            metadata["selected_absolute_range"] =
                serde_json::json!([self.query_start + range.start, self.query_start + range.end]);
            metadata["selected_absolute_positions"] = serde_json::json!(range
                .clone()
                .map(|row| self.query_start + row)
                .collect::<Vec<_>>());
            metadata["selected_native_positions"] = serde_json::json!(self
                .detail_native_positions
                .as_ref()
                .expect("multirow detail positions were validated at forward entry"));
            metadata["source_stride"] = serde_json::json!(source.stride());
            metadata["source_start_offset"] = source.layout().start_offset().into();
            metadata["selected_stride"] = serde_json::json!(selected.stride());
            metadata["selected_start_offset"] = selected.layout().start_offset().into();
            metadata["scalar_bytes"] = source.dtype().size_in_bytes().into();
            metadata["data_layout"] = "contiguous C-order in source axis order".into();
        }
        std::fs::create_dir_all(&self.audit.directory).map_err(Error::wrap)?;
        let mut output = std::fs::File::create_new(self.audit.directory.join(&data_file))
            .map_err(Error::wrap)?;
        output.write_all(&bytes).map_err(Error::wrap)?;
        let output = std::fs::File::create_new(self.audit.directory.join(format!("{stem}.json")))
            .map_err(Error::wrap)?;
        serde_json::to_writer(output, &metadata).map_err(Error::wrap)
    }
}

impl ForwardAudit<'static> {
    pub(super) fn detail_scope(&self, layer: usize) -> Option<impl Drop> {
        if self.audit.detail_layer != Some(layer) {
            return None;
        }
        let identity = self.clone();
        Some(GatedDeltaNet::activation_audit_scope(
            move |source, query_axis, stage| {
                identity.record_detail(source, query_axis, stage, layer)
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use crate::pipeline::{text_models_inputs_processor::FlashParams, ForwardCache};

    use super::*;

    #[test]
    fn positions_require_explicit_unsigned_absolute_indices() {
        assert_eq!(
            parse_positions("33018, 32767,33018")
                .unwrap()
                .into_iter()
                .collect::<Vec<_>>(),
            [32767, 33018]
        );
        for invalid in ["", ",", "-1", "3,", "3.5", "1..3"] {
            assert!(parse_positions(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn detail_tail_rows_are_bounded_by_the_logical_query() {
        assert_eq!(parse_detail_tail_rows("1").unwrap(), 1);
        assert_eq!(parse_detail_tail_rows("256").unwrap(), 256);
        for invalid in ["", "0", "257", "-1", "2.5"] {
            assert!(parse_detail_tail_rows(invalid).is_err(), "{invalid}");
        }
        for (query_len, limit, expected) in [
            (251, 256, 0..251),
            (128, 256, 0..128),
            (123, 256, 0..123),
            (251, 128, 123..251),
            (8192, 256, 7936..8192),
            (251, 1, 250..251),
        ] {
            assert_eq!(detail_query_range(query_len, limit), expected);
        }
    }

    #[test]
    fn detail_native_positions_validate_every_selected_row() -> Result<()> {
        let positions = Tensor::from_vec(vec![100i64, 999, 102, -1], (1, 4, 1), &Device::Cpu)?;
        assert!(detail_native_positions(&positions, 100, 3, 3).is_err());
        assert_eq!(detail_native_positions(&positions, 100, 3, 1)?, [vec![102]]);
        let positions = Tensor::from_vec(vec![100i64, 101, 102, -1], (1, 4, 1), &Device::Cpu)?;
        assert_eq!(
            detail_native_positions(&positions, 100, 3, MAX_DETAIL_TAIL_ROWS)?,
            [vec![100], vec![101], vec![102]]
        );
        Ok(())
    }

    #[test]
    fn detail_multirow_f16_preserves_strides_positions_and_main_last_row() -> Result<()> {
        let flash = FlashParams::empty(true);
        let query_start = 32768;
        let bits = [0x8000u16, 0x0001, 0x8001, 0x7bff];
        let width = bits.len();
        let physical_width = width + 2;
        for (query_len, physical_len, tail_rows) in [
            (251, 256, 256),
            (128, 256, 256),
            (123, 128, 256),
            (251, 256, 128),
        ] {
            let directory = tempfile::tempdir().map_err(Error::wrap)?;
            let audit = Audit {
                directory: directory.path().to_owned(),
                positions: BTreeSet::new(),
                counter: AtomicU64::new(0),
                rank: 0,
                pid: std::process::id(),
                detail_layer: Some(0),
                detail_tail_rows: tail_rows,
            };
            let native = Tensor::from_vec(
                (0..physical_len)
                    .map(|row| {
                        if row < query_len {
                            (query_start + row) as i64
                        } else {
                            -1
                        }
                    })
                    .collect::<Vec<_>>(),
                (1, physical_len, 1),
                &Device::Cpu,
            )?;
            let absolute_position = query_start + query_len - 1;
            let capture = ForwardAudit {
                audit: &audit,
                forward_id: 7,
                query_start,
                query_len,
                absolute_position,
                native_positions: vec![absolute_position as i64],
                detail_native_positions: Some(detail_native_positions(
                    &native,
                    query_start,
                    query_len,
                    tail_rows,
                )?),
                batch_kind: Some(RecurrentBatchKind::Prefill),
                first_prompt_chunk: false,
                final_prompt_chunk: true,
                packed: false,
            };
            let mut values = vec![f16::NAN; physical_len * physical_width];
            for row in 0..query_len {
                for channel in 0..width {
                    values[row * physical_width + 1 + channel] =
                        f16::from_bits(bits[channel] ^ ((row % 2) as u16 * 0x8000));
                }
            }
            let source = Tensor::from_vec(values, (1, physical_len, physical_width), &Device::Cpu)?
                .narrow(2, 1, width)?;
            capture.record_detail(&source, 1, "gdn_z", 0)?;
            let stem = format!(
                "rank0-pid{}-forward000007-pos{absolute_position}-gdn_z-layer000",
                audit.pid
            );
            let range = detail_query_range(query_len, tail_rows);
            let expected = range
                .clone()
                .flat_map(|row| bits.map(|value| value ^ ((row % 2) as u16 * 0x8000)))
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>();
            assert_eq!(
                std::fs::read(directory.path().join(format!("{stem}.f16"))).map_err(Error::wrap)?,
                expected
            );
            let metadata: serde_json::Value = serde_json::from_slice(
                &std::fs::read(directory.path().join(format!("{stem}.json")))
                    .map_err(Error::wrap)?,
            )
            .map_err(Error::wrap)?;
            assert_eq!(metadata["schema_version"], MULTIROW_SCHEMA_VERSION);
            assert_eq!(
                metadata["selected_query_range"],
                serde_json::json!([range.start, range.end])
            );
            assert_eq!(metadata["selected_query_row_offset"], range.start);
            assert_eq!(metadata["selected_query_row_count"], range.len());
            assert_eq!(
                metadata["selected_absolute_range"],
                serde_json::json!([query_start + range.start, query_start + range.end])
            );
            assert_eq!(
                metadata["selected_absolute_positions"],
                serde_json::json!(range
                    .clone()
                    .map(|row| query_start + row)
                    .collect::<Vec<_>>())
            );
            assert_eq!(
                metadata["selected_native_positions"],
                serde_json::json!(range
                    .clone()
                    .map(|row| vec![(query_start + row) as i64])
                    .collect::<Vec<_>>())
            );
            assert_eq!(metadata["physical_query_len"], physical_len);
            assert_eq!(
                metadata["shape"],
                serde_json::json!([1, range.len(), width])
            );
            assert_eq!(
                metadata["source_stride"],
                serde_json::json!(source.stride())
            );
            assert_eq!(metadata["source_start_offset"], 1);
            assert_eq!(
                metadata["selected_start_offset"],
                range.start * physical_width + 1
            );
            assert_eq!(metadata["scalar_bytes"], 2);
            assert_eq!(metadata["nonfinite_values"], 0);
            let offsets = [query_start];
            let spans = [(query_len - 1, 1)];
            let positions = [query_start + query_len];
            let ctx = ModelForwardContext::with_cache(
                ForwardCache::None,
                &offsets,
                &spans,
                &positions,
                &flash,
            );
            capture.record(&ctx, &source, "residual", Some(0))?;
            let stem = format!(
                "rank0-pid{}-forward000007-pos{absolute_position}-residual-layer000",
                audit.pid
            );
            let metadata: serde_json::Value = serde_json::from_slice(
                &std::fs::read(directory.path().join(format!("{stem}.json")))
                    .map_err(Error::wrap)?,
            )
            .map_err(Error::wrap)?;
            assert_eq!(metadata["schema_version"], 1);
            assert_eq!(metadata["shape"], serde_json::json!([1, 1, width]));
            assert!(metadata.get("selected_absolute_positions").is_none());
            assert_eq!(metadata["data_bytes"], width * std::mem::size_of::<f16>());
        }
        Ok(())
    }

    #[test]
    fn detail_multirow_head_axis_preserves_f32_bits_and_c_order() -> Result<()> {
        let directory = tempfile::tempdir().map_err(Error::wrap)?;
        let audit = Audit {
            directory: directory.path().to_owned(),
            positions: BTreeSet::new(),
            counter: AtomicU64::new(0),
            rank: 0,
            pid: std::process::id(),
            detail_layer: Some(0),
            detail_tail_rows: 2,
        };
        let native = Tensor::from_vec(
            [32000i64, 32001, 32002, 32003, -1]
                .into_iter()
                .flat_map(|position| [position; 3])
                .collect::<Vec<_>>(),
            (1, 5, 3),
            &Device::Cpu,
        )?;
        let capture = ForwardAudit {
            audit: &audit,
            forward_id: 8,
            query_start: 32000,
            query_len: 4,
            absolute_position: 32003,
            native_positions: vec![32003; 3],
            detail_native_positions: Some(detail_native_positions(&native, 32000, 4, 2)?),
            batch_kind: Some(RecurrentBatchKind::Prefill),
            first_prompt_chunk: false,
            final_prompt_chunk: true,
            packed: false,
        };
        let bits = [0x80000000u32, 0x00000001, 0x3f800000, 0x7f7fffff];
        let mut values = vec![f32::NAN; 2 * 5 * 6];
        for head in 0..2 {
            for row in 0..4 {
                for channel in 0..4 {
                    values[(head * 5 + row) * 6 + 1 + channel] =
                        f32::from_bits(bits[channel] ^ (head as u32 * 0x80000000));
                }
            }
        }
        let source = Tensor::from_vec(values, (1, 2, 5, 6), &Device::Cpu)?.narrow(3, 1, 4)?;
        capture.record_detail(&source, 2, "gdn_recurrence_y", 0)?;
        let stem = format!(
            "rank0-pid{}-forward000008-pos32003-gdn_recurrence_y-layer000",
            audit.pid
        );
        let expected = (0..2)
            .flat_map(|head| {
                (2..4).flat_map(move |_| bits.map(|value| value ^ (head * 0x80000000)))
            })
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(
            std::fs::read(directory.path().join(format!("{stem}.f32"))).map_err(Error::wrap)?,
            expected
        );
        let metadata: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join(format!("{stem}.json"))).map_err(Error::wrap)?,
        )
        .map_err(Error::wrap)?;
        assert_eq!(metadata["shape"], serde_json::json!([1, 2, 2, 4]));
        assert_eq!(metadata["query_axis"], 2);
        assert_eq!(metadata["selected_query_range"], serde_json::json!([2, 4]));
        assert_eq!(
            metadata["selected_absolute_range"],
            serde_json::json!([32002, 32004])
        );
        assert_eq!(
            metadata["selected_absolute_positions"],
            serde_json::json!([32002, 32003])
        );
        assert_eq!(metadata["selected_start_offset"], 13);
        assert_eq!(metadata["dtype"], "F32_LE");
        assert_eq!(metadata["scalar_bytes"], 4);
        assert_eq!(metadata["nonfinite_values"], 0);
        assert!(capture
            .record_detail(&source, 0, "invalid_axis", 0)
            .is_err());
        Ok(())
    }

    #[test]
    fn selected_f16_row_preserves_bits_and_ignores_padding() -> Result<()> {
        let directory = tempfile::tempdir().map_err(Error::wrap)?;
        let audit = Audit {
            directory: directory.path().to_owned(),
            positions: BTreeSet::new(),
            counter: AtomicU64::new(0),
            rank: 0,
            pid: std::process::id(),
            detail_layer: None,
            detail_tail_rows: DEFAULT_DETAIL_TAIL_ROWS,
        };
        let flash = FlashParams::empty(true);
        let offsets = [32765];
        let spans = [(2, 1)];
        let positions = [32768];
        let ctx = ModelForwardContext::with_cache(
            ForwardCache::None,
            &offsets,
            &spans,
            &positions,
            &flash,
        );
        let capture = ForwardAudit {
            audit: &audit,
            forward_id: 7,
            query_start: offsets[0],
            query_len: 3,
            absolute_position: 32767,
            native_positions: vec![32767],
            detail_native_positions: None,
            batch_kind: Some(RecurrentBatchKind::Prefill),
            first_prompt_chunk: false,
            final_prompt_chunk: true,
            packed: false,
        };
        let selected_bits = [0x8000u16, 0x0001, 0x8001, 0x7bff];
        let mut values = vec![f16::ONE; 8];
        values.extend(selected_bits.map(f16::from_bits));
        values.extend([f16::NAN; 4]);
        let source = Tensor::from_vec(values, (1, 4, 4), &Device::Cpu)?;
        capture.record(&ctx, &source, "residual", Some(9))?;
        let stem = format!(
            "rank0-pid{}-forward000007-pos32767-residual-layer009",
            audit.pid
        );
        let expected = selected_bits
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(
            std::fs::read(directory.path().join(format!("{stem}.f16"))).map_err(Error::wrap)?,
            expected
        );
        let metadata: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join(format!("{stem}.json"))).map_err(Error::wrap)?,
        )
        .map_err(Error::wrap)?;
        assert_eq!(metadata["query_len"], 3);
        assert_eq!(metadata["physical_query_len"], 4);
        assert_eq!(metadata["dtype"], "F16_LE");
        assert_eq!(metadata["nonfinite_values"], 0);
        assert_eq!(
            metadata["data_sha256"],
            format!("{:x}", Sha256::digest(&expected))
        );
        let mut head_values = vec![f16::NAN; 32];
        for head in 0..2 {
            for channel in 0..4 {
                head_values[(head * 4 + 2) * 4 + channel] =
                    f16::from_bits(selected_bits[channel] ^ (head as u16 * 0x8000));
            }
        }
        let head_major = Tensor::from_vec(head_values, (1, 2, 4, 4), &Device::Cpu)?;
        capture.record_detail(&head_major, 2, "head_major", 9)?;
        let stem = format!(
            "rank0-pid{}-forward000007-pos32767-head_major-layer009",
            audit.pid
        );
        let actual =
            std::fs::read(directory.path().join(format!("{stem}.f16"))).map_err(Error::wrap)?;
        let expected = (0..2)
            .flat_map(|head| selected_bits.map(|bits| bits ^ (head * 0x8000)))
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        let metadata: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join(format!("{stem}.json"))).map_err(Error::wrap)?,
        )
        .map_err(Error::wrap)?;
        assert_eq!(metadata["query_axis"], 2);
        assert_eq!(metadata["shape"], serde_json::json!([1, 2, 1, 4]));
        assert_eq!(metadata["nonfinite_values"], 0);
        Ok(())
    }
}
