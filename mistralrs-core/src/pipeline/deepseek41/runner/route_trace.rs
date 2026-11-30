//! Opt-in dump of the routed expert ids of every forward on rank 0, for offline expert-cache analysis.

use std::{
    ffi::OsString,
    fs::File,
    io::Write,
    num::NonZeroUsize,
    ops::Range,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Tensor};
use serde_json::{json, Value};

use super::Deepseek41Model;
use crate::models::deepseek41::fast::FfnBackend;

pub(super) const ENV: &str = "DSV41_ROUTE_TRACE_DIR";
const TARGET: &str = "dsv41_route";
const SCHEMA: &str = "dsv41_route_trace_v1";
const MAGIC: [u8; 4] = *b"DSRT";
const VERSION: u16 = 1;
const HEADER_BYTES: usize = 32;
const STEM: &str = "routes-rank0";

fn dir_value(value: Option<OsString>) -> Option<PathBuf> {
    value.filter(|dir| !dir.is_empty()).map(PathBuf::from)
}

/// Pipeline stages after the first get their own file so two stage leaders never share one.
fn stem(first_layer: usize) -> String {
    if first_layer == 0 {
        STEM.to_owned()
    } else {
        format!("{STEM}-layer{first_layer}")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Phase {
    Prefill = 0,
    Decode = 1,
}

impl Phase {
    pub(super) fn of(prompt: bool) -> Self {
        if prompt {
            Self::Prefill
        } else {
            Self::Decode
        }
    }
}

/// What every record of one process shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    first_layer: u16,
    layers: u16,
    topk: u8,
    experts: u16,
}

impl Layout {
    fn of(model: &Deepseek41Model) -> Result<Self> {
        Ok(Self {
            first_layer: u16::try_from(model.spec.layer_start)?,
            layers: u16::try_from(model.spec.layers().len())?,
            topk: u8::try_from(model.config.n_activated_experts)?,
            experts: u16::try_from(model.config.n_routed_experts)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Header {
    sequence: u64,
    phase: Phase,
    start: u64,
    tokens: u32,
}

/// The 32-byte little-endian header, then `ids` as u16 `[layers][tokens][topk]`.
fn encode(layout: Layout, header: Header, ids: &[u32]) -> Result<Vec<u8>> {
    let expected = usize::from(layout.layers) * header.tokens as usize * usize::from(layout.topk);
    ensure!(
        ids.len() == expected,
        "{} route ids for {expected} places",
        ids.len()
    );
    let mut out = Vec::with_capacity(HEADER_BYTES + ids.len() * std::mem::size_of::<u16>());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.push(header.phase as u8);
    out.push(layout.topk);
    out.extend_from_slice(&header.sequence.to_le_bytes());
    out.extend_from_slice(&header.start.to_le_bytes());
    out.extend_from_slice(&header.tokens.to_le_bytes());
    out.extend_from_slice(&layout.first_layer.to_le_bytes());
    out.extend_from_slice(&layout.layers.to_le_bytes());
    for &id in ids {
        let id = u16::try_from(id)
            .ok()
            .filter(|&id| id < layout.experts)
            .with_context(|| format!("route id {id} is not one of {} experts", layout.experts))?;
        out.extend_from_slice(&id.to_le_bytes());
    }
    Ok(out)
}

/// One D2H of a forward's ids, layer-major.
fn flatten(
    routes: Vec<(usize, Tensor)>,
    layers: Range<usize>,
    tokens: usize,
    topk: usize,
) -> Result<Vec<u32>> {
    ensure!(
        routes.iter().map(|(layer, _)| *layer).eq(layers.clone()),
        "route ids of layers {:?}, the segment runs {layers:?}",
        routes.iter().map(|(layer, _)| *layer).collect::<Vec<_>>()
    );
    let ids: Vec<Tensor> = routes.into_iter().map(|(_, ids)| ids).collect();
    for part in &ids {
        ensure!(
            part.dims() == [tokens, topk],
            "route ids of shape {:?} for {tokens} tokens",
            part.dims()
        );
    }
    Ok(Tensor::cat(&ids, 0)?
        .to_dtype(DType::U32)?
        .flatten_all()?
        .to_vec1::<u32>()?)
}

fn sidecar(file: &str, model: &Deepseek41Model, layout: Layout, chunk: usize) -> Value {
    json!({
        "schema": SCHEMA,
        "file": file,
        "byte_order": "little",
        "record": {
            "header_bytes": HEADER_BYTES,
            "header": [
                {"name": "magic", "offset": 0, "type": "u8[4]", "value": "DSRT"},
                {"name": "version", "offset": 4, "type": "u16", "value": VERSION},
                {"name": "phase", "offset": 6, "type": "u8", "values": {"0": "prefill", "1": "decode"}},
                {"name": "topk", "offset": 7, "type": "u8"},
                {"name": "sequence_id", "offset": 8, "type": "u64", "meaning": "engine sequence id"},
                {"name": "start", "offset": 16, "type": "u64", "meaning": "absolute position of the first token"},
                {"name": "tokens", "offset": 24, "type": "u32"},
                {"name": "first_layer", "offset": 28, "type": "u16"},
                {"name": "layers", "offset": 30, "type": "u16"},
            ],
            "payload": {
                "type": "u16",
                "shape": ["layers", "tokens", "topk"],
                "meaning": "routed expert ids each layer used, in route kernel order",
            },
        },
        "rank": model.tp.rank,
        "world": model.tp.world,
        "layer_range": [model.spec.layer_start, model.spec.layer_end],
        "experts": layout.experts,
        "topk": layout.topk,
        "prefill_chunk": chunk,
        "decode": model.fast.as_ref().map(|fast| fast.decode.to_string()),
        "host_cache_slots": model
            .blocks
            .iter()
            .map(|block| block.moe.host_cache_slots.map(NonZeroUsize::get))
            .collect::<Vec<_>>(),
        "created_unix_s": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_secs()),
        "notes": [
            "one record per forward in run order: each prefill chunk, each decode step of each sequence",
            "the file is truncated when the runner starts, so it covers one process from its initial expert bank",
            "routing is identical on every tensor-parallel rank, so rank 0 records for all",
            "graph decode steps are read from the captured id buffers after each replay",
            "the first record that fails stops the trace with a warning; a torn last record is to be dropped",
        ],
    })
}

pub(super) struct RouteTrace {
    file: File,
    layout: Layout,
    layers: Range<usize>,
    /// Set by the first failed record; serving goes on and the analyzer drops a torn last record.
    stopped: AtomicBool,
}

impl RouteTrace {
    /// Rank 0 with `DSV41_ROUTE_TRACE_DIR` set: opens the trace and has the model keep its route ids.
    pub(super) fn from_env(model: &mut Deepseek41Model, chunk: usize) -> Option<Self> {
        let dir = dir_value(std::env::var_os(ENV))?;
        if model.tp.rank != 0 {
            return None;
        }
        match Self::open(&dir, model, chunk) {
            Ok(trace) => Some(trace),
            Err(error) => {
                tracing::warn!(target: TARGET, "route trace off: {error:#}");
                None
            }
        }
    }

    fn open(dir: &Path, model: &mut Deepseek41Model, chunk: usize) -> Result<Self> {
        ensure!(
            model.ffn_backend() == FfnBackend::Fast,
            "{ENV} needs the fast FFN backend"
        );
        let layout = Layout::of(model)?;
        let stem = stem(model.spec.layer_start);
        let file = format!("{stem}.bin");
        let trace = Self::create(dir, &stem, layout, model.spec.layers())?;
        let meta = sidecar(&file, model, layout, chunk);
        std::fs::write(
            dir.join(format!("{stem}.json")),
            serde_json::to_vec_pretty(&meta)?,
        )?;
        model.keep_routes();
        tracing::info!(target: TARGET, "route trace to {}", dir.join(file).display());
        Ok(trace)
    }

    fn create(dir: &Path, stem: &str, layout: Layout, layers: Range<usize>) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join(format!("{stem}.bin"));
        let file = File::create(&path).with_context(|| format!("creating {}", path.display()))?;
        Ok(Self {
            file,
            layout,
            layers,
            stopped: AtomicBool::new(false),
        })
    }

    /// Drops ids a failed forward left behind.
    pub(super) fn begin_forward(&self, model: &Deepseek41Model) {
        model.take_routes();
    }

    /// Appends the record of the forward that just ran `tokens` positions of `sequence` from `start`.
    pub(super) fn record(
        &self,
        routes: Vec<(usize, Tensor)>,
        sequence: usize,
        phase: Phase,
        start: usize,
        tokens: usize,
    ) {
        if self.stopped.load(Ordering::Relaxed) {
            return;
        }
        if let Err(error) = self.append(routes, sequence, phase, start, tokens) {
            self.stopped.store(true, Ordering::Relaxed);
            tracing::warn!(target: TARGET, "route trace stopped: {error:#}");
        }
    }

    fn append(
        &self,
        routes: Vec<(usize, Tensor)>,
        sequence: usize,
        phase: Phase,
        start: usize,
        tokens: usize,
    ) -> Result<()> {
        let ids = flatten(
            routes,
            self.layers.clone(),
            tokens,
            usize::from(self.layout.topk),
        )?;
        let header = Header {
            sequence: u64::try_from(sequence)?,
            phase,
            start: u64::try_from(start)?,
            tokens: u32::try_from(tokens)?,
        };
        (&self.file)
            .write_all(&encode(self.layout, header, &ids)?)
            .context("writing the route trace")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// Canonical wire-format fixture for route trace self-tests.
    const FIXTURE_HEX: &str = "44535254010001060700000000000000\
                               2a000000000000000100000001000200\
                               0000010002000300040005007f010a00\
                               14001e0028003200";
    const LAYOUT: Layout = Layout {
        first_layer: 1,
        layers: 2,
        topk: 6,
        experts: 384,
    };
    const FIXTURE_IDS: [u32; 12] = [0, 1, 2, 3, 4, 5, 383, 10, 20, 30, 40, 50];

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn fixture_header() -> Header {
        Header {
            sequence: 7,
            phase: Phase::Decode,
            start: 42,
            tokens: 1,
        }
    }

    #[test]
    fn a_record_matches_the_shared_fixture() -> Result<()> {
        let bytes = encode(LAYOUT, fixture_header(), &FIXTURE_IDS)?;
        assert_eq!(bytes.len(), HEADER_BYTES + FIXTURE_IDS.len() * 2);
        assert_eq!(hex(&bytes), FIXTURE_HEX);
        Ok(())
    }

    #[test]
    fn ids_outside_the_experts_or_of_the_wrong_count_are_refused() {
        let mut ids = FIXTURE_IDS;
        ids[3] = 384;
        assert!(encode(LAYOUT, fixture_header(), &ids).is_err());
        assert!(encode(LAYOUT, fixture_header(), &FIXTURE_IDS[..6]).is_err());
    }

    fn ids(rows: &[[u32; 6]]) -> Result<Tensor> {
        Ok(Tensor::from_vec(
            rows.concat(),
            (rows.len(), 6),
            &Device::Cpu,
        )?)
    }

    /// The decode forward the fixture encodes.
    fn fixture_routes() -> Result<Vec<(usize, Tensor)>> {
        Ok(vec![
            (1, ids(&[[0, 1, 2, 3, 4, 5]])?),
            (2, ids(&[[383, 10, 20, 30, 40, 50]])?),
        ])
    }

    #[test]
    fn forwards_append_layer_major_records() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let trace = RouteTrace::create(dir.path(), STEM, LAYOUT, 1..3)?;
        let prefill = vec![
            (1, ids(&[[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]])?),
            (
                2,
                ids(&[[12, 13, 14, 15, 16, 17], [18, 19, 20, 21, 22, 23]])?,
            ),
        ];
        trace.record(prefill, 3, Phase::Prefill, 0, 2);
        trace.record(fixture_routes()?, 7, Phase::Decode, 42, 1);
        let bytes = std::fs::read(dir.path().join(format!("{STEM}.bin")))?;
        let first = HEADER_BYTES + 2 * 2 * 6 * 2;
        assert_eq!(bytes.len(), first + HEADER_BYTES + 2 * 6 * 2);
        assert_eq!(bytes[6], Phase::Prefill as u8);
        let payload: Vec<u16> = bytes[HEADER_BYTES..first]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
        assert_eq!(payload, (0..24).collect::<Vec<u16>>());
        assert_eq!(hex(&bytes[first..]), FIXTURE_HEX);
        Ok(())
    }

    #[test]
    fn a_failed_record_ends_the_trace_at_the_last_whole_record() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let trace = RouteTrace::create(dir.path(), STEM, LAYOUT, 1..3)?;
        trace.record(fixture_routes()?, 7, Phase::Decode, 42, 1);
        let one_layer = vec![(1, ids(&[[0, 1, 2, 3, 4, 5]])?)];
        trace.record(one_layer, 7, Phase::Decode, 43, 1);
        trace.record(fixture_routes()?, 7, Phase::Decode, 44, 1);
        let bytes = std::fs::read(dir.path().join(format!("{STEM}.bin")))?;
        assert_eq!(hex(&bytes), FIXTURE_HEX);
        Ok(())
    }

    #[test]
    fn ids_of_other_layers_or_shapes_are_refused() -> Result<()> {
        let one = || ids(&[[0, 1, 2, 3, 4, 5]]);
        let swapped = vec![(2, one()?), (1, one()?)];
        assert!(flatten(swapped, 1..3, 1, 6).is_err());
        assert!(flatten(vec![(1, one()?)], 1..3, 1, 6).is_err());
        assert!(flatten(vec![(1, one()?), (2, one()?)], 1..3, 2, 6).is_err());
        Ok(())
    }

    #[test]
    fn tracing_is_opt_in_and_stage_files_do_not_collide() {
        assert_eq!(dir_value(None), None);
        assert_eq!(dir_value(Some(OsString::new())), None);
        assert_eq!(
            dir_value(Some(OsString::from("/tmp/routes"))),
            Some(PathBuf::from("/tmp/routes"))
        );
        assert_eq!(stem(0), "routes-rank0");
        assert_eq!(stem(20), "routes-rank0-layer20");
    }
}
