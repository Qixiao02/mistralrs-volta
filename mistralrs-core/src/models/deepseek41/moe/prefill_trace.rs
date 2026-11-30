use std::sync::atomic::{AtomicUsize, Ordering};

use candle_core::Result;

const SAMPLES_ENV: &str = "DSV41_PREFILL_ROUTE_TRACE_SAMPLES";
const MAX_SAMPLES: usize = 64;
const EXPERTS: usize = 384;
// Matches balanced gate/up dispatch; explicit and cold-layer calls can force short prefill.
const DECODE_MAX_ROWS: usize = 8;
const MAX_ROUTE_IDS: usize = 1 << 20;
const TILE_ROWS: [usize; 2] = [64, 128];

fn parse_limit(value: Option<&str>) -> Result<Option<usize>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value == "0" {
        return Ok(None);
    }
    let limit = value.parse::<usize>().ok();
    match limit {
        Some(limit) if (1..=MAX_SAMPLES).contains(&limit) && limit.to_string() == value => {
            Ok(Some(limit))
        }
        _ => candle_core::bail!(
            "{SAMPLES_ENV} must be 0 or a canonical integer from 1 to {MAX_SAMPLES}, got {value:?}"
        ),
    }
}

struct Samples {
    limit: usize,
    issued: AtomicUsize,
}

impl Samples {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            issued: AtomicUsize::new(0),
        }
    }

    fn take(&self, call: &Call) -> Option<usize> {
        if !call.explicit_prefill
            && !call.cold_layer_prefill
            && call.gathered_rows <= DECODE_MAX_ROWS
        {
            return None;
        }
        let mut issued = self.issued.load(Ordering::Relaxed);
        while issued < self.limit {
            match self.issued.compare_exchange_weak(
                issued,
                issued + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(issued + 1),
                Err(current) => issued = current,
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
pub(super) struct Call {
    pub start: usize,
    pub local_start: usize,
    pub local_rows: usize,
    pub gathered_rows: usize,
    pub topk: usize,
    pub sequence_parallel: bool,
    pub explicit_prefill: bool,
    pub cold_layer_prefill: bool,
}

impl Call {
    fn validate(&self, shape: &[usize]) -> Result<usize> {
        if self.gathered_rows == 0
            || self.topk == 0
            || self.topk > EXPERTS
            || shape != [self.gathered_rows, self.topk]
            || self.local_start < self.start
            || self.local_start - self.start > self.gathered_rows
            || self.local_rows > self.gathered_rows - (self.local_start - self.start)
            || (!self.sequence_parallel
                && (self.local_start != self.start || self.local_rows != self.gathered_rows))
        {
            candle_core::bail!("invalid prefill route trace shape or row ownership");
        }
        self.gathered_rows
            .checked_mul(self.topk)
            .filter(|&routes| routes <= MAX_ROUTE_IDS)
            .ok_or_else(|| candle_core::Error::msg("prefill route trace exceeds its route limit"))
    }
}

struct Histogram {
    counts: Vec<usize>,
    routes: usize,
    zero_experts: usize,
    max_routes: usize,
    tiles: [usize; TILE_ROWS.len()],
}

impl Histogram {
    fn new(call: &Call, shape: &[usize], ids: &[u32]) -> Result<Self> {
        let routes = call.validate(shape)?;
        if ids.len() != routes {
            candle_core::bail!("prefill route trace id count differs from its shape");
        }
        let mut counts = vec![0usize; EXPERTS];
        for &id in ids {
            let Some(count) = counts.get_mut(id as usize) else {
                candle_core::bail!("prefill route trace expert {id} is outside 0..{EXPERTS}");
            };
            *count += 1;
        }
        let tiles = TILE_ROWS.map(|rows| counts.iter().map(|count| count.div_ceil(rows)).sum());
        Ok(Self {
            zero_experts: counts.iter().filter(|&&count| count == 0).count(),
            max_routes: *counts.iter().max().unwrap(),
            counts,
            routes,
            tiles,
        })
    }
}

#[cfg(feature = "v100")]
pub(super) struct PrefillTrace {
    rank: usize,
    layer: usize,
    samples: Samples,
}

#[cfg(feature = "v100")]
impl PrefillTrace {
    pub(super) fn from_env(rank: usize, layer: usize) -> Result<Option<Self>> {
        let value = match std::env::var(SAMPLES_ENV) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(candle_core::Error::wrap(error)),
        };
        Ok(parse_limit(value.as_deref())?.map(|limit| Self {
            rank,
            layer,
            samples: Samples::new(limit),
        }))
    }

    pub(super) fn record(&self, ids: &candle_core::Tensor, call: Call) -> Result<()> {
        if !tracing::enabled!(target: "dsv41_prefill_routes", tracing::Level::INFO) {
            return Ok(());
        }
        let Some(sample) = self.samples.take(&call) else {
            return Ok(());
        };
        let routes = call.validate(ids.dims())?;
        if ids.dtype() != candle_core::DType::U32 {
            candle_core::bail!("prefill route trace requires U32 expert ids");
        }
        // to_vec1 copies the complete backing, so bound it to the observed ids first.
        let values = ids.flatten_all()?.force_contiguous()?.to_vec1::<u32>()?;
        let histogram = Histogram::new(&call, ids.dims(), &values)?;
        let tiles = TILE_ROWS
            .into_iter()
            .zip(histogram.tiles)
            .map(|(rows, tiles)| {
                serde_json::json!({
                    "tile_rows": rows,
                    "tiles": tiles,
                    "padded_routes": tiles * rows,
                    "padding_routes": tiles * rows - routes,
                })
            })
            .collect::<Vec<_>>();
        let event = serde_json::json!({
            "schema": "dsv41_prefill_route_histogram_v1",
            "diagnostic_only": true,
            "rank": self.rank,
            "layer": self.layer,
            "sample": sample,
            "max_samples_per_layer": self.samples.limit,
            "start": call.start,
            "local_start": call.local_start,
            "local_rows": call.local_rows,
            "gathered_rows": call.gathered_rows,
            "sequence_parallel": call.sequence_parallel,
            "explicit_prefill": call.explicit_prefill,
            "cold_layer_prefill": call.cold_layer_prefill,
            "topk": call.topk,
            "experts": EXPERTS,
            "routes": histogram.routes,
            "id_read_bytes": routes * size_of::<u32>(),
            "counts": histogram.counts,
            "zero_experts": histogram.zero_experts,
            "max_expert_routes": histogram.max_routes,
            "tile_demand": tiles,
        });
        tracing::info!(target: "dsv41_prefill_routes", "DSV41_PREFILL_ROUTES {event}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOPK: usize = 6;

    fn call(rows: usize) -> Call {
        Call {
            start: 7,
            local_start: 7,
            local_rows: rows,
            gathered_rows: rows,
            topk: TOPK,
            sequence_parallel: false,
            explicit_prefill: false,
            cold_layer_prefill: false,
        }
    }

    #[test]
    fn prefill_trace_limit_is_opt_in_and_strict() -> Result<()> {
        assert_eq!(parse_limit(None)?, None);
        assert_eq!(parse_limit(Some("0"))?, None);
        for limit in [1, MAX_SAMPLES] {
            assert_eq!(parse_limit(Some(&limit.to_string()))?, Some(limit));
        }
        for value in ["", "00", "01", "-1", "+1", " 1", "1 ", "1.0", "true", "65"] {
            assert!(parse_limit(Some(value)).is_err(), "accepted {value:?}");
        }
        Ok(())
    }

    #[test]
    fn prefill_histogram_counts_skew_zero_experts_and_tile_padding() -> Result<()> {
        let call = call(129);
        let ids = (0..call.gathered_rows)
            .flat_map(|_| 0..TOPK as u32)
            .collect::<Vec<_>>();
        let histogram = Histogram::new(&call, &[129, TOPK], &ids)?;
        assert_eq!(histogram.counts.len(), EXPERTS);
        assert_eq!(histogram.counts.iter().sum::<usize>(), 129 * TOPK);
        assert_eq!(&histogram.counts[..TOPK], &[129; TOPK]);
        assert!(histogram.counts[TOPK..].iter().all(|&count| count == 0));
        assert_eq!(histogram.zero_experts, EXPERTS - TOPK);
        assert_eq!(histogram.max_routes, 129);
        assert_eq!(histogram.tiles, [3 * TOPK, 2 * TOPK]);
        Ok(())
    }

    #[test]
    fn prefill_histogram_accepts_gathered_rows_with_empty_local_shard() -> Result<()> {
        let mut call = call(128);
        call.sequence_parallel = true;
        call.local_start += call.gathered_rows;
        call.local_rows = 0;
        let ids = (0..128 * TOPK)
            .map(|id| (id % EXPERTS) as u32)
            .collect::<Vec<_>>();
        let histogram = Histogram::new(&call, &[128, TOPK], &ids)?;
        assert_eq!(histogram.counts, vec![2; EXPERTS]);
        assert_eq!(histogram.zero_experts, 0);
        assert_eq!(histogram.max_routes, 2);
        assert_eq!(histogram.tiles, [EXPERTS; 2]);
        Ok(())
    }

    #[test]
    fn prefill_histogram_rejects_wrong_shape_ids_and_row_ownership() {
        let call = call(9);
        let ids = vec![0; 9 * TOPK];
        for shape in [vec![9 * TOPK], vec![8, TOPK], vec![9, TOPK - 1]] {
            assert!(Histogram::new(&call, &shape, &ids).is_err());
        }
        assert!(Histogram::new(&call, &[9, TOPK], &ids[..ids.len() - 1]).is_err());
        assert!(Histogram::new(&call, &[9, TOPK], &vec![EXPERTS as u32; ids.len()]).is_err());
        let mut invalid = call;
        invalid.local_start += 1;
        assert!(invalid.validate(&[9, TOPK]).is_err());
        invalid = call;
        invalid.gathered_rows = MAX_ROUTE_IDS;
        assert!(invalid.validate(&[MAX_ROUTE_IDS, TOPK]).is_err());
        assert!(self::call(0).validate(&[0, TOPK]).is_err());
    }

    #[test]
    fn prefill_sampling_skips_decode_but_keeps_short_explicit_prefill() {
        let samples = Samples::new(3);
        for rows in 1..=DECODE_MAX_ROWS {
            assert_eq!(samples.take(&call(rows)), None);
        }
        let mut short = call(1);
        short.explicit_prefill = true;
        assert_eq!(samples.take(&short), Some(1));
        short.explicit_prefill = false;
        short.cold_layer_prefill = true;
        assert_eq!(samples.take(&short), Some(2));
        assert_eq!(samples.take(&call(DECODE_MAX_ROWS + 1)), Some(3));
        assert_eq!(samples.take(&short), None);
        assert_eq!(samples.take(&call(4096)), None);
        assert_eq!(samples.issued.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn prefill_sample_limit_is_shared_across_competing_calls() {
        let samples = Samples::new(MAX_SAMPLES);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let samples = &samples;
                scope.spawn(move || {
                    for _ in 0..MAX_SAMPLES {
                        let _ = samples.take(&call(4096));
                    }
                });
            }
        });
        assert_eq!(samples.issued.load(Ordering::Relaxed), MAX_SAMPLES);
    }
}
