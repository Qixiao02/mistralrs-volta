// Reached by the segment API, the TP run and the tests until the PP x TP engine is wired to it.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    dead_code
)]

pub(crate) mod attn;
#[cfg(feature = "v100")]
pub(crate) mod attn_fast;
pub(crate) mod compress;
pub(crate) mod config;
#[cfg(any(feature = "v100", test))]
pub(crate) mod decode_probe;
pub(crate) mod direct_load;
#[cfg(any(feature = "v100", test))]
pub(crate) mod dspark;
pub(crate) mod dspark_taps;
pub(crate) mod engram;
#[cfg(feature = "v100")]
pub(crate) mod engram_fast;
pub(crate) mod fast;
#[cfg(test)]
mod golden_ops;
pub(crate) mod hc;
pub(crate) mod hc_fast;
pub(crate) mod hf_engram;
pub(crate) mod hf_weights;
pub(crate) mod hidden_io;
pub(crate) mod layer;
pub(crate) mod load;
pub(crate) mod metrics;
pub(crate) mod model;
#[cfg(feature = "v100")]
pub(crate) mod model_ced;
pub(crate) mod model_fast;
#[cfg(feature = "v100")]
pub(crate) mod model_graph;
pub(crate) mod moe;
pub(crate) mod moe_fast;
pub(crate) mod moe_mxfp4_fast;
pub(crate) mod mxfp4;
pub(crate) mod npz;
pub(crate) mod ops;
#[cfg(all(feature = "v100", feature = "nccl"))]
mod ordered_attention;
pub(crate) mod pp_scaled;
#[cfg(all(test, feature = "v100"))]
mod prefill_probe;
pub(crate) mod prefix_cache;
#[cfg(any(feature = "v100", test))]
mod probe_hash;
pub(crate) mod quant;
#[cfg(test)]
mod rank_run;
pub(crate) mod rope;
pub(crate) mod route;
pub(crate) mod sequence_parallel;
pub(crate) mod shard_reader;
pub(crate) mod sparse;
pub(crate) mod state;
#[cfg(test)]
pub(crate) mod tests;
