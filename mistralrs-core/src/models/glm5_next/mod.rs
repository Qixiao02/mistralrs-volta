#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    dead_code
)]

pub mod chunk_policy;
pub mod config;
pub mod dense;
pub mod direct_load;
#[cfg(all(test, feature = "v100"))]
mod direct_load_tests;
pub mod drafter;
#[cfg(feature = "v100")]
pub mod graph;
pub mod hc;
pub mod hf_weights;
pub mod kda;
pub mod layer;
#[cfg(all(test, feature = "v100"))]
mod load_bench_tests;
pub mod load_stats;
pub mod mla;
pub mod model;
pub mod moe_nvfp4;
pub mod pass_route;
pub mod pld;
#[cfg(feature = "v100")]
pub mod pp;
pub mod pp_scaled;
pub mod prefill_probe;
pub mod prefix_cache;
#[cfg(all(test, feature = "v100", feature = "nccl"))]
mod rowinv_tests;
pub mod rows;
pub mod shard_reader;
pub mod spec;
#[cfg(feature = "v100")]
pub mod spec_e2e;
#[cfg(all(test, feature = "v100", feature = "nccl"))]
mod spec_e2e_tests;
pub mod spec_multi;
#[cfg(all(test, feature = "v100", feature = "nccl"))]
mod spec_tests;
pub mod stage;
#[cfg(all(test, feature = "v100", feature = "nccl"))]
mod tap_tests;
#[cfg(test)]
mod test_load;
#[cfg(all(test, feature = "v100", feature = "nccl"))]
mod tp8_tests;
pub mod tuning;
pub mod vision;

pub use config::{Glm5NextConfig, Glm5NextKvFormat, Glm5NextLayerType};
pub use model::{Glm5NextCache, Glm5NextModel};
#[allow(unused_imports)]
pub use prefix_cache::HibernatedSlot;
