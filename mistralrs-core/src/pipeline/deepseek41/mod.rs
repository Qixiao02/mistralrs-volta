//! DeepSeek-V4.1 engine pipeline.

mod inputs;
mod load;
mod options;
mod pipeline;
mod plan;
mod runner;
mod states;

pub(crate) use options::deepseek41_options_configured;
pub use options::{
    deepseek41_options, set_deepseek41_options, Deepseek41Backend, Deepseek41Decode,
    Deepseek41HostCache, Deepseek41Memory, Deepseek41Options, OptionsParseError,
};

pub(crate) use load::{
    assemble_from_model, load_pipeline, rank_device, AssembleModelArgs, LoadArgs,
};
pub(crate) use plan::segment_for_topology;

#[cfg(all(test, feature = "v100", feature = "nccl"))]
pub(crate) use runner::active_kv::run_active_ram_diagnostic;

#[cfg(test)]
pub(crate) use {
    inputs::{StepInputs, StepRow},
    load::assemble,
};
