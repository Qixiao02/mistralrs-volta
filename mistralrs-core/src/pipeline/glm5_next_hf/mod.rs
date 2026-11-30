//! GLM-5.3-Flash NVFP4 as an engine pipeline: a model of two pipeline stages, each a group of four tensor-parallel ranks
//! that run as separate processes, with the stage handoffs through pinned host memory.

mod inputs;
mod load;
mod loader;
mod lookahead;
mod options;
mod pipeline;
pub(crate) mod plan;
#[cfg(test)]
mod reference;
mod reserve;
mod runner;
mod serve_tuning;
mod stage_model;
mod state_pool;
#[cfg(test)]
mod state_tests;
mod states;
mod think_guard;
mod tool_json_draft;
mod warm_policy;

pub use options::{
    glm5_next_options, set_glm5_next_options, Glm5NextDecode, Glm5NextDrafterExec, Glm5NextHandoff,
    Glm5NextHead, Glm5NextMicrobatches, Glm5NextOptions, Glm5NextOptionsError,
};

pub(crate) use loader::{Glm5NextHfLoader, GLM5_NEXT_ARCHITECTURE};
