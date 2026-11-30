//! V100 versions of models whose upstream code needs newer GPUs or runs unsharded; the loaders pick them when
//! [`super::enabled`] holds.

pub(crate) mod qwen4_exp;
