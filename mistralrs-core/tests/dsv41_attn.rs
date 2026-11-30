//! Harness entry for the DSv4.1 attention operator tests: `h.sh buildtest NAME OUT mistralrs-core dsv41_attn`.
#![cfg(feature = "v100")]
#![allow(dead_code)]

// Linking the library is what brings in libmistralrscuda, the home of the kernels these tests call.
use mistralrs_core::{dsv41_idx, dsv41_idx_ref};

#[path = "../src/v100/dsv41_attn.rs"]
mod dsv41_attn;
#[path = "../src/v100/dsv41_attn_test.rs"]
mod dsv41_attn_test;
