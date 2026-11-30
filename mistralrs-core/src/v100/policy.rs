//! Hardware policy decisions for the V100 port.
//!
//! These helpers only gate *existing* backends on pre-Ampere hardware. They never
//! enable new code paths, so a non-Volta device keeps today's behavior exactly.

use super::capability::min_compute_capability;

/// Compute capability at or above which this codebase's sm80-only kernels
/// (FlashInfer decode, CUTLASS 3.x paths, native bf16/fp8) are usable.
pub const SM80: u32 = 800;

/// `true` when `cc` can run the sm80-only backends. Unknown capability returns
/// `true` so platforms without a capability probe keep their current behavior.
pub fn flashinfer_allowed_for(cc: Option<u32>) -> bool {
    cc.is_none_or(|cc| cc >= SM80)
}

/// `flashinfer_allowed_for` applied to the runtime-detected capability.
pub fn flashinfer_allowed_by_hardware() -> bool {
    flashinfer_allowed_for(min_compute_capability())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_capability_keeps_existing_behavior() {
        assert!(flashinfer_allowed_for(None));
    }

    #[test]
    fn pre_ampere_is_rejected() {
        for cc in [700, 720, 750] {
            assert!(
                !flashinfer_allowed_for(Some(cc)),
                "cc {cc} must not use sm80 kernels"
            );
        }
    }

    #[test]
    fn ampere_and_newer_are_allowed() {
        for cc in [800, 860, 890, 900, 1003] {
            assert!(
                flashinfer_allowed_for(Some(cc)),
                "cc {cc} should be allowed"
            );
        }
    }
}
