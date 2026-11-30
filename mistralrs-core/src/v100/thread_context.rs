//! Carries a CUDA context to another thread, whose runtime-API work would otherwise fall back to device 0.

use candle_core::cuda::cudarc::driver::result::ctx;
use candle_core::{Device, Result};

/// A CUDA context to make current on another thread; empty when there is none to carry.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ThreadContext(Option<usize>);

impl ThreadContext {
    /// The calling thread's current context.
    pub(crate) fn current() -> Result<Self> {
        let context = ctx::get_current().map_err(candle_core::Error::wrap)?;
        Ok(Self(context.map(|c| c as usize)))
    }

    /// `device`'s context; non-CUDA devices carry none.
    pub(crate) fn of(device: &Device) -> Self {
        match device {
            Device::Cuda(dev) => Self(Some(dev.cuda_stream().context().cu_ctx() as usize)),
            _ => Self(None),
        }
    }

    /// Makes the carried context current here; whoever captured it keeps it alive.
    pub(crate) fn bind(self) -> Result<()> {
        let Some(context) = self.0 else {
            return Ok(());
        };
        unsafe { ctx::set_current(context as _) }.map_err(candle_core::Error::wrap)
    }
}
