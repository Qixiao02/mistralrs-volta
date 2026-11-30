//! Direct loading of the HF NVFP4 checkpoint onto one CUDA device: shard bytes are read with positioned reads into reused
//! page-locked staging buffers and copied straight to their place in uninitialized device tensors, so a rank reads and copies
//! only the rows and columns it holds, and the host allocates nothing per tensor. The reference path of `hf_weights` stays as
//! the definition of what the loaded tensors must be.

use std::{collections::HashMap, fmt, path::PathBuf, sync::Arc};

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Linear;
use mistralrs_quant::{
    GgufExpertResidency, QuantMethod, QuantMethodConfig, QuantizedWeightSource, Shard,
    UnquantLinear,
};

#[cfg(feature = "v100")]
use super::load_stats::{timed, timed_bytes, LoadStep};
use super::{
    config::Glm5NextConfig,
    hf_weights::{module_tensors, HfTransform},
    shard_reader::{Cut, Located, ShardDtype, ShardReader},
};

#[cfg(feature = "v100")]
mod staging {
    use std::sync::{Arc, Mutex};

    use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext};
    use candle_core::{Device, Result};

    /// Bytes of one page-locked staging buffer; a copy is cut into pieces of at most this size.
    pub(super) const STAGING_BYTES: usize = 8 << 20;
    /// Staging buffers one upload holds: one fills while the other copies.
    const BUFFERS_PER_UPLOAD: usize = 2;

    /// A page-locked host buffer, the event of the last copy out of it and the scratch of column cuts.
    pub(super) struct Staging {
        host: *mut u8,
        event: sys::CUevent,
        pub(super) scratch: Vec<u8>,
        context: Arc<CudaContext>,
    }

    // Safety: the buffer and event belong to this value alone and are only used with its context bound.
    unsafe impl Send for Staging {}

    impl Staging {
        fn new(context: &Arc<CudaContext>) -> Result<Self> {
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;
            let mut host = std::ptr::null_mut();
            // Safety: a fresh allocation owned by the returned value.
            unsafe { sys::cuMemHostAlloc(&mut host, STAGING_BYTES, sys::CU_MEMHOSTALLOC_PORTABLE) }
                .result()
                .map_err(candle_core::Error::wrap)?;
            let mut event = std::ptr::null_mut();
            // Safety: a fresh event owned by the returned value.
            let created = unsafe {
                sys::cuEventCreate(
                    &mut event,
                    sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32,
                )
            }
            .result();
            if let Err(e) = created {
                // Safety: allocated above and not shared yet.
                let _ = unsafe { sys::cuMemFreeHost(host) };
                return Err(candle_core::Error::wrap(e));
            }
            Ok(Self {
                host: host.cast(),
                event,
                scratch: Vec::new(),
                context: context.clone(),
            })
        }

        /// Waits until the copy that last read this buffer is done.
        pub(super) fn wait(&self) -> Result<()> {
            // Safety: the event is valid; one never recorded completes at once.
            unsafe { sys::cuEventSynchronize(self.event) }
                .result()
                .map_err(candle_core::Error::wrap)
        }

        /// The first `bytes` of the buffer and the scratch, as two borrows.
        pub(super) fn buffers(&mut self, bytes: usize) -> (&mut Vec<u8>, &mut [u8]) {
            assert!(bytes <= STAGING_BYTES);
            // Safety: `host` holds STAGING_BYTES, no copy reads it (the caller waited), and only `&mut self` reaches it.
            let host = unsafe { std::slice::from_raw_parts_mut(self.host, bytes) };
            (&mut self.scratch, host)
        }

        /// Starts the copy of the first `bytes` to device address `dst` on `stream` and marks the buffer busy until it ends.
        pub(super) fn copy_to(&self, dst: u64, bytes: usize, stream: sys::CUstream) -> Result<()> {
            // Safety: `dst` is the caller's device range of `bytes`; the buffer stays valid and untouched until the event.
            unsafe { sys::cuMemcpyHtoDAsync_v2(dst, self.host.cast(), bytes, stream) }
                .result()
                .map_err(candle_core::Error::wrap)?;
            // Safety: the event is valid.
            unsafe { sys::cuEventRecord(self.event, stream) }
                .result()
                .map_err(candle_core::Error::wrap)
        }
    }

    impl Drop for Staging {
        fn drop(&mut self) {
            let _ = self.context.bind_to_thread();
            // Safety: both were created in `new` and are released once; the copy that reads the buffer must end first.
            unsafe {
                let _ = sys::cuEventSynchronize(self.event);
                let _ = sys::cuEventDestroy_v2(self.event);
                let _ = sys::cuMemFreeHost(self.host.cast());
            }
        }
    }

    /// Staging buffers handed out in pairs and taken back; the set grows to what the loading threads use.
    pub(super) struct Pool {
        pub(super) context: Arc<CudaContext>,
        free: Mutex<Vec<Staging>>,
    }

    impl Pool {
        pub(super) fn new(device: &Device) -> Result<Self> {
            Ok(Self {
                context: device.as_cuda_device()?.cuda_stream().context().clone(),
                free: Mutex::new(Vec::new()),
            })
        }

        pub(super) fn take(&self) -> Result<[Staging; BUFFERS_PER_UPLOAD]> {
            let mut have = {
                let mut free = self.free.lock().expect("staging pool lock");
                let keep = free.len().saturating_sub(BUFFERS_PER_UPLOAD);
                free.split_off(keep)
            };
            while have.len() < BUFFERS_PER_UPLOAD {
                have.push(Staging::new(&self.context)?);
            }
            let second = have.pop().expect("two buffers");
            let first = have.pop().expect("two buffers");
            Ok([first, second])
        }

        pub(super) fn give(&self, pair: [Staging; BUFFERS_PER_UPLOAD]) {
            self.free.lock().expect("staging pool lock").extend(pair);
        }
    }
}

/// The checkpoint's tensors by module name, read straight into device tensors of one CUDA device.
pub struct Glm5NextDirectLoader {
    reader: ShardReader,
    modules: HashMap<String, Located>,
    device: Device,
    dtype: DType,
    #[cfg(feature = "v100")]
    staging: staging::Pool,
}

impl fmt::Debug for Glm5NextDirectLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Glm5NextDirectLoader({} tensors)", self.modules.len())
    }
}

fn candle_dtype(dtype: ShardDtype) -> Option<DType> {
    match dtype {
        ShardDtype::Bf16 => Some(DType::BF16),
        ShardDtype::F16 => Some(DType::F16),
        ShardDtype::F32 => Some(DType::F32),
        ShardDtype::U8 => Some(DType::U8),
        ShardDtype::F8E4M3 => Some(DType::F8E4M3),
        ShardDtype::Other => None,
    }
}

impl Glm5NextDirectLoader {
    /// A loader over `files` for `device`, handing dense weights out as `dtype`.
    pub fn open(
        files: &[PathBuf],
        cfg: &Glm5NextConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if !device.is_cuda() {
            candle_core::bail!("the direct GLM-5.3 loader needs a CUDA device");
        }
        let reader = ShardReader::open(files)?;
        let mut modules = HashMap::new();
        for name in reader.names() {
            let Some(located) = reader.get(name) else {
                continue;
            };
            for (module, transform) in module_tensors(name, cfg) {
                if transform == HfTransform::Plain {
                    modules.insert(module, located.clone());
                }
            }
        }
        Ok(Self {
            reader,
            modules,
            device: device.clone(),
            dtype,
            #[cfg(feature = "v100")]
            staging: staging::Pool::new(device)?,
        })
    }

    pub(super) fn device(&self) -> &Device {
        &self.device
    }

    pub(super) fn contains(&self, module: &str) -> bool {
        self.modules.contains_key(module)
    }

    /// The tensor behind module tensor `module`.
    pub(super) fn locate(&self, module: &str) -> Result<&Located> {
        self.modules.get(module).ok_or_else(|| {
            candle_core::Error::CannotFindTensor {
                path: module.to_string(),
            }
            .bt()
        })
    }

    /// A scalar tensor as f32, the way the reference path converts it.
    pub(super) fn read_f32(&self, loc: &Located) -> Result<f32> {
        if loc.bytes != loc.dtype.size_in_bytes() as u64 {
            candle_core::bail!("expected a scalar tensor, got shape {:?}", loc.shape);
        }
        let mut raw = [0u8; 4];
        let raw = &mut raw[..loc.bytes as usize];
        self.reader.read_at(loc, 0, raw)?;
        match loc.dtype {
            ShardDtype::F32 => Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
            ShardDtype::Bf16 => Ok(half::bf16::from_le_bytes([raw[0], raw[1]]).to_f32()),
            ShardDtype::F16 => Ok(half::f16::from_le_bytes([raw[0], raw[1]]).to_f32()),
            other => candle_core::bail!("cannot read a {other:?} scalar as f32"),
        }
    }

    /// An uninitialized device tensor of the shard element type `dtype`, to be filled by [`Self::upload_cut`].
    pub(super) fn alloc(&self, shape: &[usize], dtype: ShardDtype) -> Result<Tensor> {
        let dtype = candle_dtype(dtype).ok_or_else(|| {
            candle_core::Error::msg("cannot allocate a tensor of an unknown type")
        })?;
        // Safety: the callers write every element before anything reads the tensor.
        unsafe { Tensor::empty(shape, dtype, &self.device) }
    }

    /// Dense weight `name` cut as `shard` and cast to the loader's dtype; `None` when the direct path does not cover it
    /// (a missing tensor, a type or rank it does not move).
    pub(super) fn dense_weight(&self, name: &str, shard: Shard) -> Result<Option<Tensor>> {
        let Some(loc) = self.modules.get(name) else {
            return Ok(None);
        };
        if !matches!(loc.dtype, ShardDtype::Bf16 | ShardDtype::F16) || loc.shape.len() != 2 {
            return Ok(None);
        }
        let shape = loc.matrix()?;
        let cut = Cut::of_shard(shape, shard)?;
        let weight = self.alloc(&[cut.rows, cut.cols], loc.dtype)?;
        let private = matches!(shard, Shard::Simple { dim: 0, world_size, .. } if world_size > 1);
        self.upload_cut(loc, &cut, device_ptr(&weight)?, private)?;
        if weight.dtype() == self.dtype {
            Ok(Some(weight))
        } else {
            Ok(Some(weight.to_dtype(self.dtype)?))
        }
    }

    /// Runs `f` on the loading threads, which have this device's context.
    #[cfg(feature = "v100")]
    pub(super) fn parallel<T: Send>(&self, f: impl FnOnce() -> T + Send) -> Result<T> {
        self.staging
            .context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        Ok(crate::v100::load_pool::load_pool()?.install(f))
    }

    #[cfg(not(feature = "v100"))]
    pub(super) fn parallel<T: Send>(&self, f: impl FnOnce() -> T + Send) -> Result<T> {
        Ok(f())
    }

    /// Reads `cut` of `loc` into the device range starting at address `dst`. `private` says no other rank reads these
    /// bytes, so their cached pages may go once copied.
    #[cfg(feature = "v100")]
    pub(super) fn upload_cut(
        &self,
        loc: &Located,
        cut: &Cut,
        dst: u64,
        private: bool,
    ) -> Result<()> {
        let elem = loc.dtype.size_in_bytes();
        let out_row = cut.cols * elem;
        if out_row == 0 || out_row > staging::STAGING_BYTES {
            candle_core::bail!("a cut row of {out_row} bytes does not fit a staging buffer");
        }
        self.staging
            .context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let stream = self.device.as_cuda_device()?.cuda_stream().cu_stream();
        let chunk_rows = (staging::STAGING_BYTES / out_row).clamp(1, cut.rows.max(1));
        let mut pair = self.staging.take()?;
        let copied = (|| -> Result<()> {
            for (turn, first) in (0..cut.rows).step_by(chunk_rows).enumerate() {
                let take = chunk_rows.min(cut.rows - first);
                let bytes = take * out_row;
                let slot = &mut pair[turn % pair.len()];
                timed(LoadStep::Upload, || slot.wait())?;
                let (scratch, host) = slot.buffers(bytes);
                timed_bytes(LoadStep::Read, bytes as u64, || {
                    self.reader
                        .read_rows(loc, cut, first..first + take, scratch, host)
                })?;
                timed_bytes(LoadStep::Upload, bytes as u64, || {
                    slot.copy_to(dst + (first * out_row) as u64, bytes, stream)
                })?;
            }
            Ok(())
        })();
        self.staging.give(pair);
        copied?;
        if private {
            let row_bytes = loc.matrix()?.1 * elem;
            self.reader.release_pages(
                loc,
                (cut.row0 * row_bytes) as u64,
                (cut.rows * row_bytes) as u64,
            );
        }
        Ok(())
    }

    #[cfg(not(feature = "v100"))]
    pub(super) fn upload_cut(
        &self,
        _loc: &Located,
        _cut: &Cut,
        _dst: u64,
        _private: bool,
    ) -> Result<()> {
        candle_core::bail!("the direct GLM-5.3 loader needs the v100 feature")
    }
}

/// Device address of a tensor's first element; the tensor must outlive the copies into it.
#[cfg(feature = "v100")]
pub(super) fn device_ptr(t: &Tensor) -> Result<u64> {
    crate::cuda::qwen4_exp::dev_ptr(t)
}

#[cfg(not(feature = "v100"))]
pub(super) fn device_ptr(_t: &Tensor) -> Result<u64> {
    candle_core::bail!("the direct GLM-5.3 loader needs the v100 feature")
}

/// Serves the dense linears of the modules from a [`Glm5NextDirectLoader`] through the weight-source hook of the
/// VarBuilder.
pub struct Glm5NextDirectSource(pub Arc<Glm5NextDirectLoader>);

impl QuantizedWeightSource for Glm5NextDirectSource {
    fn contains(&self, name: &str) -> bool {
        self.0.contains(name)
    }

    fn load_linear(
        &self,
        key: &str,
        device: &Device,
        shard: Shard,
    ) -> Result<Option<Arc<dyn QuantMethod>>> {
        if !device.same_device(self.0.device()) {
            return Ok(None);
        }
        let Some(weight) = self.0.dense_weight(&format!("{key}.weight"), shard)? else {
            return Ok(None);
        };
        Ok(Some(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(weight, None)),
        )?)))
    }

    fn load_linear_resident(
        &self,
        key: &str,
        device: &Device,
        shard: Shard,
        residency: GgufExpertResidency,
    ) -> Result<Option<Arc<dyn QuantMethod>>> {
        match residency {
            GgufExpertResidency::Device | GgufExpertResidency::DeviceOnly => {
                self.load_linear(key, device, shard)
            }
            GgufExpertResidency::HostPinned | GgufExpertResidency::HostMappedRows => Ok(None),
        }
    }

    fn load_optional_tensor(&self, _name: &str, _device: &Device) -> Result<Option<Tensor>> {
        Ok(None)
    }

    fn shard_alignment(&self, _key: &str) -> Result<usize> {
        Ok(1)
    }

    fn pack_factor(&self, _dtype: DType) -> Result<usize> {
        Ok(1)
    }

    fn pack_factor_for(&self, _key: &str, _dtype: DType) -> Result<Option<usize>> {
        Ok(Some(1))
    }
}
