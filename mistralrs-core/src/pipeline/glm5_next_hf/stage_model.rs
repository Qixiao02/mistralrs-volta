//! Stage model wrapper that pairs a [`Glm5NextModel`] shard with an optional DFlash2 drafter on the head stage.

#[cfg(feature = "v100")]
use std::path::Path;

#[cfg(feature = "v100")]
use anyhow::ensure;
use anyhow::{bail, Result};
use candle_core::{Device, Tensor};

use super::{
    inputs::RowSampleSpec,
    runner::{
        CheckpointView, MultiProposeItem, MultiSampledProposeItem, PassModel, PrefixInit,
        ProposeRequest, RunnerConfig, SparseDraftProposal, SpecDrafts, TapInput,
    },
    state_pool::StateOps,
};
use crate::models::glm5_next::{
    chunk_policy::PassCost,
    pass_route::PassKind,
    pld::{PldMode, PldState},
    prefix_cache::{
        Glm5PrefixCache, Glm5PrefixCacheConfig, PrefixMatch, DEFAULT_MIN_PREFIX_TOKENS,
    },
    spec::{TapHeadOut, TapPath, VerifyHead},
    spec_multi::{MultiSlotSlice, SpecTreePlan},
    stage::{Glm5NextHeadMode, Glm5NextStageIn, Glm5NextStageOut, Glm5NextStageSpec, STREAM_DTYPE},
    Glm5NextCache, Glm5NextKvFormat, Glm5NextModel,
};
#[cfg(feature = "v100")]
use crate::{
    models::glm5_next::{
        drafter::{
            first_stage_taps_for_split, Drafter, DrafterEmbedding, DrafterExec, DrafterPrecision,
            DrafterState, SampledProposeArgs, SelectSampledArgs, CANDIDATES, DRAFTS,
            MAX_CONTEXT_ROWS, TAP_LAYERS,
        },
        pld::PldQuery,
        spec::{greedy_device, Glm5NextVerifyGraphs},
        spec_e2e::{pack_rows_with_taps, pack_sliced_rows_with_taps, unpack_rows_with_taps},
    },
    pipeline::glm5_next_hf::options::Glm5NextDrafterExec,
    v100::glm5_kda_verify::KdaVerifyMode,
};

#[cfg(feature = "v100")]
pub(super) const HEAD_DTYPE: candle_core::DType = candle_core::DType::F16;
#[cfg(feature = "v100")]
const DRAFTER_EXEC_ENV: &str = "GLM5_DRAFTER_EXEC";
#[cfg(feature = "v100")]
const STAGE_PASS_CUSHION_BYTES: u64 = 128 << 20;

#[cfg(feature = "v100")]
pub(super) fn ensure_contiguous_taps(
    tap: &TapInput<'_>,
) -> Result<[Option<Tensor>; TAP_LAYERS.len()]> {
    ensure!(
        tap.front.len() + tap.own.len() == TAP_LAYERS.len(),
        "{} + {} taps where the drafter reads {}",
        tap.front.len(),
        tap.own.len(),
        TAP_LAYERS.len()
    );
    let mut out: [Option<Tensor>; TAP_LAYERS.len()] = std::array::from_fn(|_| None);
    for (slot, t) in out.iter_mut().zip(tap.front.iter().chain(tap.own.iter())) {
        if !t.is_contiguous() {
            *slot = Some(t.contiguous()?);
        }
    }
    Ok(out)
}

#[cfg(feature = "v100")]
pub(super) fn tap_refs<'a>(
    tap: &'a TapInput<'a>,
    owned: &'a [Option<Tensor>; TAP_LAYERS.len()],
) -> [&'a Tensor; TAP_LAYERS.len()] {
    let mut raw = tap.front.iter().chain(tap.own.iter());
    std::array::from_fn(|i| {
        let orig = raw.next().expect("checked TAP_LAYERS length");
        owned[i].as_ref().unwrap_or(orig)
    })
}

#[cfg(all(feature = "v100", unix))]
mod draft_sync_shm {
    use std::ffi::{c_void, CString};
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
    use std::sync::Mutex;

    use anyhow::Result;
    use candle_core::{DType, Device, Tensor};
    use mistralrs_quant::distributed::SumAllReduce;

    const DRAFT_SYNC_RING_SLOTS: usize = 4;
    const DRAFT_SYNC_RING_MASK: u32 = (DRAFT_SYNC_RING_SLOTS - 1) as u32;
    const DRAFT_SYNC_MAX_RANKS: usize = 8;
    const DRAFT_SYNC_TAG_STRIDE: usize = 64;
    const DRAFT_SYNC_ACK_OFFSET: usize = DRAFT_SYNC_RING_SLOTS * DRAFT_SYNC_TAG_STRIDE;
    const DRAFT_SYNC_HEADER_BYTES: usize = 4096;
    pub(super) const DRAFT_SYNC_MAX_WORDS: usize = 4096;
    const DRAFT_SYNC_SLOT_BYTES: usize = DRAFT_SYNC_MAX_WORDS * std::mem::size_of::<u32>();
    const DRAFT_SYNC_SHM_BYTES: usize =
        DRAFT_SYNC_HEADER_BYTES + DRAFT_SYNC_RING_SLOTS * DRAFT_SYNC_SLOT_BYTES;
    const DRAFT_SYNC_NAME_BYTES: usize = 96;
    const DRAFT_SYNC_PAGE_BYTES: usize = 4096;
    const DRAFT_SYNC_SPIN_BEFORE_YIELD: u32 = 4_096;
    const DRAFT_SYNC_PROBE_WORDS: usize = 4;
    const DRAFT_SYNC_SHM_PREFIX: &str = "/dev/shm/mistralrs_glm5_dsync";

    const _: () = assert!(
        DRAFT_SYNC_ACK_OFFSET
            + DRAFT_SYNC_RING_SLOTS * DRAFT_SYNC_MAX_RANKS * DRAFT_SYNC_TAG_STRIDE
            <= DRAFT_SYNC_HEADER_BYTES
    );

    struct ShmUnlinkGuard(CString);

    impl Drop for ShmUnlinkGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = libc::unlink(self.0.as_ptr());
            }
        }
    }

    struct DraftSyncState {
        seq: u32,
        prev_seq: [u32; DRAFT_SYNC_RING_SLOTS],
    }

    pub(super) struct DraftSyncShm {
        ptr: *mut u8,
        len: usize,
        rank: usize,
        world: usize,
        state: Mutex<DraftSyncState>,
    }

    unsafe impl Send for DraftSyncShm {}
    unsafe impl Sync for DraftSyncShm {}

    impl Drop for DraftSyncShm {
        fn drop(&mut self) {
            unsafe {
                let _ = libc::munmap(self.ptr.cast::<c_void>(), self.len);
            }
        }
    }

    fn next_nonzero_seq(prev: u32) -> u32 {
        let next = prev.wrapping_add(1);
        if next == 0 {
            DRAFT_SYNC_RING_SLOTS as u32
        } else {
            next
        }
    }

    fn wait_u32_eq(atom: &AtomicU32, target: u32) {
        let mut spin = 0u32;
        while atom.load(Ordering::Acquire) != target {
            spin = spin.wrapping_add(1);
            if spin >= DRAFT_SYNC_SPIN_BEFORE_YIELD {
                spin = 0;
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }

    impl DraftSyncShm {
        pub(super) fn init(
            comm: &std::sync::Arc<mistralrs_quant::Comm>,
            device: &Device,
        ) -> Result<Option<Self>> {
            let (rank, world) = (comm.rank(), comm.world_size());
            if world <= 1 || world > DRAFT_SYNC_MAX_RANKS {
                return Ok(None);
            }
            static NONCE: AtomicU64 = AtomicU64::new(1);
            let mut name_buf = [0u8; DRAFT_SYNC_NAME_BYTES];
            let mut rank0_ptr: *mut u8 = std::ptr::null_mut();
            let mut unlink_guard: Option<ShmUnlinkGuard> = None;

            if rank == 0 {
                let id = NONCE.fetch_add(1, Ordering::Relaxed);
                let path = format!("{DRAFT_SYNC_SHM_PREFIX}_{}_{id}", std::process::id());
                if path.len() < DRAFT_SYNC_NAME_BYTES {
                    if let Ok(c_path) = CString::new(path.as_bytes()) {
                        let fd = unsafe {
                            libc::open(
                                c_path.as_ptr(),
                                libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                                0o600,
                            )
                        };
                        if fd >= 0 {
                            let guard = ShmUnlinkGuard(c_path);
                            let trunc =
                                unsafe { libc::ftruncate(fd, DRAFT_SYNC_SHM_BYTES as libc::off_t) };
                            let mapped = if trunc == 0 {
                                unsafe {
                                    libc::mmap(
                                        std::ptr::null_mut(),
                                        DRAFT_SYNC_SHM_BYTES,
                                        libc::PROT_READ | libc::PROT_WRITE,
                                        libc::MAP_SHARED,
                                        fd,
                                        0,
                                    )
                                }
                            } else {
                                libc::MAP_FAILED
                            };
                            unsafe {
                                let _ = libc::close(fd);
                            }
                            if mapped != libc::MAP_FAILED {
                                #[cfg(target_os = "linux")]
                                unsafe {
                                    let _ = libc::madvise(
                                        mapped,
                                        DRAFT_SYNC_SHM_BYTES,
                                        libc::MADV_NOHUGEPAGE,
                                    );
                                }
                                unsafe {
                                    std::ptr::write_bytes(
                                        mapped.cast::<u8>(),
                                        0,
                                        DRAFT_SYNC_SHM_BYTES,
                                    );
                                }
                                rank0_ptr = mapped.cast::<u8>();
                                name_buf[..path.len()].copy_from_slice(path.as_bytes());
                                unlink_guard = Some(guard);
                            }
                        }
                    }
                }
            }

            let synced_name = comm.broadcast_bytes_from_rank0(device, &name_buf)?;
            let mut local_ptr: *mut u8 = std::ptr::null_mut();
            if rank == 0 {
                local_ptr = rank0_ptr;
            } else if synced_name.first().copied().unwrap_or(0) != 0 {
                let end = synced_name
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(synced_name.len());
                if let Ok(path) = std::str::from_utf8(&synced_name[..end]) {
                    if path.starts_with(DRAFT_SYNC_SHM_PREFIX) {
                        if let Ok(c_path) = CString::new(path.as_bytes()) {
                            let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR, 0) };
                            if fd >= 0 {
                                let mapped = unsafe {
                                    libc::mmap(
                                        std::ptr::null_mut(),
                                        DRAFT_SYNC_SHM_BYTES,
                                        libc::PROT_READ | libc::PROT_WRITE,
                                        libc::MAP_SHARED,
                                        fd,
                                        0,
                                    )
                                };
                                unsafe {
                                    let _ = libc::close(fd);
                                }
                                if mapped != libc::MAP_FAILED {
                                    #[cfg(target_os = "linux")]
                                    unsafe {
                                        let _ = libc::madvise(
                                            mapped,
                                            DRAFT_SYNC_SHM_BYTES,
                                            libc::MADV_NOHUGEPAGE,
                                        );
                                    }
                                    for off in
                                        (0..DRAFT_SYNC_SHM_BYTES).step_by(DRAFT_SYNC_PAGE_BYTES)
                                    {
                                        unsafe {
                                            AtomicU8::from_ptr(mapped.cast::<u8>().add(off))
                                                .fetch_or(0, Ordering::Relaxed);
                                        }
                                    }
                                    local_ptr = mapped.cast::<u8>();
                                }
                            }
                        }
                    }
                }
            }

            // 16-byte (4 x f32) probe aligns to IslandAllReduce PACK_BYTES so startup never latches warn_fallback_once.
            let ready = if local_ptr.is_null() { 0.0f32 } else { 1.0f32 };
            let probe = [ready; DRAFT_SYNC_PROBE_WORDS];
            let sum_res = SumAllReduce::new(comm)
                .sum_all_reduce(&Tensor::new(probe.as_slice(), device)?.to_dtype(DType::F32)?)
                .and_then(|t| t.to_vec1::<f32>());
            drop(unlink_guard);
            let all_ok = sum_res
                .ok()
                .and_then(|v| v.first().copied())
                .is_some_and(|total| (total - world as f32).abs() < 0.5);
            if !all_ok || local_ptr.is_null() {
                if !local_ptr.is_null() {
                    unsafe {
                        let _ = libc::munmap(local_ptr.cast::<c_void>(), DRAFT_SYNC_SHM_BYTES);
                    }
                }
                return Ok(None);
            }
            if rank == 0 {
                tracing::info!(
                    "[v100] GLM-5.3 DFlash2 cross-island draft sync enabled via /dev/shm (max_words={DRAFT_SYNC_MAX_WORDS})"
                );
            }
            Ok(Some(Self {
                ptr: local_ptr,
                len: DRAFT_SYNC_SHM_BYTES,
                rank,
                world,
                state: Mutex::new(DraftSyncState {
                    seq: 0,
                    prev_seq: [0; DRAFT_SYNC_RING_SLOTS],
                }),
            }))
        }

        #[inline]
        unsafe fn tx_seq_ref(&self, slot: usize) -> &AtomicU32 {
            AtomicU32::from_ptr(self.ptr.add(slot * DRAFT_SYNC_TAG_STRIDE).cast::<u32>())
        }

        #[inline]
        unsafe fn ack_ref(&self, slot: usize, rank: usize) -> &AtomicU32 {
            let off = DRAFT_SYNC_ACK_OFFSET
                + (slot * DRAFT_SYNC_MAX_RANKS + rank) * DRAFT_SYNC_TAG_STRIDE;
            AtomicU32::from_ptr(self.ptr.add(off).cast::<u32>())
        }

        #[inline]
        unsafe fn payload_ptr(&self, slot: usize) -> *mut u32 {
            let off = DRAFT_SYNC_HEADER_BYTES + slot * DRAFT_SYNC_SLOT_BYTES;
            self.ptr.add(off).cast::<u32>()
        }

        pub(super) fn sync_u32(&self, values: &mut [u32]) -> bool {
            if values.len() > DRAFT_SYNC_MAX_WORDS {
                return false;
            }
            let Ok(mut state) = self.state.lock() else {
                return false;
            };
            state.seq = next_nonzero_seq(state.seq);
            let seq = state.seq;
            let slot = (seq & DRAFT_SYNC_RING_MASK) as usize;
            unsafe {
                if self.rank == 0 {
                    let prev = state.prev_seq[slot];
                    if prev != 0 {
                        for peer in 1..self.world {
                            wait_u32_eq(self.ack_ref(slot, peer), prev);
                        }
                    }
                    std::ptr::copy_nonoverlapping(
                        values.as_ptr(),
                        self.payload_ptr(slot),
                        values.len(),
                    );
                    self.tx_seq_ref(slot).store(seq, Ordering::Release);
                    state.prev_seq[slot] = seq;
                } else {
                    wait_u32_eq(self.tx_seq_ref(slot), seq);
                    std::ptr::copy_nonoverlapping(
                        self.payload_ptr(slot),
                        values.as_mut_ptr(),
                        values.len(),
                    );
                    self.ack_ref(slot, self.rank).store(seq, Ordering::Release);
                }
            }
            true
        }
    }
}

#[cfg(feature = "v100")]
pub(super) struct LoadedDrafter {
    pub(super) drafter: Drafter,
    pub(super) embedding: DrafterEmbedding,
    pub(super) exec: DrafterExec,
    pub(super) draft_sync_comm: Option<std::sync::Arc<mistralrs_quant::Comm>>,
    #[cfg(unix)]
    pub(super) draft_sync_shm: Option<draft_sync_shm::DraftSyncShm>,
}

#[cfg(feature = "v100")]
#[derive(Default)]
pub(super) struct SpecCudaState {
    pub(super) verify_graphs: Glm5NextVerifyGraphs,
    pub(super) drafter_state: Option<DrafterState>,
}

#[derive(Default)]
pub(super) struct Glm5NextSpecState {
    #[cfg(feature = "v100")]
    cuda: std::sync::Mutex<SpecCudaState>,
    drafts: Vec<u32>,
    sparse: Option<SparseDraftProposal>,
    pub(super) tree: Option<SpecTreePlan>,
    pld: PldState,
}

#[cfg(feature = "v100")]
impl Glm5NextSpecState {
    pub(super) fn cuda_mut(&mut self) -> Result<&mut SpecCudaState> {
        self.cuda
            .get_mut()
            .map_err(|_| anyhow::anyhow!("the GLM-5.3 speculative state lock is poisoned"))
    }
}

impl SpecDrafts for Glm5NextSpecState {
    fn drafts(&self) -> &[u32] {
        &self.drafts
    }

    fn set_drafts(&mut self, drafts: Vec<u32>) {
        if drafts.is_empty() {
            self.pld.cancel_pending();
        }
        self.drafts = drafts;
        self.sparse = None;
        self.tree = None;
    }

    fn sparse_proposal(&self) -> Option<&SparseDraftProposal> {
        self.sparse.as_ref()
    }

    fn set_sampled_drafts(&mut self, drafts: Vec<u32>, sparse: Option<SparseDraftProposal>) {
        if drafts.is_empty() {
            self.pld.cancel_pending();
            self.drafts.clear();
            self.sparse = None;
            self.tree = None;
            return;
        }
        let sparse = sparse.and_then(|mut sp| {
            let keep = sp.drafts.min(drafts.len());
            if keep == 0 || sp.width == 0 {
                return None;
            }
            sp.token_ids.truncate(keep * sp.width);
            sp.probs.truncate(keep * sp.width);
            sp.drafts = keep;
            Some(sp)
        });
        self.drafts = drafts;
        self.sparse = sparse;
        self.tree = None;
    }

    fn tree(&self) -> Option<&SpecTreePlan> {
        self.tree.as_ref()
    }

    fn set_tree(&mut self, tree: Option<SpecTreePlan>) {
        self.drafts = tree
            .as_ref()
            .map_or_else(Vec::new, |plan| plan.primary.clone());
        self.sparse = None;
        self.tree = tree;
    }
}

pub(super) struct Glm5NextStageModel {
    pub(super) model: Glm5NextModel,
    pld_mode: PldMode,
    #[cfg(feature = "v100")]
    pub(super) drafter_enabled: bool,
    #[cfg(feature = "v100")]
    pub(super) dflash_enabled: bool,
    #[cfg(feature = "v100")]
    staged: bool,
    #[cfg(feature = "v100")]
    front_taps: usize,
    #[cfg(feature = "v100")]
    pub(super) tap_layers: Vec<usize>,
    #[cfg(feature = "v100")]
    pub(super) draft: Option<LoadedDrafter>,
}

impl Glm5NextStageModel {
    pub fn plain(model: Glm5NextModel) -> Self {
        Self {
            model,
            pld_mode: PldMode::Auto,
            #[cfg(feature = "v100")]
            drafter_enabled: false,
            #[cfg(feature = "v100")]
            dflash_enabled: false,
            #[cfg(feature = "v100")]
            staged: false,
            #[cfg(feature = "v100")]
            front_taps: 0,
            #[cfg(feature = "v100")]
            tap_layers: Vec::new(),
            #[cfg(feature = "v100")]
            draft: None,
        }
    }

    pub fn with_pld_mode(mut self, pld_mode: PldMode) -> Self {
        self.pld_mode = pld_mode;
        self
    }

    #[cfg(feature = "v100")]
    pub fn with_standalone_pld(model: Glm5NextModel, staged: bool) -> Result<Self> {
        ensure!(
            model.device().is_cuda(),
            "GLM-5.3 standalone PLD speculative decoding requires a CUDA device"
        );
        Ok(Self {
            model,
            pld_mode: PldMode::On,
            drafter_enabled: true,
            dflash_enabled: false,
            staged,
            front_taps: 0,
            tap_layers: Vec::new(),
            draft: None,
        })
    }

    #[cfg(feature = "v100")]
    fn pld_enabled(&self) -> bool {
        // Keep pld=auto off when DFlash2 is loaded so B=1 stays on the drafter CUDA Graph.
        self.pld_mode.effective() == PldMode::On
    }

    pub fn inner(&self) -> &Glm5NextModel {
        &self.model
    }

    fn is_staged(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.staged || !(self.model.stage_spec().embed && self.model.stage_spec().head)
        }
        #[cfg(not(feature = "v100"))]
        {
            !(self.model.stage_spec().embed && self.model.stage_spec().head)
        }
    }

    #[cfg(feature = "v100")]
    pub fn front_taps(&self) -> usize {
        self.front_taps
    }

    #[cfg(feature = "v100")]
    pub fn drafter_stats(&self) -> Option<(usize, usize, bool)> {
        self.draft.as_ref().map(|d| {
            (
                d.drafter.weight_bytes(),
                d.drafter.tp_world_size(),
                d.drafter.is_w8(),
            )
        })
    }

    #[cfg(feature = "v100")]
    pub fn with_drafter(
        model: Glm5NextModel,
        target_dir: &Path,
        drafter_dir: &Path,
        exec: Glm5NextDrafterExec,
        staged: bool,
    ) -> Result<Self> {
        Self::with_drafter_comm(model, target_dir, drafter_dir, exec, staged, None)
    }

    #[cfg(feature = "v100")]
    pub fn with_drafter_comm(
        model: Glm5NextModel,
        target_dir: &Path,
        drafter_dir: &Path,
        exec: Glm5NextDrafterExec,
        staged: bool,
        comm: Option<&std::sync::Arc<mistralrs_quant::Comm>>,
    ) -> Result<Self> {
        let device = model.device().clone();
        ensure!(
            device.is_cuda(),
            "GLM-5.3 DFlash2 speculative decoding requires a CUDA device"
        );
        let spec = model.stage_spec().clone();
        let tap_layers = model.tap_layers();
        let front_taps = if staged {
            if spec.embed && !spec.head {
                let front = first_stage_taps_for_split(spec.layers.end);
                ensure!(
                    tap_layers == TAP_LAYERS[..front],
                    "GLM-5.3 speculative first stage must own tap layers {:?}, got {tap_layers:?}",
                    &TAP_LAYERS[..front]
                );
                front
            } else if !spec.embed && spec.head {
                let front = first_stage_taps_for_split(spec.layers.start);
                ensure!(
                    tap_layers == TAP_LAYERS[front..],
                    "GLM-5.3 speculative head stage must own tap layers {:?}, got {tap_layers:?}",
                    &TAP_LAYERS[front..]
                );
                front
            } else {
                bail!("GLM-5.3 speculative pipeline supports 2 stages (embed -> head)");
            }
        } else {
            ensure!(
                tap_layers == TAP_LAYERS,
                "GLM-5.3 single-stage speculative model must own all tap layers {:?}, got {tap_layers:?}",
                TAP_LAYERS
            );
            TAP_LAYERS.len()
        };
        let draft = if spec.head {
            let use_island_drafter = comm.is_some_and(|c| c.world_size() == 8)
                && crate::models::glm5_next::tuning::drafter_island_tp4_enabled()
                && model.island_comm().is_some();
            let drafter_comm = if use_island_drafter {
                model.island_comm()
            } else {
                comm
            };
            let draft_sync_comm = use_island_drafter.then(|| comm.cloned()).flatten();
            let drafter = Drafter::load_with_comm(
                drafter_dir,
                &device,
                DrafterPrecision::F16Scaled,
                drafter_comm,
            )?;
            let embedding = DrafterEmbedding::load(target_dir, &device)?;
            let default_exec = match exec {
                Glm5NextDrafterExec::Eager => DrafterExec::Eager,
                Glm5NextDrafterExec::Graph => DrafterExec::Graph,
            };
            let exec = match std::env::var(DRAFTER_EXEC_ENV) {
                Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                    "graph" | "1" | "true" | "on" => DrafterExec::Graph,
                    "eager" | "0" | "false" | "off" => DrafterExec::Eager,
                    _ => default_exec,
                },
                Err(_) => default_exec,
            };
            #[cfg(unix)]
            let draft_sync_shm = match draft_sync_comm.as_ref() {
                Some(sync_comm) => draft_sync_shm::DraftSyncShm::init(sync_comm, &device)?,
                None => None,
            };
            Some(LoadedDrafter {
                drafter,
                embedding,
                exec,
                draft_sync_comm,
                #[cfg(unix)]
                draft_sync_shm,
            })
        } else {
            None
        };
        Ok(Self {
            model,
            pld_mode: PldMode::Auto,
            drafter_enabled: true,
            dflash_enabled: true,
            staged,
            front_taps,
            tap_layers,
            draft,
        })
    }

    #[cfg(feature = "v100")]
    pub(super) fn ensure_drafter_state<'a>(
        loaded: &LoadedDrafter,
        cuda: &'a mut SpecCudaState,
        expected_pos: usize,
    ) -> Result<&'a mut DrafterState> {
        if cuda.drafter_state.is_none() {
            cuda.drafter_state = Some(loaded.drafter.new_state_exec(loaded.exec)?);
        }
        let state = cuda
            .drafter_state
            .as_mut()
            .expect("drafter state was just initialized");
        if state.filled() > 0 && state.next_pos() != expected_pos {
            state.reset();
        }
        Ok(state)
    }

    #[cfg(feature = "v100")]
    pub(super) fn sync_u32_across_islands(&self, values: &mut [u32]) -> Result<()> {
        let Some(loaded) = self.draft.as_ref() else {
            return Ok(());
        };
        let Some(sync_comm) = loaded.draft_sync_comm.as_ref() else {
            return Ok(());
        };
        if values.is_empty() {
            return Ok(());
        }
        #[cfg(unix)]
        if let Some(shm) = loaded.draft_sync_shm.as_ref() {
            if shm.sync_u32(values) {
                return Ok(());
            }
        }
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values.iter() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let synced = sync_comm.broadcast_bytes_from_rank0(self.model.device(), &bytes)?;
        for (dst, chunk) in values.iter_mut().zip(synced.chunks_exact(4)) {
            *dst = u32::from_le_bytes(chunk.try_into().expect("u32 bytes"));
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    pub(super) fn sync_sampled_across_islands(
        &self,
        drafts: &mut [u32],
        sparse: &mut SparseDraftProposal,
    ) -> Result<()> {
        if self
            .draft
            .as_ref()
            .and_then(|d| d.draft_sync_comm.as_ref())
            .is_none()
        {
            return Ok(());
        }
        let n_d = drafts.len();
        let n_t = sparse.token_ids.len();
        let n_p = sparse.probs.len();
        let mut words = Vec::with_capacity(n_d + n_t + n_p);
        words.extend_from_slice(drafts);
        words.extend_from_slice(&sparse.token_ids);
        words.extend(sparse.probs.iter().map(|p| p.to_bits()));
        self.sync_u32_across_islands(&mut words)?;
        drafts.copy_from_slice(&words[..n_d]);
        sparse.token_ids.copy_from_slice(&words[n_d..n_d + n_t]);
        for (dst, &bits) in sparse.probs.iter_mut().zip(&words[n_d + n_t..]) {
            *dst = f32::from_bits(bits);
        }
        Ok(())
    }
}

impl PassModel for Glm5NextStageModel {
    type Cache = Glm5NextCache;
    type PrefixCache = Glm5PrefixCache;
    type SpecState = Glm5NextSpecState;

    fn spec(&self) -> &Glm5NextStageSpec {
        self.model.stage_spec()
    }

    fn device(&self) -> &Device {
        self.model.device()
    }

    fn ids_device(&self, prompt: bool, rows: usize) -> Device {
        self.model.token_device(PassKind::of_prompt(prompt), rows)
    }

    fn vocab_size(&self) -> usize {
        self.model.config().vocab_size
    }

    fn stream_shape(&self) -> (usize, usize) {
        let cfg = self.model.config();
        (cfg.mhc_expansion_rate, cfg.hidden_size)
    }

    fn new_cache(&self, capacity: usize, kv: Glm5NextKvFormat) -> Result<Glm5NextCache> {
        #[allow(unused_mut)]
        let mut cache = self.model.new_stage_cache(capacity, kv)?;
        #[cfg(feature = "v100")]
        if self.drafter_enabled {
            let mode = match crate::models::glm5_next::tuning::glm5_next_tuning().kda_state {
                crate::models::glm5_next::tuning::KdaStateCodec::Leapquant => {
                    KdaVerifyMode::LeapQuant
                }
                crate::models::glm5_next::tuning::KdaStateCodec::F32 => KdaVerifyMode::Fused,
            };
            cache.set_kda_verify_mode(mode);
        }
        Ok(cache)
    }

    fn new_spec_state(&self) -> Result<Glm5NextSpecState> {
        #[allow(unused_mut)]
        let mut state = Glm5NextSpecState::default();
        #[cfg(feature = "v100")]
        if self.drafter_enabled {
            let verify_graphs = &mut state.cuda_mut()?.verify_graphs;
            verify_graphs.set_taps(&self.tap_layers);
            verify_graphs.set_head(VerifyHead::Greedy);
        }
        Ok(state)
    }

    fn new_prefix_cache(&self, cfg: &RunnerConfig, init: PrefixInit) -> Glm5PrefixCache {
        let gpu_pool_mib = Some(cfg.gpu_cache_mib.unwrap_or(0));
        Glm5PrefixCache::new(
            self.model.config(),
            &self.model.stage_spec().layers,
            self.model.device().clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib,
                host_ram_mib: cfg.ram_cache_mib,
                min_prefix_tokens: DEFAULT_MIN_PREFIX_TOKENS,
                kv_format: cfg.kv,
                rank: init.rank,
                tp_size: init.tp_size,
                gather: init.gather,
                ..Glm5PrefixCacheConfig::default()
            },
        )
    }

    fn ensure_slot_capacity(&self, cache: &mut Glm5NextCache, capacity: usize) -> Result<()> {
        #[cfg(feature = "v100")]
        {
            return Ok(self.model.ensure_latent_capacity(cache, capacity)?);
        }
        #[cfg(not(feature = "v100"))]
        {
            if capacity > cache.mla_capacity() {
                cache.recycle()?;
                cache.grow(capacity)?;
            }
            Ok(())
        }
    }

    fn ensure_prefix_lookup_capacity(
        &self,
        prefix_cache: &Glm5PrefixCache,
        tokens: &[u32],
        capacity: usize,
        cache: &mut Glm5NextCache,
    ) -> Result<usize> {
        let hit = prefix_cache.ensure_lookup_capacity(tokens, cache, self.device())?;
        self.ensure_slot_capacity(cache, capacity.max(hit))?;
        Ok(hit)
    }

    fn ensure_spec_capacity(&self, spec: &mut Glm5NextSpecState) -> Result<()> {
        #[cfg(feature = "v100")]
        if let Some(loaded) = &self.draft {
            let cuda = spec.cuda_mut()?;
            if cuda.drafter_state.is_none() {
                cuda.drafter_state = Some(loaded.drafter.new_state_exec(loaded.exec)?);
            }
        }
        let _ = spec;
        Ok(())
    }

    fn evict_all_prefix_gpu(&self, prefix_cache: &mut Glm5PrefixCache) -> usize {
        prefix_cache.evict_all_gpu_resident()
    }

    fn pass_cost_bytes(&self, rows: usize) -> usize {
        let cfg = self.model.config();
        let mut total = PassCost::for_tp(cfg, self.model.tp_plan()).bytes(rows);
        if !self.model.stage_spec().embed {
            let incoming =
                (rows * cfg.mhc_expansion_rate * cfg.hidden_size * STREAM_DTYPE.size_in_bytes())
                    as u64;
            total = total.saturating_add(incoming);
        }
        #[cfg(feature = "v100")]
        {
            if self.dflash_enabled {
                let tap_rows = rows.min(MAX_CONTEXT_ROWS);
                let taps =
                    (tap_rows * TAP_LAYERS.len() * cfg.hidden_size * HEAD_DTYPE.size_in_bytes())
                        as u64;
                total = total.saturating_add(taps);
            }
            if self.device().is_cuda() {
                total = total.saturating_add(STAGE_PASS_CUSHION_BYTES);
            }
        }
        usize::try_from(total).unwrap_or(usize::MAX)
    }

    fn lookup_prefix(
        &self,
        prefix_cache: &mut Glm5PrefixCache,
        tokens: &[u32],
        capacity: usize,
        cache: &mut Glm5NextCache,
    ) -> Result<PrefixMatch> {
        Ok(prefix_cache.lookup(tokens, capacity, cache)?)
    }

    fn save_checkpoint(
        &self,
        prefix_cache: &mut Glm5PrefixCache,
        cache: &Glm5NextCache,
        view: CheckpointView<'_>,
    ) -> Result<()> {
        Ok(prefix_cache.save_checkpoint(
            view.tokens,
            cache,
            view.exact_logits,
            view.has_exact_logits,
        )?)
    }

    fn supports_mid_chunk_kda_checkpoint(&self) -> bool {
        true
    }

    fn prepare_mid_chunk_kda_checkpoint(
        &self,
        prefix_cache: &Glm5PrefixCache,
        cache: &mut Glm5NextCache,
        offset: usize,
    ) {
        cache.prepare_mid_chunk_kda_checkpoint(offset, prefix_cache.kda_ckpt_codec());
    }

    fn save_mid_boundary_checkpoint(
        &self,
        prefix_cache: &mut Glm5PrefixCache,
        cache: &mut Glm5NextCache,
        tokens: &[u32],
    ) -> Result<()> {
        Ok(prefix_cache.save_mid_boundary_checkpoint(tokens, cache)?)
    }

    fn has_prefix_match(&self, prefix_cache: &Glm5PrefixCache, tokens: &[u32]) -> bool {
        prefix_cache.has_prefix_match(tokens)
    }

    fn sync_active_slots(
        &self,
        prefix_cache: &mut Glm5PrefixCache,
        held_tokens: usize,
        slot_count: usize,
    ) -> Result<()> {
        Ok(prefix_cache.set_active_tokens(held_tokens, slot_count)?)
    }

    fn seqlen(cache: &Glm5NextCache) -> usize {
        cache.seqlen
    }

    fn available_pass_bytes(&self) -> Option<usize> {
        <Glm5NextModel as PassModel>::available_pass_bytes(&self.model)
    }

    fn chunk_rows(cache: &Glm5NextCache) -> usize {
        cache.chunk_rows(1)
    }

    fn encode_images(&self, images: &[image::DynamicImage]) -> Result<Tensor> {
        self.model.encode_images(images)
    }

    fn embed_chunk_with_visuals(
        &self,
        ids: &Tensor,
        chunk_start: usize,
        spans: &[(std::ops::Range<usize>, Tensor)],
    ) -> Result<Tensor> {
        Ok(self
            .model
            .embed_chunk_with_visuals(ids, chunk_start, spans)?)
    }

    fn forward(
        &self,
        cache: &mut Glm5NextCache,
        input: Glm5NextStageIn<'_>,
        head: Glm5NextHeadMode,
        graph: bool,
    ) -> Result<Glm5NextStageOut> {
        #[cfg(feature = "v100")]
        if graph {
            return Ok(self.model.forward_stage_graph_head(input, cache, head)?);
        }
        let _ = graph;
        Ok(self.model.forward_stage_head(input, cache, head)?)
    }

    fn advance_prefill(&self, cache: &mut Glm5NextCache, input: Glm5NextStageIn<'_>) -> Result<()> {
        #[cfg(feature = "v100")]
        {
            return Ok(self.model.advance_stage_prefill(input, cache)?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = self.forward(cache, input, Glm5NextHeadMode::Logits, false)?;
            Ok(())
        }
    }

    fn state_ops(&self) -> Option<&dyn StateOps<Glm5NextCache>> {
        Some(&self.model)
    }

    fn on_spec_recycled(&self, spec: &mut Glm5NextSpecState) {
        spec.drafts.clear();
        spec.sparse = None;
        spec.tree = None;
        spec.pld.reset();
        #[cfg(feature = "v100")]
        if let Ok(cuda) = spec.cuda_mut() {
            cuda.verify_graphs.clear();
            cuda.verify_graphs.reset_cooldown();
            if let Some(ds) = cuda.drafter_state.as_mut() {
                ds.reset();
            }
        }
    }

    fn on_spec_grown(&self, spec: &mut Glm5NextSpecState) {
        #[cfg(feature = "v100")]
        if let Ok(cuda) = spec.cuda_mut() {
            cuda.verify_graphs.clear();
            if let Some(ds) = cuda.drafter_state.as_mut() {
                ds.clear_graphs();
            }
        }
        #[cfg(not(feature = "v100"))]
        let _ = spec;
    }

    fn clear_cache_graphs(&self, cache: &mut Glm5NextCache) {
        cache.clear_graphs();
    }

    fn clear_multi_verify_graphs(&self) {
        self.model.clear_multi_verify_graphs();
        #[cfg(feature = "v100")]
        {
            self.model.clear_ragged_decode_graphs();
            crate::models::glm5_next::spec_multi::evict_all_tree_verify_graphs(self.device());
            crate::models::glm5_next::spec_multi::evict_all_batched_drafter_graphs(self.device());
            if let Some(loaded) = &self.draft {
                loaded.drafter.clear_multi_graphs();
            }
        }
    }

    fn reset_graph_capture_cooldown(&self) {
        self.model.reset_graph_capture_cooldown();
    }

    fn forward_ragged(
        &self,
        caches: &mut [&mut Glm5NextCache],
        input: Glm5NextStageIn<'_>,
        head: Glm5NextHeadMode,
        graph: bool,
    ) -> Result<Glm5NextStageOut> {
        if graph {
            Ok(self
                .model
                .forward_stage_ragged_graph_head(input, caches, head)?)
        } else {
            Ok(self.model.forward_stage_ragged_head(input, caches, head)?)
        }
    }

    fn has_drafter(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.drafter_enabled
        }
        #[cfg(not(feature = "v100"))]
        {
            false
        }
    }

    fn uses_tapped_handoff(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.drafter_enabled && self.staged
        }
        #[cfg(not(feature = "v100"))]
        {
            false
        }
    }

    fn pack_handoff(
        &self,
        streams: &Tensor,
        taps: Option<&[Tensor]>,
        rows: usize,
    ) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        {
            return pack_rows_with_taps(streams, taps, rows, self.front_taps);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (streams, taps, rows);
            bail!("tapped handoffs need the v100 build")
        }
    }

    fn pack_sliced_handoff(
        &self,
        streams: &Tensor,
        taps: Option<&[Tensor]>,
        rows: usize,
        rank: usize,
        per_rank: usize,
    ) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        {
            return pack_sliced_rows_with_taps(
                streams,
                taps,
                rows,
                self.front_taps,
                rank,
                per_rank,
            );
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (streams, taps, rows, rank, per_rank);
            bail!("tapped handoffs need the v100 build")
        }
    }

    fn unpack_handoff(&self, packed: &Tensor, rows: usize) -> Result<(Tensor, Vec<Tensor>)> {
        #[cfg(feature = "v100")]
        {
            let (streams, hidden) = self.stream_shape();
            return unpack_rows_with_taps(packed, rows, streams, hidden, self.front_taps);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (packed, rows);
            bail!("tapped handoffs need the v100 build")
        }
    }

    fn forward_tapped(
        &self,
        cache: &mut Glm5NextCache,
        input: Glm5NextStageIn<'_>,
        path: TapPath,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        #[cfg(feature = "v100")]
        {
            return Ok(self
                .model
                .forward_stage_taps(input, cache, &self.tap_layers, path)?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (cache, input, path);
            bail!("tapped forwards need the v100 build")
        }
    }

    fn forward_tapped_opts(
        &self,
        cache: &mut Glm5NextCache,
        input: Glm5NextStageIn<'_>,
        path: TapPath,
        head_out: TapHeadOut,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        #[cfg(feature = "v100")]
        {
            return Ok(self.model.forward_stage_taps_opts(
                input,
                cache,
                &self.tap_layers,
                path,
                head_out,
            )?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (cache, input, path, head_out);
            bail!("tapped forwards need the v100 build")
        }
    }

    fn forward_tapped_prefill_tail(
        &self,
        cache: &mut Glm5NextCache,
        input: Glm5NextStageIn<'_>,
        head_out: TapHeadOut,
        tap_tail: Option<usize>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        #[cfg(feature = "v100")]
        {
            return Ok(self.model.forward_stage_taps_tail(
                input,
                cache,
                crate::models::glm5_next::model::TapTailOpts {
                    taps_of: &self.tap_layers,
                    path: TapPath::Prefill,
                    head_out,
                    tap_tail,
                },
            )?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (cache, input, head_out, tap_tail);
            bail!("tapped forwards need the v100 build")
        }
    }

    fn forward_verify(
        &self,
        cache: &mut Glm5NextCache,
        spec: &mut Glm5NextSpecState,
        input: Glm5NextStageIn<'_>,
        graph: bool,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        self.forward_verify_head(cache, spec, input, VerifyHead::Greedy, graph)
    }

    fn forward_verify_head(
        &self,
        cache: &mut Glm5NextCache,
        spec: &mut Glm5NextSpecState,
        input: Glm5NextStageIn<'_>,
        head: VerifyHead,
        graph: bool,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        #[cfg(feature = "v100")]
        {
            let cuda = spec.cuda_mut()?;
            cuda.verify_graphs.set_head(head);
            if graph {
                let out =
                    self.model
                        .forward_stage_verify_graph(input, cache, &mut cuda.verify_graphs)?;
                return Ok((out, cuda.verify_graphs.tap_outputs().to_vec()));
            }
            self.model.sync_verify_past(cache, &cuda.verify_graphs)?;
            let head_out = match cuda.verify_graphs.head() {
                VerifyHead::Greedy => TapHeadOut::Greedy,
                VerifyHead::Logits => TapHeadOut::Logits,
            };
            return Ok(self.model.forward_stage_taps_opts(
                input,
                cache,
                &self.tap_layers,
                TapPath::Verify,
                head_out,
            )?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (cache, spec, input, head, graph);
            bail!("verify forwards need the v100 build")
        }
    }

    fn commit_verified(&self, cache: &mut Glm5NextCache, accepted_rows: usize) -> Result<()> {
        #[cfg(feature = "v100")]
        {
            return Ok(cache.commit_verified(accepted_rows)?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (cache, accepted_rows);
            bail!("verify commit needs the v100 build")
        }
    }

    fn verify_greedy_ids(&self, logits: &Tensor) -> Result<Vec<u32>> {
        #[cfg(feature = "v100")]
        {
            return Ok(greedy_device(logits)?.to_vec1::<u32>()?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = logits;
            bail!("verify greedy ids need the v100 build")
        }
    }

    fn append_drafter_context(
        &self,
        spec: &mut Glm5NextSpecState,
        tap: TapInput<'_>,
    ) -> Result<()> {
        #[cfg(feature = "v100")]
        {
            if self.draft.is_none() && self.spec().head && self.pld_enabled() {
                return Ok(());
            }
            let Some(loaded) = &self.draft else {
                bail!("only the head stage holds the DFlash2 drafter");
            };
            let owned = ensure_contiguous_taps(&tap)?;
            let refs = tap_refs(&tap, &owned);
            let cuda = spec.cuda_mut()?;
            let state = Self::ensure_drafter_state(loaded, cuda, tap.first_pos)?;
            for start in (0..tap.len).step_by(MAX_CONTEXT_ROWS) {
                let len = MAX_CONTEXT_ROWS.min(tap.len - start);
                let part = crate::v100::glm5_drafter::pack_taps_rows(
                    &refs,
                    tap.offset + start,
                    len,
                    None,
                )?;
                loaded
                    .drafter
                    .append_context(state, &part, tap.first_pos + start)?;
            }
            return Ok(());
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (spec, tap);
            bail!("drafter context needs the v100 build")
        }
    }

    fn propose_drafts(
        &self,
        spec: &mut Glm5NextSpecState,
        tap: Option<TapInput<'_>>,
        anchor: u32,
        last_pos: usize,
        max_drafts: usize,
    ) -> Result<Vec<u32>> {
        #[cfg(feature = "v100")]
        {
            let Some(loaded) = &self.draft else {
                bail!("only the head stage holds the DFlash2 drafter");
            };
            let k = max_drafts.clamp(1, DRAFTS);
            let anchor_embed = loaded.embedding.rows(&[anchor])?;
            let mask_embed = loaded.embedding.mask_embed();
            let cuda = spec.cuda_mut()?;
            let mut drafts = match tap {
                Some(tap) => {
                    let owned = ensure_contiguous_taps(&tap)?;
                    let refs = tap_refs(&tap, &owned);
                    let state = Self::ensure_drafter_state(loaded, cuda, tap.first_pos)?;
                    let drafts = loaded.drafter.propose_round_with(
                        state,
                        &refs,
                        tap.offset,
                        tap.len,
                        tap.first_pos,
                        anchor,
                        &anchor_embed,
                        mask_embed,
                        k,
                        |h| Ok(self.model.head_candidates(h)?),
                    )?;
                    ensure!(
                        state.next_pos() == last_pos + 1,
                        "drafter context ends at {}, expected {}",
                        state.next_pos(),
                        last_pos + 1
                    );
                    drafts
                }
                None => {
                    let state = cuda
                        .drafter_state
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("drafter context was not seeded"))?;
                    let hidden =
                        loaded
                            .drafter
                            .block_hidden(state, &anchor_embed, mask_embed, last_pos)?;
                    let cands = self.model.head_candidates(
                        &hidden.narrow(0, 1, k)?.to_dtype(HEAD_DTYPE)?.contiguous()?,
                    )?;
                    loaded.drafter.select_n(&hidden, &cands, anchor, k)?
                }
            };
            ensure!(
                drafts.len() == k,
                "the drafter proposed {} drafts, expected {k}",
                drafts.len()
            );
            self.sync_u32_across_islands(&mut drafts)?;
            return Ok(drafts);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (spec, tap, anchor, last_pos, max_drafts);
            bail!("drafter proposals need the v100 build")
        }
    }

    fn supports_multi_spec(&self) -> bool {
        self.supports_multi_spec_impl()
    }

    fn supports_tree_spec(&self) -> bool {
        self.supports_tree_spec_impl()
    }

    fn supports_tree_spec_slot(&self, cache: &Glm5NextCache) -> bool {
        self.supports_tree_spec_impl()
            && staged_supports_tree_spec(
                self.is_staged(),
                cache.has_cold_tier(),
                cache.has_sharded_kpool(),
                cache.can_stay_hot_for_tree(),
            )
    }

    fn supports_discardable_verify(&self, cache: &Glm5NextCache) -> bool {
        staged_supports_discardable_verify(
            self.is_staged(),
            cache.has_cold_tier(),
            self.model.cache_supports_discardable_verify(cache),
        )
    }

    fn discard_uncommitted_verify(&self, cache: &mut Glm5NextCache) {
        cache.discard_uncommitted_verify();
    }

    fn forward_multi_verify(
        &self,
        slices: &[MultiSlotSlice],
        caches: &mut [&mut Glm5NextCache],
        specs: &mut [&mut Glm5NextSpecState],
        input: Glm5NextStageIn<'_>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        self.forward_multi_verify_head_impl(super::runner::MultiVerifyPass {
            slices,
            caches,
            specs,
            input,
            head: VerifyHead::Greedy,
            graph: false,
        })
    }

    fn forward_multi_verify_head(
        &self,
        pass: super::runner::MultiVerifyPass<'_, '_, '_, Glm5NextCache, Glm5NextSpecState>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        self.forward_multi_verify_head_impl(pass)
    }

    fn commit_multi_verified(
        &self,
        caches: &mut [&mut Glm5NextCache],
        accepted_rows: &[usize],
    ) -> Result<()> {
        Ok(self.model.commit_multi_verified(caches, accepted_rows)?)
    }

    fn propose_multi_drafts(
        &self,
        specs: &mut [&mut Glm5NextSpecState],
        front_taps: &[Tensor],
        own_taps: &[Tensor],
        items: &[MultiProposeItem],
    ) -> Result<Vec<Vec<u32>>> {
        self.propose_multi_drafts_impl(specs, front_taps, own_taps, items)
    }

    fn propose_multi_sampled_drafts(
        &self,
        specs: &mut [&mut Glm5NextSpecState],
        front_taps: &[Tensor],
        own_taps: &[Tensor],
        items: &[MultiSampledProposeItem],
    ) -> Result<Vec<(Vec<u32>, Option<SparseDraftProposal>)>> {
        self.propose_multi_sampled_drafts_impl(specs, front_taps, own_taps, items)
    }

    fn forward_tree_verify(
        &self,
        cache: &mut Glm5NextCache,
        spec: &mut Glm5NextSpecState,
        plan: &SpecTreePlan,
        input: Glm5NextStageIn<'_>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        self.forward_tree_verify_impl(cache, spec, plan, input)
    }

    fn commit_tree_verified(&self, cache: &mut Glm5NextCache, path: &[usize]) -> Result<()> {
        self.commit_tree_verified_impl(cache, path)
    }

    fn propose_tree_drafts(
        &self,
        spec: &mut Glm5NextSpecState,
        tap: Option<TapInput<'_>>,
        path: Option<&[usize]>,
        anchor: u32,
        last_pos: usize,
        max_drafts: usize,
    ) -> Result<SpecTreePlan> {
        self.propose_tree_drafts_impl(spec, tap, path, anchor, last_pos, max_drafts)
    }

    fn record_spec_accepted(&self, spec: &mut Glm5NextSpecState, accepted: usize) {
        spec.pld.record_round_outcome(accepted);
    }

    fn propose_hybrid_drafts(
        &self,
        spec: &mut Glm5NextSpecState,
        req: ProposeRequest<'_>,
    ) -> Result<Vec<u32>> {
        #[cfg(feature = "v100")]
        if self.pld_enabled() {
            let k = req.max_drafts.clamp(1, DRAFTS);
            if let Some(pld_drafts) = spec.pld.propose(PldQuery {
                committed: req.committed,
                anchor: req.anchor,
                max_drafts: k,
                stop_tokens: req.stop_tokens,
                vocab_size: self.vocab_size() as u32,
                pad_to_max: true,
            }) {
                if self.draft.is_some() {
                    if let Some(tap) = req.tap {
                        self.append_drafter_context(spec, tap)?;
                    }
                }
                return Ok(pld_drafts);
            }
            if self.draft.is_none() {
                return Ok(Vec::new());
            }
        }
        self.propose_drafts(spec, req.tap, req.anchor, req.last_pos, req.max_drafts)
    }

    fn propose_sampled_hybrid_drafts(
        &self,
        spec: &mut Glm5NextSpecState,
        req: ProposeRequest<'_>,
        sample: RowSampleSpec,
        draft_uniforms: &[f32],
    ) -> Result<(Vec<u32>, Option<SparseDraftProposal>)> {
        let Some(draft_spec) = sample.to_draft_spec() else {
            return Ok((self.propose_hybrid_drafts(spec, req)?, None));
        };
        #[cfg(feature = "v100")]
        {
            if self.pld_enabled() {
                let k = req.max_drafts.clamp(1, DRAFTS);
                if let Some(pld_drafts) = spec.pld.propose(PldQuery {
                    committed: req.committed,
                    anchor: req.anchor,
                    max_drafts: k,
                    stop_tokens: req.stop_tokens,
                    vocab_size: self.vocab_size() as u32,
                    pad_to_max: true,
                }) {
                    if self.draft.is_some() {
                        if let Some(tap) = req.tap {
                            self.append_drafter_context(spec, tap)?;
                        }
                    }
                    return Ok((pld_drafts, None));
                }
                if self.draft.is_none() {
                    return Ok((Vec::new(), None));
                }
            }
            let Some(loaded) = &self.draft else {
                bail!("only the head stage holds the DFlash2 drafter");
            };
            let k = req.max_drafts.clamp(1, DRAFTS);
            let anchor_embed = loaded.embedding.rows(&[req.anchor])?;
            let mask_embed = loaded.embedding.mask_embed();
            let cuda = spec.cuda_mut()?;
            let sampled = match req.tap {
                Some(tap) => {
                    let owned = ensure_contiguous_taps(&tap)?;
                    let refs = tap_refs(&tap, &owned);
                    let state = Self::ensure_drafter_state(loaded, cuda, tap.first_pos)?;
                    let sampled = loaded.drafter.propose_sampled_round_with(
                        state,
                        SampledProposeArgs {
                            tap_tensors: &refs,
                            tap_offset: tap.offset,
                            tap_len: tap.len,
                            first_pos: tap.first_pos,
                            anchor: req.anchor,
                            anchor_embed: &anchor_embed,
                            mask_embed,
                            count: k,
                            spec: draft_spec,
                            uniforms: draft_uniforms,
                        },
                        |h| Ok(self.model.head_candidates(h)?),
                    )?;
                    ensure!(
                        state.next_pos() == req.last_pos + 1,
                        "drafter context ends at {}, expected {}",
                        state.next_pos(),
                        req.last_pos + 1
                    );
                    sampled
                }
                None => {
                    let state = cuda
                        .drafter_state
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("drafter context was not seeded"))?;
                    let hidden = loaded.drafter.block_hidden(
                        state,
                        &anchor_embed,
                        mask_embed,
                        req.last_pos,
                    )?;
                    let cands = self.model.head_candidates(
                        &hidden.narrow(0, 1, k)?.to_dtype(HEAD_DTYPE)?.contiguous()?,
                    )?;
                    loaded.drafter.select_sampled_n(SelectSampledArgs {
                        hidden: &hidden,
                        cands: &cands,
                        anchor: req.anchor,
                        count: k,
                        spec: draft_spec,
                        uniforms: draft_uniforms,
                    })?
                }
            };
            ensure!(
                sampled.drafts.len() == k && sampled.width == CANDIDATES,
                "the drafter proposed {} sampled drafts (width {}), expected {k} (width {CANDIDATES})",
                sampled.drafts.len(),
                sampled.width
            );
            let mut drafts = sampled.drafts;
            let mut sparse = SparseDraftProposal {
                token_ids: sampled.cand_ids,
                probs: sampled.cand_probs,
                drafts: k,
                width: sampled.width,
            };
            self.sync_sampled_across_islands(&mut drafts, &mut sparse)?;
            return Ok((drafts, Some(sparse)));
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (draft_spec, draft_uniforms);
            Ok((self.propose_hybrid_drafts(spec, req)?, None))
        }
    }
}

pub(crate) fn staged_supports_tree_spec(
    staged: bool,
    has_cold_tier: bool,
    has_sharded_kpool: bool,
    can_stay_hot_for_tree: bool,
) -> bool {
    // PP2 stages have unequal MLA counts and can evict cold blocks on different steps.
    if staged {
        !has_cold_tier && !has_sharded_kpool
    } else {
        can_stay_hot_for_tree
    }
}

pub(crate) fn staged_supports_discardable_verify(
    staged: bool,
    has_cold_tier: bool,
    cache_discardable: bool,
) -> bool {
    // PP2 cross-stage prefetch cannot depend on per-stage dynamic cold eviction state.
    if staged && has_cold_tier {
        return false;
    }
    cache_discardable
}

#[cfg(all(test, feature = "v100"))]
mod tests {
    use std::{
        collections::HashMap,
        num::NonZeroUsize,
        path::Path,
        sync::{Arc, Condvar, Mutex},
    };

    use candle_core::{DType, Device, Shape, Tensor};
    use candle_nn::{var_builder::SimpleBackend, Init};
    use mistralrs_quant::{
        safetensors::MmapedSafetensors, Comm, Id, ShardedSafeTensors, TensorShapes,
    };

    use super::*;
    use crate::{
        models::glm5_next::{
            config::{Glm5NextConfig, Glm5NextLayerType},
            drafter::DRAFTS,
            hf_weights::{
                Glm5NextHfBackend, Glm5NextHfCheckpoint, HF_INDEX_FILE, HF_LAYERS_PREFIX,
            },
            layer::Glm5NextRoutedExperts,
            spec_e2e::e2e_handoff_spec,
        },
        pipeline::glm5_next_hf::{
            inputs::StepRow,
            options::{Glm5NextDecode, Glm5NextHandoff, Glm5NextHead, Glm5NextMicrobatches},
            plan::handoff_spec,
            runner::{ChunkOutcome, ChunkRequest, Glm5NextRunner, RunnerConfig, StepOutput},
        },
        pipeline_parallel::{
            LoopbackLink, PipelineSchedule, RowOutcome, StageLink, StageRuntime, StageTicket,
        },
        sampler::Logprobs,
    };

    const HF_TARGET_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
    const HF_DRAFTER_DIR: &str = "/models/GLM-5.3-Flash-DFlash2-6cc6c481";
    const SOURCE_EXT: &str = "source.json";
    const VERIFIED_TAG: &str = "\"full_file_sha256_verified\": true";
    const DENSE_LIMIT: usize = 44;
    const STAGE_SPLIT: usize = 23;
    const MAPPED_LAYERS: [usize; 5] = [0, 1, 2, 3, 44];

    #[derive(Clone)]
    struct RemapBackend {
        inner: Arc<Glm5NextHfBackend>,
        cfg: Glm5NextConfig,
    }

    impl RemapBackend {
        fn map_name(&self, name: &str) -> String {
            let Some(rest) = name.strip_prefix("model.layers.") else {
                return name.to_string();
            };
            let Some((idx_str, suffix)) = rest.split_once('.') else {
                return name.to_string();
            };
            let Ok(layer) = idx_str.parse::<usize>() else {
                return name.to_string();
            };
            if self.cfg.is_moe_layer(layer) {
                return format!("model.layers.44.{suffix}");
            }
            if suffix.starts_with("mlp.") {
                return format!("model.layers.0.{suffix}");
            }
            let src = match self.cfg.layer_types[layer] {
                Glm5NextLayerType::LinearAttention => layer % 3,
                Glm5NextLayerType::MlaAttention => 3,
            };
            format!("model.layers.{src}.{suffix}")
        }
    }

    impl SimpleBackend for RemapBackend {
        fn get(
            &self,
            s: Shape,
            name: &str,
            init: Init,
            dtype: DType,
            dev: &Device,
        ) -> candle_core::Result<Tensor> {
            self.inner.get(s, &self.map_name(name), init, dtype, dev)
        }

        fn get_unchecked(
            &self,
            name: &str,
            dtype: DType,
            dev: &Device,
        ) -> candle_core::Result<Tensor> {
            self.inner.get_unchecked(&self.map_name(name), dtype, dev)
        }

        fn contains_tensor(&self, name: &str) -> bool {
            self.inner.contains_tensor(&self.map_name(name))
        }
    }

    impl TensorShapes for RemapBackend {
        fn tensor_shapes(&self) -> HashMap<String, Vec<usize>> {
            let base = self.inner.tensor_shapes();
            let mut out = base.clone();
            for layer in 0..self.cfg.num_hidden_layers {
                if MAPPED_LAYERS.contains(&layer) {
                    continue;
                }
                let attn_src = match self.cfg.layer_types[layer] {
                    Glm5NextLayerType::LinearAttention => layer % 3,
                    Glm5NextLayerType::MlaAttention => 3,
                };
                let attn_prefix = format!("model.layers.{attn_src}.");
                for (k, v) in &base {
                    if let Some(suffix) = k.strip_prefix(&attn_prefix) {
                        if !suffix.starts_with("mlp.") {
                            out.insert(format!("model.layers.{layer}.{suffix}"), v.clone());
                        }
                    }
                    if let Some(suffix) = k.strip_prefix("model.layers.0.mlp.") {
                        out.insert(format!("model.layers.{layer}.mlp.{suffix}"), v.clone());
                    }
                }
            }
            out
        }
    }

    struct CrossGpuLink {
        hidden: Arc<(
            Mutex<std::collections::VecDeque<(StageTicket, Vec<Tensor>)>>,
            Condvar,
        )>,
        token_link: Arc<dyn StageLink>,
    }

    impl CrossGpuLink {
        fn pair() -> (Arc<dyn StageLink>, Arc<dyn StageLink>) {
            let (t0, t1) = LoopbackLink::pair();
            let hidden = Arc::new((
                Mutex::new(std::collections::VecDeque::new()),
                Condvar::new(),
            ));
            (
                Arc::new(Self {
                    hidden: Arc::clone(&hidden),
                    token_link: t0,
                }),
                Arc::new(Self {
                    hidden,
                    token_link: t1,
                }),
            )
        }
    }

    impl StageLink for CrossGpuLink {
        fn send_hidden(
            &self,
            ticket: StageTicket,
            _rows: usize,
            fields: &[&Tensor],
        ) -> candle_core::Result<()> {
            let host: Vec<Tensor> = fields
                .iter()
                .map(|t| t.to_device(&Device::Cpu))
                .collect::<candle_core::Result<_>>()?;
            let (q, cv) = &*self.hidden;
            q.lock().unwrap().push_back((ticket, host));
            cv.notify_all();
            Ok(())
        }

        fn recv_hidden(
            &self,
            ticket: StageTicket,
            _rows: usize,
            device: &Device,
        ) -> candle_core::Result<Vec<Tensor>> {
            let (q, cv) = &*self.hidden;
            let mut guard = q.lock().unwrap();
            let host = loop {
                if let Some((sent, tensors)) = guard.pop_front() {
                    assert_eq!(sent, ticket);
                    break tensors;
                }
                guard = cv.wait(guard).unwrap();
            };
            drop(guard);
            host.into_iter().map(|t| t.to_device(device)).collect()
        }

        fn check_hidden(&self, _ticket: StageTicket, _device: &Device) -> candle_core::Result<()> {
            Ok(())
        }

        fn publish_tokens(
            &self,
            record: &crate::pipeline_parallel::TokenRecord,
        ) -> candle_core::Result<()> {
            self.token_link.publish_tokens(record)
        }

        fn receive_tokens(
            &self,
            sample: u64,
            rows: usize,
        ) -> candle_core::Result<crate::pipeline_parallel::TokenRecord> {
            self.token_link.receive_tokens(sample, rows)
        }
    }

    fn settle_step(
        runner: &Glm5NextRunner<Glm5NextStageModel>,
        out: StepOutput,
        rows: usize,
        tail: bool,
    ) -> Vec<u32> {
        if let StepOutput::ExchangedTokens(tokens) = out {
            return tokens;
        }
        let runtime = runner.stage().unwrap();
        let outcomes = if tail {
            let StepOutput::Tokens(tokens) = out else {
                panic!("expected greedy tokens on tail stage");
            };
            runtime
                .exchange_outcomes(rows, || {
                    tokens
                        .iter()
                        .map(|&token| {
                            RowOutcome::Sampled(Logprobs {
                                token,
                                logprob: 0.0,
                                bytes: None,
                                top_logprobs: None,
                            })
                        })
                        .collect()
                })
                .unwrap()
        } else {
            runtime.exchange_outcomes(rows, Vec::new).unwrap()
        };
        outcomes
            .into_iter()
            .map(|o| match o {
                RowOutcome::Sampled(lp) => lp.token,
                RowOutcome::Failed(e) => panic!("{e}"),
            })
            .collect()
    }

    #[test]
    #[ignore = "loads GLM-5.3 shard slice + real DFlash2 drafter across two V100 GPUs"]
    fn hf_glm53_dflash2_staged_runner_speculative_and_batched_decode() -> Result<()> {
        std::env::set_var("MISTRALRS_NO_NCCL", "1");
        let _ = crate::initialize_logging();
        mistralrs_quant::v100_set_enabled(true);
        let target_dir = Path::new(HF_TARGET_DIR);
        let drafter_dir = Path::new(HF_DRAFTER_DIR);
        if !target_dir.join(HF_INDEX_FILE).exists() || !drafter_dir.join("config.json").exists() {
            return Ok(());
        }
        let ckpt = Glm5NextHfCheckpoint::open(target_dir)?;
        let hf = ckpt.config()?;
        let prefixes_owned: Vec<String> = MAPPED_LAYERS
            .iter()
            .map(|l| format!("{HF_LAYERS_PREFIX}{l}."))
            .collect();
        let top = [
            "model.language_model.embed_tokens.",
            "model.language_model.norm.",
            "lm_head.",
        ];
        let prefixes: Vec<&str> = prefixes_owned
            .iter()
            .map(String::as_str)
            .chain(top)
            .collect();
        let files = ckpt.files_with_prefixes(&prefixes);
        if files.iter().any(|f| {
            !std::fs::read_to_string(f.with_extension(SOURCE_EXT))
                .is_ok_and(|s| s.contains(VERIFIED_TAG))
        }) {
            return Ok(());
        }

        let mut cfg = hf.model.clone();
        cfg.first_k_dense_replace = DENSE_LIMIT;
        let experts =
            Glm5NextRoutedExperts::ModelOptNvfp4(hf.quantization.clone().expect("ModelOpt"));
        let st = unsafe { MmapedSafetensors::multi(&files)? };
        let base_backend = Arc::new(Glm5NextHfBackend::new(st, &cfg)?);
        let remap = RemapBackend {
            inner: base_backend,
            cfg: cfg.clone(),
        };

        let spec0 = Glm5NextStageSpec {
            layers: 0..STAGE_SPLIT,
            embed: true,
            head: false,
        };
        let spec1 = Glm5NextStageSpec {
            layers: STAGE_SPLIT..cfg.num_hidden_layers,
            embed: false,
            head: true,
        };

        let base_prompt: [u32; 24] = [
            9707, 11, 1879, 3837, 13, 576, 1294, 315, 4211, 882, 1943, 712, 331, 908, 1455, 2049,
            617, 4412, 89, 512, 3001, 774, 1620, 42,
        ];
        let prompt: Vec<u32> = base_prompt
            .iter()
            .copied()
            .cycle()
            .take(DEFAULT_MIN_PREFIX_TOKENS + 8)
            .collect();
        let stream_elems = cfg.mhc_expansion_rate * cfg.hidden_size;
        let runner_cfg = RunnerConfig {
            kv: Glm5NextKvFormat::I8G64,
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 16,
            shared_rows: 16,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Graph,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: 16384,
            gpu_cache_mib: Some(256),
            ram_cache_mib: 0,
            serve: crate::pipeline::glm5_next_hf::serve_tuning::Glm5NextServeTuning::default(),
            spec_k: DRAFTS,
        };

        let (ref_l0, ref_l1) = CrossGpuLink::pair();
        let (spec_l0, spec_l1) = CrossGpuLink::pair();
        let barrier = std::sync::Barrier::new(2);
        let num_layers = cfg.num_hidden_layers;

        let run_stage = |ordinal: usize,
                         spec: &Glm5NextStageSpec,
                         ref_link: Arc<dyn StageLink>,
                         spec_link: Arc<dyn StageLink>|
         -> Result<(Vec<u32>, Vec<u32>, Vec<u32>)> {
            let tail = spec.head;
            let dev = Device::new_cuda(ordinal)?;
            dev.as_cuda_device()?
                .cuda_stream()
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
            let vb = ShardedSafeTensors::wrap(remap.clone(), DType::F16, dev.clone());

            let ref_gen = {
                let mut base_m =
                    Glm5NextModel::new_stage(&cfg, vb.clone(), &comm, DType::F16, &experts, spec)?;
                if spec.embed {
                    base_m.move_embedding_to_host()?;
                }
                dev.synchronize()?;
                barrier.wait();
                let plain = Glm5NextStageModel::plain(base_m);
                let mut r = Glm5NextRunner::new(plain, runner_cfg, 0, 1, None);
                let rt = StageRuntime::new(
                    format!("{ordinal}/2:24@plain_ref").parse().unwrap(),
                    num_layers,
                    handoff_spec(stream_elems, DType::F32)?,
                    PipelineSchedule::Lockstep,
                    ref_link,
                    dev.clone(),
                    0,
                )?;
                r.attach_stage(rt)?;
                let mut start = 0;
                let first = loop {
                    let req = ChunkRequest {
                        seq_id: 1,
                        start,
                        tokens: &prompt,
                        capacity: 512,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    };
                    match r.run_chunk(req, true)? {
                        ChunkOutcome::Pending { processed } => start += processed,
                        ChunkOutcome::Done { output, .. } => {
                            break settle_step(&r, output, 1, tail)[0];
                        }
                        ChunkOutcome::Waiting => panic!("unexpected waiting"),
                    }
                };
                let mut gen = vec![first];
                for step in 0..48 {
                    let last = *gen.last().unwrap();
                    let row = StepRow {
                        seq_id: 1,
                        prompt: false,
                        start: prompt.len() + step,
                        tokens: vec![last],
                        capacity: 512,
                        max_new_remaining: 64 - step,
                        stop_tokens: Vec::new(),
                        can_lookahead: true,
                        speculate: true,
                        microbatch_sample: None,
                    };
                    let out = r.run(&[row], true)?;
                    gen.push(settle_step(&r, out, 1, tail)[0]);
                }
                r.release(&[1]);
                gen
            };
            crate::pipeline::cuda_graph::trim_cuda_graph_memory(
                &dev.as_cuda_device()?.cuda_stream(),
            )?;
            dev.synchronize()?;
            barrier.wait();

            let mut spec_m = Glm5NextModel::new_stage(&cfg, vb, &comm, DType::F16, &experts, spec)?;
            if spec.embed {
                spec_m.move_embedding_to_host()?;
            }
            let sm = Glm5NextStageModel::with_drafter(
                spec_m,
                target_dir,
                drafter_dir,
                Glm5NextDrafterExec::Graph,
                true,
            )?;
            dev.synchronize()?;
            barrier.wait();

            let mut r = Glm5NextRunner::new(sm, runner_cfg, 0, 1, None);
            let rt = StageRuntime::new(
                format!("{ordinal}/2:24@spec_e2e_runner").parse().unwrap(),
                num_layers,
                e2e_handoff_spec(stream_elems)?,
                PipelineSchedule::Lockstep,
                spec_link,
                dev,
                0,
            )?;
            r.attach_stage(rt)?;

            let mut start = 0;
            let first = loop {
                let req = ChunkRequest {
                    seq_id: 1,
                    start,
                    tokens: &prompt,
                    capacity: 512,
                    max_new_remaining: 64,
                    stop_tokens: &[],
                    speculate: true,
                };
                match r.run_chunk(req, true)? {
                    ChunkOutcome::Pending { processed } => start += processed,
                    ChunkOutcome::Done { output, .. } => {
                        break settle_step(&r, output, 1, tail)[0];
                    }
                    ChunkOutcome::Waiting => panic!("unexpected waiting"),
                }
            };
            let mut spec_gen1 = vec![first];
            for _ in 0..6 {
                let cur_pos = prompt.len() + spec_gen1.len() - 1;
                let last = *spec_gen1.last().unwrap();
                let row = StepRow {
                    seq_id: 1,
                    prompt: false,
                    start: cur_pos,
                    tokens: vec![last],
                    capacity: 512,
                    max_new_remaining: 64 - spec_gen1.len(),
                    stop_tokens: Vec::new(),
                    can_lookahead: true,
                    speculate: true,
                    microbatch_sample: None,
                };
                let out = r.run(&[row], true)?;
                let emitted = settle_step(&r, out, 1, tail);
                assert!(!emitted.is_empty() && emitted.len() <= DRAFTS + 1);
                spec_gen1.extend(emitted);
            }
            r.release(&[1]);

            let req2 = ChunkRequest {
                seq_id: 2,
                start: 0,
                tokens: &prompt,
                capacity: 512,
                max_new_remaining: 64,
                stop_tokens: &[],
                speculate: true,
            };
            let ChunkOutcome::Done { output, processed } = r.run_chunk(req2, true)? else {
                panic!("expected 0-pass exact prefix-cache hit");
            };
            assert_eq!(processed, prompt.len());
            let mut spec_gen2 = vec![settle_step(&r, output, 1, tail)[0]];
            for _ in 0..3 {
                let cur_pos = prompt.len() + spec_gen2.len() - 1;
                let last = *spec_gen2.last().unwrap();
                let row = StepRow {
                    seq_id: 2,
                    prompt: false,
                    start: cur_pos,
                    tokens: vec![last],
                    capacity: 512,
                    max_new_remaining: 64 - spec_gen2.len(),
                    stop_tokens: Vec::new(),
                    can_lookahead: true,
                    speculate: true,
                    microbatch_sample: None,
                };
                let out = r.run(&[row], true)?;
                spec_gen2.extend(settle_step(&r, out, 1, tail));
            }

            let bg_prompts: [&[u32]; 3] = [&prompt[..7], &prompt[..11], &prompt[..15]];
            let mut bg_pos = [7usize, 11, 15];
            let mut bg_last = [0u32; 3];
            for (i, bp) in bg_prompts.iter().enumerate() {
                let req = ChunkRequest {
                    seq_id: 3 + i,
                    start: 0,
                    tokens: bp,
                    capacity: 512,
                    max_new_remaining: 64,
                    stop_tokens: &[],
                    speculate: true,
                };
                let ChunkOutcome::Done { output, .. } = r.run_chunk(req, true)? else {
                    panic!("short bg prompt fits in one chunk");
                };
                bg_last[i] = settle_step(&r, output, 1, tail)[0];
            }
            for _ in 0..3 {
                let pos2 = prompt.len() + spec_gen2.len() - 1;
                let rows = vec![
                    StepRow {
                        seq_id: 2,
                        prompt: false,
                        start: pos2,
                        tokens: vec![*spec_gen2.last().unwrap()],
                        capacity: 512,
                        max_new_remaining: 64 - spec_gen2.len(),
                        stop_tokens: Vec::new(),
                        can_lookahead: true,
                        speculate: true,
                        microbatch_sample: None,
                    },
                    StepRow {
                        seq_id: 3,
                        prompt: false,
                        start: bg_pos[0],
                        tokens: vec![bg_last[0]],
                        capacity: 512,
                        max_new_remaining: 32,
                        stop_tokens: Vec::new(),
                        can_lookahead: true,
                        speculate: true,
                        microbatch_sample: None,
                    },
                    StepRow {
                        seq_id: 4,
                        prompt: false,
                        start: bg_pos[1],
                        tokens: vec![bg_last[1]],
                        capacity: 512,
                        max_new_remaining: 32,
                        stop_tokens: Vec::new(),
                        can_lookahead: true,
                        speculate: true,
                        microbatch_sample: None,
                    },
                    StepRow {
                        seq_id: 5,
                        prompt: false,
                        start: bg_pos[2],
                        tokens: vec![bg_last[2]],
                        capacity: 512,
                        max_new_remaining: 32,
                        stop_tokens: Vec::new(),
                        can_lookahead: true,
                        speculate: true,
                        microbatch_sample: None,
                    },
                ];
                let out = r.run(&rows, true)?;
                match out {
                    StepOutput::ExchangedMultiTokens(per_seq) => {
                        spec_gen2.extend_from_slice(&per_seq[0]);
                        for i in 0..3 {
                            bg_pos[i] += per_seq[1 + i].len();
                            bg_last[i] = *per_seq[1 + i].last().unwrap();
                        }
                    }
                    other => {
                        let toks = settle_step(&r, other, 4, tail);
                        spec_gen2.push(toks[0]);
                        for i in 0..3 {
                            bg_last[i] = toks[1 + i];
                            bg_pos[i] += 1;
                        }
                    }
                }
            }
            r.release(&[3, 4, 5]);
            for _ in 0..4 {
                let cur_pos = prompt.len() + spec_gen2.len() - 1;
                let last = *spec_gen2.last().unwrap();
                let row = StepRow {
                    seq_id: 2,
                    prompt: false,
                    start: cur_pos,
                    tokens: vec![last],
                    capacity: 512,
                    max_new_remaining: 64 - spec_gen2.len(),
                    stop_tokens: Vec::new(),
                    can_lookahead: true,
                    speculate: true,
                    microbatch_sample: None,
                };
                let out = r.run(&[row], true)?;
                spec_gen2.extend(settle_step(&r, out, 1, tail));
            }
            r.release(&[2]);
            Ok((ref_gen, spec_gen1, spec_gen2))
        };

        let ((ref0, s0_gen1, s0_gen2), (ref1, s1_gen1, s1_gen2)) = std::thread::scope(|s| {
            let h0 = s.spawn(|| run_stage(0, &spec0, ref_l0, spec_l0));
            let h1 = s.spawn(|| run_stage(1, &spec1, ref_l1, spec_l1));
            Ok::<_, anyhow::Error>((h0.join().unwrap()?, h1.join().unwrap()?))
        })?;

        assert_eq!(ref0, ref1);
        assert_eq!(s0_gen1, s1_gen1);
        assert_eq!(s0_gen2, s1_gen2);
        let check1 = s0_gen1.len().min(ref0.len());
        let check2 = s0_gen2.len().min(ref0.len());
        println!(
            "[glm5-dflash2-runner] Phase A emitted {} tokens (6 rounds), Phase B+C emitted {} tokens; ref[..8]={:?}",
            s0_gen1.len(),
            s0_gen2.len(),
            &ref0[..8]
        );
        assert_eq!(
            &s0_gen1[..check1],
            &ref0[..check1],
            "DFlash2 speculative output diverged from plain single-token greedy decode"
        );
        assert_eq!(
            &s0_gen2[..check2],
            &ref0[..check2],
            "Exact prefix-cache + c=1<->c=4 transition output diverged from plain greedy decode"
        );
        Ok(())
    }
}

#[cfg(test)]
mod host_tests {
    use super::{staged_supports_discardable_verify, staged_supports_tree_spec};

    #[test]
    fn pp2_cold_tier_gates_agree_across_stages_under_asymmetric_eviction() {
        // Stage 0 evicted cold blocks while Stage 1 stays hot: both must agree to disable.
        let s0_tree = staged_supports_tree_spec(true, true, false, false);
        let s1_tree = staged_supports_tree_spec(true, true, false, true);
        assert_eq!(s0_tree, s1_tree);
        assert!(!s0_tree);

        let s0_disc = staged_supports_discardable_verify(true, true, false);
        let s1_disc = staged_supports_discardable_verify(true, true, true);
        assert_eq!(s0_disc, s1_disc);
        assert!(!s0_disc);

        // Non-cold-tier PP2 (Profile B) keeps both tree spec and discardable prefetch enabled.
        assert!(staged_supports_tree_spec(true, false, false, true));
        assert!(!staged_supports_tree_spec(true, false, true, true));
        assert!(staged_supports_discardable_verify(true, false, true));

        // Single-stage HTP8 still honors dynamic hot checks when 0 blocks are cold.
        assert!(staged_supports_tree_spec(false, true, false, true));
        assert!(!staged_supports_tree_spec(false, true, false, false));
        assert!(staged_supports_discardable_verify(false, true, true));
        assert!(!staged_supports_discardable_verify(false, true, false));
    }
}
