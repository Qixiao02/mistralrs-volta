pub const USE_FP8: bool = cfg!(has_fp8);

mod backend;
mod ffi;

pub use backend::{
    concat_and_cache_mla, context_attention_fwd_mla, copy_blocks, fa3_fp8_decode,
    fa3_prepare_decode_metadata, fa3_prepare_paged_metadata, flash_attn_sinks,
    flash_attn_sinks_varlen, flashinfer_decode, flashinfer_mla_decode, gather_kv_cache,
    gather_kv_cache_flashinfer, gather_mla_cache, is_flashinfer_cache, kv_scale_update,
    paged_attention, reshape_and_cache, reshape_and_cache_flashinfer, swap_blocks,
    Fa3DecodeMetadata, Fa3DecodeParams, Fa3DecodeSchedule, Fa3PagedMetadataLayout,
    FlashInferDecodeScratch, FA3_DECODE_MAX_QUERY_LEN, USE_FA3_FP8_PAGED,
};
pub use backend::{
    v100_flash_prefill, v100_flash_prefill_available, v100_flash_prefill_block_sparse,
    v100_flash_prefill_paged, v100_flash_prefill_paged_int8, V100BlockSelect,
    V100PagedFlashPrefill, V100_FLASH_PREFILL_BUILT, V100_FLASH_PREFILL_HEAD_DIMS,
    V100_FLASH_PREFILL_MAX_BATCH_HEADS, V100_FLASH_PREFILL_PAGE_SIZE,
};
pub use backend::{v100_int8_kv_decode, v100_int8_kv_write, V100Int8KvDecode, V100Int8KvWrite};
