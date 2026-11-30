#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700
#error "raw expert tile requires SM70"
#endif

namespace dsv41_raw_tile {

constexpr uint32_t kTileRows = 32;
constexpr uint32_t kGateRows = 576;
constexpr uint32_t kDownRows = 1280;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kMaxBatchSlots = 60;
constexpr uint32_t kMaxBankSlots = 384;
constexpr size_t kBankAlignment = 16;
constexpr size_t kSharedLimit = 48 * 1024;

constexpr size_t shared_bytes(uint32_t row_bytes) {
    return kTileRows * (((size_t(row_bytes) + 3) / 4) | 1) * sizeof(uint32_t);
}

constexpr bool supported_shape(uint32_t rows, uint32_t row_bytes) {
    return (rows == kGateRows && (row_bytes == 1120 || row_bytes == 1320 || row_bytes == 1480)) ||
           (rows == kDownRows && (row_bytes == 504 || row_bytes == 594 || row_bytes == 666));
}

struct SlotBatch {
    uint32_t slots[kMaxBatchSlots];
};

template <uint32_t RowBytes>
__global__ __launch_bounds__(kThreads) void transpose_in_place(
    uint8_t* bank, size_t slot_stride_bytes, const __grid_constant__ SlotBatch batch) {
    constexpr uint32_t kWords = (RowBytes + 3) / 4;
    constexpr uint32_t kPitch = kWords | 1;
    constexpr uint32_t kWarps = kThreads / kTileRows;
    static_assert(kTileRows * kPitch * sizeof(uint32_t) <= kSharedLimit);

    extern __shared__ uint32_t tile[];
    const uint32_t lane = threadIdx.x % kTileRows;
    const uint32_t warp = threadIdx.x / kTileRows;
    uint8_t* const data = bank + size_t(batch.slots[blockIdx.y]) * slot_stride_bytes +
                          size_t(blockIdx.x) * kTileRows * RowBytes;

    for (uint32_t row = warp; row < kTileRows; row += kWarps) {
        const uint8_t* const source = data + size_t(row) * RowBytes;
        for (uint32_t word = lane; word < kWords; word += kTileRows) {
            uint32_t value;
            if constexpr (RowBytes % 4 == 0) {
                value = reinterpret_cast<const uint32_t*>(source)[word];
            } else {
                const uint16_t* const halves = reinterpret_cast<const uint16_t*>(source);
                value = halves[2 * word];
                if (word + 1 < kWords) {
                    value |= uint32_t(halves[2 * word + 1]) << 16;
                }
            }
            tile[row * kPitch + word] = value;
        }
    }

    // The source and destination alias, so every row must be staged before any write.
    __syncthreads();

    for (uint32_t word = warp; word < kWords; word += kWarps) {
        const uint32_t value = tile[lane * kPitch + word];
        uint8_t* const dest = data + size_t(word) * 4 * kTileRows + lane;
        dest[0] = uint8_t(value);
        dest[kTileRows] = uint8_t(value >> 8);
        if (RowBytes % 4 == 0 || word + 1 < kWords) {
            dest[2 * kTileRows] = uint8_t(value >> 16);
            dest[3 * kTileRows] = uint8_t(value >> 24);
        }
    }
}

template <uint32_t RowBytes>
inline cudaError_t submit(uint8_t* bank, size_t slot_stride_bytes, dim3 grid,
                          const SlotBatch& batch, cudaStream_t stream) {
    transpose_in_place<RowBytes><<<grid, kThreads, shared_bytes(RowBytes), stream>>>(
        bank, slot_stride_bytes, batch);
    return cudaGetLastError();
}

// Host descriptors contain destination slots; pass stride two for expert/slot pairs.
inline cudaError_t launch(uint8_t* bank, size_t bank_bytes, size_t slot_stride_bytes,
                          uint32_t bank_slots, uint32_t rows, uint32_t row_bytes,
                          const uint32_t* host_slots, uint32_t slot_count,
                          uint32_t slot_word_stride, cudaStream_t stream) {
    const auto bank_address = reinterpret_cast<uintptr_t>(bank);
    if (!supported_shape(rows, row_bytes) || !bank ||
        bank_address % kBankAlignment != 0 || bank_bytes > UINTPTR_MAX - bank_address ||
        slot_stride_bytes % kBankAlignment != 0 || bank_slots == 0 ||
        bank_slots > kMaxBankSlots || slot_count > kMaxBatchSlots ||
        slot_count > bank_slots || (slot_count != 0 && !host_slots) ||
        (slot_word_stride != 1 && slot_word_stride != 2)) {
        return cudaErrorInvalidValue;
    }
    const size_t expert_bytes = size_t(rows) * row_bytes;
    if (bank_bytes < expert_bytes || slot_stride_bytes < expert_bytes ||
        (bank_slots > 1 && slot_stride_bytes > (bank_bytes - expert_bytes) / (bank_slots - 1))) {
        return cudaErrorInvalidValue;
    }
    if (slot_count == 0) {
        return cudaSuccess;
    }

    SlotBatch batch{};
    bool seen[kMaxBankSlots]{};
    for (uint32_t i = 0; i < slot_count; ++i) {
        const uint32_t slot = host_slots[i * slot_word_stride];
        if (slot >= bank_slots || seen[slot]) {
            return cudaErrorInvalidValue;
        }
        batch.slots[i] = slot;
        seen[slot] = true;
    }

    const dim3 grid(rows / kTileRows, slot_count);
    switch (row_bytes) {
    case 1120: return submit<1120>(bank, slot_stride_bytes, grid, batch, stream);
    case 1320: return submit<1320>(bank, slot_stride_bytes, grid, batch, stream);
    case 1480: return submit<1480>(bank, slot_stride_bytes, grid, batch, stream);
    case 504: return submit<504>(bank, slot_stride_bytes, grid, batch, stream);
    case 594: return submit<594>(bank, slot_stride_bytes, grid, batch, stream);
    case 666: return submit<666>(bank, slot_stride_bytes, grid, batch, stream);
    }
    return cudaErrorInvalidValue;
}

}  // namespace dsv41_raw_tile
