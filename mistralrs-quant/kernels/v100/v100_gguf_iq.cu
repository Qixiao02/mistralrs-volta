// SPDX-License-Identifier: MIT AND Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SM70 MMA mapping adapted from v100_gguf_q8.cu; see THIRD_PARTY_NOTICES.md.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cassert>
#include <cstdint>
#include "v100_gguf_iq_tables.cuh"
#include "v100_gguf_dense_mma.cuh"

namespace {
constexpr int kThreads = 128;
constexpr int kWarp = 32;
constexpr int kWarps = kThreads / kWarp;
constexpr int kQ6Block = 256;
constexpr int kQ6Bytes = 210;
constexpr int kKQuantBlock = 256;
constexpr int kQ4KBytes = 144;
constexpr int kQ5KBytes = 176;
constexpr int kIq4NlBlock = 32;
constexpr int kIq4NlBytes = 18;
constexpr int kIq4XsBytes = 136;
constexpr int kIq3XxsBytes = 98;
constexpr int kIq3SBytes = 110;
constexpr int kIq2SBytes = 82;
constexpr int kIq3XxsGrid = 14336;
constexpr int kIq3SGrid = 15360;
constexpr int kIq2SGrid = 6144;
constexpr unsigned kMaxGridY = 65535;
constexpr int kGroupTokens = 8;
constexpr int kSortThreads = 1024;
constexpr int kGemvMaxWarps = 16;
constexpr int kGemvAccumulators = 4;
// Up to this many 32-row tiles a dense GEMV spreads its warps over CTAs and stages its blocks through shared memory;
// past it (vocabulary-sized weights) one CTA per tile keeps every SM busy anyway. A GLU needs two tiles' worth per
// output tile, so 320 reaches 5,120-row gate/up projections (the 27B MLP is 4,352 rows per TP4 rank).
constexpr int kSplitMaxTiles = 320;
// Split workspace in 32-bit words: one arrival counter per tile, then a partial per tile, warp, token and lane.
constexpr int kSplitCounters = kSplitMaxTiles;
constexpr int kSplitParts = kGemvMaxWarps > dense_mma::kMaxParts ? kGemvMaxWarps : dense_mma::kMaxParts;
constexpr int kSplitWords = kSplitCounters + kSplitMaxTiles * kSplitParts * kGroupTokens * kWarp;
constexpr float kRoundGuardRelative = 0x1p-17f;
constexpr float kRoundGuardAbsolute = 0x1p-24f;
constexpr uint16_t kHalfInfinity = 0x7c00;
constexpr float kHalfOverflowNeighbor = 65536.0f;
constexpr float kHalfOverflowMidpoint = 65520.0f;
static __device__ const int8_t kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

struct EncodedBlock {
    const uint8_t* data;
    int stride;
    __device__ __forceinline__ uint8_t operator[](int index) const { return data[index*stride]; }
};
__device__ uint16_t word16(EncodedBlock b, int p) { return uint16_t(b[p]) | (uint16_t(b[p+1]) << 8); }
__device__ uint32_t word32(EncodedBlock b, int p) { return uint32_t(word16(b,p)) | (uint32_t(word16(b,p+2)) << 16); }
__device__ uint32_t signs(uint32_t x) { return x | ((__popc(x) & 1) << 7); }
__device__ float grid(int offset, int index, int width, int lane) { return float(iq_codebooks[offset + index*width + lane]); }

__device__ __forceinline__ float value_at(int type, EncodedBlock b, int p) {
    if (type==14) {
        const int group=p/128,quarter=(p%128)/32,lane=p%32;
        const int low=(b[group*64+lane+(quarter%2)*32] >> (4*(quarter/2))) & 15;
        const int high=(b[128+group*32+lane] >> (2*quarter)) & 3;
        const int code=(low | (high<<4))-32;
        const int scale=int8_t(b[192+group*8+quarter*2+lane/16]);
        return (__half2float(__ushort_as_half(word16(b,208)))*scale)*code;
    }
    const float d = __half2float(__ushort_as_half(word16(b,0)));
    if (type==12 || type==13) {
        const int group=p/32;
        const int scale=group<4 ? b[4+group]&63 : (b[8+group]&15)|((b[group]>>6)<<4);
        const int min=group<4 ? b[8+group]&63 : (b[8+group]>>4)|((b[4+group]>>6)<<4);
        const int data=type==12 ? 16 : 48;
        int code=(b[data+(p/64)*32+p%32] >> (4*((p%64)/32))) & 15;
        if (type==13) code|=((b[16+p%32] >> group)&1)<<4;
        const float scaled=__fmul_rn(__fmul_rn(d,float(scale)),float(code));
        const float offset=__fmul_rn(__half2float(__ushort_as_half(word16(b,2))),float(min));
        return __fsub_rn(scaled,offset);
    }
    const int octet = p/8, lane = p%8, group = p/32;
    float scale, value;
    uint32_t sign;
    switch (type) {
    case 20: return d * kIq4[(b[2+p%16] >> (4*(p/16))) & 15];
    case 23: {
        const int local = ((b[4+group/2] >> (4*(group%2))) & 15) | (((word16(b,2) >> (2*group)) & 3) << 4);
        return (d * (local-32)) * kIq4[(b[8+group*16+p%16] >> (4*((p%32)/16))) & 15];
    }
    case 42: return d * (int((b[2+p/4] >> (2*(p%4))) & 3)-1);
    case 16: {
        const uint32_t meta = word32(b,6+group*8);
        scale = (d*(0.5f+float(meta>>28)))*0.25f;
        value = grid(0,b[2+group*8+octet%4],8,lane);
        sign = signs((meta >> (7*(octet%4))) & 127); break;
    }
    case 17: {
        const uint16_t code = word16(b,2+octet*2);
        const int local = (b[66+group] >> (4*((p%32)/16))) & 15;
        scale = (d*(0.5f+local))*0.25f;
        value = grid(2048,code&511,8,lane); sign = signs(code>>9); break;
    }
    case 22: {
        const int index = b[2+octet] | (((b[66+group] >> (2*(octet%4))) & 3) << 8);
        const int local = (b[74+group] >> (4*((p%32)/16))) & 15;
        scale = (d*(0.5f+local))*0.25f;
        value = grid(6144,index,8,lane); sign = b[34+octet]; break;
    }
    case 18: {
        const uint32_t meta = word32(b,66+group*4);
        scale = (d*(0.5f+float(meta>>28)))*0.5f;
        value = grid(14336,b[2+p/4],4,p%4);
        sign = signs((meta >> (7*(octet%4))) & 127); break;
    }
    case 21: {
        const int index = b[2+p/4] | (((b[66+group] >> ((p/4)%8)) & 1) << 8);
        const int local = (b[106+group/2] >> (4*(group%2))) & 15;
        scale = d*(1+2*local);
        value = grid(15360,index,4,p%4); sign = b[74+octet]; break;
    }
    case 19: {
        const uint16_t high = word16(b,34+group*2);
        const int index = b[2+octet] | (((high >> (3*(octet%4))) & 7) << 8);
        const float scale = d*(2*((high>>12)&7)+1);
        const float delta = high&0x8000 ? -0.125f : 0.125f;
        return scale*(float(int8_t(iq_codebooks[17408+index*8+lane]))+delta);
    }
    case 29: {
        const uint16_t a=word16(b,48), c=word16(b,50), e=word16(b,52), f=word16(b,54);
        const float base=__half2float(__ushort_as_half((a>>12)|((c>>8)&0xf0)|((e>>4)&0xf00)|(f&0xf000)));
        const int local=(word16(b,48+(p/64)*2) >> (3*((p/16)%4))) & 7;
        const int high=b[32+octet/2] >> (4*(octet%2));
        const int index=b[octet] | ((high&7)<<8);
        const float delta=high&8 ? -0.125f : 0.125f;
        return (base*(2*local+1))*(float(int8_t(iq_codebooks[17408+index*8+lane]))+delta);
    }
    default: return 0.0f;
    }
    const float decoded=scale*value;
    return sign & (1U<<lane) ? -decoded : decoded;
}
}

struct GgufIqArgs {
    const uint8_t* weight;
    const half* input;
    const uint32_t* ids;
    void* output;
    float* scratch;
    // kSplitWords zero-initialized words the split dense GEMV leaves zeroed again; null when there is none.
    uint32_t* split;
    uint64_t row_bytes;
    int type, n, k, column_offset, experts, tokens, topk, input_slots, f32_output, tiled, splits;
};

namespace {
__device__ __forceinline__ half operand(const GgufIqArgs& a, uint64_t row, int col) {
    const int block=a.type==20 ? 32 : a.type==42 ? 64 : 256;
    const int size=a.type==12 ? 144 : a.type==13 ? 176 : a.type==14 ? 210 : a.type==16 ? 66 : a.type==17 ? 74 : a.type==18 ? 98 : a.type==19 ? 50 :
                   a.type==20 || a.type==42 ? 18 : a.type==21 ? 110 : a.type==22 ? 82 : a.type==23 ? 136 : 56;
    const int position=a.column_offset+col;
    const uint64_t offset=a.tiled ? (row/kWarp*a.row_bytes+uint64_t(position/block)*size)*kWarp+row%kWarp
                                  : row*a.row_bytes+uint64_t(position/block)*size;
    return __float2half_rn(value_at(a.type,EncodedBlock{a.weight+offset,a.tiled ? kWarp : 1},position%block));
}

__global__ void iq_matmul(GgufIqArgs a) {
    const uint64_t row=uint64_t(blockIdx.x)*kWarps+threadIdx.x/kWarp;
    const uint64_t total=uint64_t(a.tokens)*a.topk*a.n;
    if (row>=total) return;
    const int lane=threadIdx.x%kWarp;
    const uint64_t slot=row/a.n;
    const uint32_t expert=a.ids ? a.ids[slot] : 0;
    assert(expert<uint32_t(a.experts));
    const uint64_t input_row=slot/a.topk*a.input_slots+(a.input_slots==1 ? 0 : slot%a.topk);
    const uint64_t weight_row=uint64_t(expert)*a.n+row%a.n;
    float sum=0.0f;
    for (int col=lane; col<a.k; col+=kWarp)
        sum=fmaf(__half2float(a.input[input_row*a.k+col]),__half2float(operand(a,weight_row,col)),sum);
    for (int offset=kWarp/2; offset>0; offset/=2) sum+=__shfl_down_sync(0xffffffff,sum,offset);
    if (lane==0) {
        if (a.f32_output) static_cast<float*>(a.output)[row]=sum;
        else static_cast<half*>(a.output)[row]=__float2half_rn(sum);
    }
}

__global__ void iq_embedding(GgufIqArgs a) {
    const uint64_t index=uint64_t(blockIdx.x)*kThreads+threadIdx.x;
    if (index>=uint64_t(a.tokens)*a.k) return;
    const uint32_t row=a.ids[index/a.k];
    assert(row<uint32_t(a.n));
    static_cast<half*>(a.output)[index]=operand(a,row,index%a.k);
}

__global__ void iq_head(GgufIqArgs a) {
    const int row=blockIdx.x*kThreads+threadIdx.x;
    if(row>=a.n) return;
    a.type=14;
    a.tiled=1;
    float sum=0.0f;
    if(a.column_offset==0 && a.k%kQ6Block==0) {
        float sums[4]={};
        const uint64_t tile=uint64_t(row/kWarp)*a.row_bytes*kWarp+row%kWarp;
        for(int start=0;start<a.k;start+=kQ6Block) {
            const EncodedBlock b{a.weight+tile+uint64_t(start/kQ6Block)*kQ6Bytes*kWarp,kWarp};
            const float d=__half2float(__ushort_as_half(word16(b,208)));
#pragma unroll
            for(int group=0;group<2;++group) {
#pragma unroll
                for(int part=0;part<2;++part) {
                    const float s0=d*int8_t(b[192+group*8+part]);
                    const float s1=d*int8_t(b[194+group*8+part]);
                    const float s2=d*int8_t(b[196+group*8+part]);
                    const float s3=d*int8_t(b[198+group*8+part]);
#pragma unroll 4
                    for(int lane=part*16;lane<(part+1)*16;++lane) {
                        const int lo0=b[group*64+lane],lo1=b[group*64+lane+32],hi=b[128+group*32+lane];
                        const int col=start+group*128+lane;
                        sums[0]=fmaf(__half2float(a.input[col]),__half2float(__float2half_rn(s0*(((lo0&15)|((hi&3)<<4))-32))),sums[0]);
                        sums[1]=fmaf(__half2float(a.input[col+32]),__half2float(__float2half_rn(s1*(((lo1&15)|(((hi>>2)&3)<<4))-32))),sums[1]);
                        sums[2]=fmaf(__half2float(a.input[col+64]),__half2float(__float2half_rn(s2*(((lo0>>4)|(((hi>>4)&3)<<4))-32))),sums[2]);
                        sums[3]=fmaf(__half2float(a.input[col+96]),__half2float(__float2half_rn(s3*(((lo1>>4)|((hi>>6)<<4))-32))),sums[3]);
                    }
                }
            }
        }
        sum=((sums[0]+sums[1])+sums[2])+sums[3];
    } else {
        for(int col=0;col<a.k;++col)
            sum=fmaf(__half2float(a.input[col]),__half2float(operand(a,row,col)),sum);
    }
    static_cast<half*>(a.output)[row]=__float2half_rn(sum);
}

// Coefficients round to F16 exactly as operand() does; only the FP32 summation order differs.
__device__ __forceinline__ float gemv_term(const half* x,int col,float coefficient,float sum) {
    return fmaf(__half2float(x[col]),__half2float(__float2half_rn(coefficient)),sum);
}

__device__ __forceinline__ void store_output(const GgufIqArgs& a,uint64_t index,float sum) {
    if(a.f32_output) static_cast<float*>(a.output)[index]=sum;
    else static_cast<half*>(a.output)[index]=__float2half_rn(sum);
}

template<int Type>
struct KQuantGemv {
    static constexpr int kBlock=kKQuantBlock;
    static constexpr int kBytes=Type==12 ? kQ4KBytes : kQ5KBytes;
    static constexpr int kData=Type==12 ? 16 : 48;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
        const float dmin=__half2float(__ushort_as_half(word16(b,2)));
        float scaled[8],offset[8];
#pragma unroll
        for(int group=0;group<8;++group) {
            const int scale=group<4 ? b[4+group]&63 : (b[8+group]&15)|((b[group]>>6)<<4);
            const int min=group<4 ? b[8+group]&63 : (b[8+group]>>4)|((b[4+group]>>6)<<4);
            scaled[group]=__fmul_rn(d,float(scale));
            offset[group]=__fmul_rn(dmin,float(min));
        }
#pragma unroll 8
        for(int lane=0;lane<32;++lane) {
            const int high=Type==13 ? b[16+lane] : 0;
#pragma unroll
            for(int pair=0;pair<4;++pair) {
                const int byte=b[kData+pair*32+lane];
                const int lo=(byte&15)|(((high>>(2*pair))&1)<<4);
                const int hi=(byte>>4)|(((high>>(2*pair+1))&1)<<4);
                const int col=pair*64+lane;
                acc[pair]=gemv_term(x,col,__fsub_rn(__fmul_rn(scaled[2*pair],float(lo)),offset[2*pair]),acc[pair]);
                acc[pair]=gemv_term(x,col+32,__fsub_rn(__fmul_rn(scaled[2*pair+1],float(hi)),offset[2*pair+1]),acc[pair]);
            }
        }
    }
    // Same coefficients and per-slot order as accumulate().
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
        const float dmin=__half2float(__ushort_as_half(word16(b,2)));
        float scaled[8],offset[8];
#pragma unroll
        for(int group=0;group<8;++group) {
            const int scale=group<4 ? b[4+group]&63 : (b[8+group]&15)|((b[group]>>6)<<4);
            const int min=group<4 ? b[8+group]&63 : (b[8+group]>>4)|((b[4+group]>>6)<<4);
            scaled[group]=__fmul_rn(d,float(scale));
            offset[group]=__fmul_rn(dmin,float(min));
        }
#pragma unroll 2
        for(int lane=0;lane<32;++lane) {
            const int high=Type==13 ? b[16+lane] : 0;
#pragma unroll
            for(int pair=0;pair<4;++pair) {
                const int byte=b[kData+pair*32+lane];
                const int lo=(byte&15)|(((high>>(2*pair))&1)<<4);
                const int hi=(byte>>4)|(((high>>(2*pair+1))&1)<<4);
                visit(pair*64+lane,pair,__fsub_rn(__fmul_rn(scaled[2*pair],float(lo)),offset[2*pair]));
                visit(pair*64+lane+32,pair,__fsub_rn(__fmul_rn(scaled[2*pair+1],float(hi)),offset[2*pair+1]));
            }
        }
    }
};

struct Q6KGemv {
    static constexpr int kBlock=kQ6Block;
    static constexpr int kBytes=kQ6Bytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        const float d=__half2float(__ushort_as_half(word16(b,208)));
#pragma unroll
        for(int group=0;group<2;++group) {
#pragma unroll
            for(int part=0;part<2;++part) {
                const float s0=d*int8_t(b[192+group*8+part]);
                const float s1=d*int8_t(b[194+group*8+part]);
                const float s2=d*int8_t(b[196+group*8+part]);
                const float s3=d*int8_t(b[198+group*8+part]);
#pragma unroll
                for(int lane=part*16;lane<(part+1)*16;++lane) {
                    const int lo0=b[group*64+lane],lo1=b[group*64+lane+32],hi=b[128+group*32+lane];
                    const int col=group*128+lane;
                    acc[0]=gemv_term(x,col,s0*(((lo0&15)|((hi&3)<<4))-32),acc[0]);
                    acc[1]=gemv_term(x,col+32,s1*(((lo1&15)|(((hi>>2)&3)<<4))-32),acc[1]);
                    acc[2]=gemv_term(x,col+64,s2*(((lo0>>4)|(((hi>>4)&3)<<4))-32),acc[2]);
                    acc[3]=gemv_term(x,col+96,s3*(((lo1>>4)|((hi>>6)<<4))-32),acc[3]);
                }
            }
        }
    }
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,208)));
#pragma unroll 1
        for(int group=0;group<2;++group) {
#pragma unroll
            for(int part=0;part<2;++part) {
                const float s0=d*int8_t(b[192+group*8+part]);
                const float s1=d*int8_t(b[194+group*8+part]);
                const float s2=d*int8_t(b[196+group*8+part]);
                const float s3=d*int8_t(b[198+group*8+part]);
#pragma unroll 4
                for(int lane=part*16;lane<(part+1)*16;++lane) {
                    const int lo0=b[group*64+lane],lo1=b[group*64+lane+32],hi=b[128+group*32+lane];
                    const int col=group*128+lane;
                    visit(col,0,s0*(((lo0&15)|((hi&3)<<4))-32));
                    visit(col+32,1,s1*(((lo1&15)|(((hi>>2)&3)<<4))-32));
                    visit(col+64,2,s2*(((lo0>>4)|(((hi>>4)&3)<<4))-32));
                    visit(col+96,3,s3*(((lo1>>4)|((hi>>6)<<4))-32));
                }
            }
        }
    }
};

struct Iq4NlGemv {
    static constexpr int kBlock=kIq4NlBlock;
    static constexpr int kBytes=kIq4NlBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
#pragma unroll
        for(int lane=0;lane<16;++lane) {
            const int byte=b[2+lane];
            acc[lane%2]=gemv_term(x,lane,d*kIq4[byte&15],acc[lane%2]);
            acc[2+lane%2]=gemv_term(x,lane+16,d*kIq4[byte>>4],acc[2+lane%2]);
        }
    }
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
#pragma unroll
        for(int lane=0;lane<16;++lane) {
            const int byte=b[2+lane];
            visit(lane,lane%2,d*kIq4[byte&15]);
            visit(lane+16,2+lane%2,d*kIq4[byte>>4]);
        }
    }
};

struct Iq4XsGemv {
    static constexpr int kBlock=kKQuantBlock;
    static constexpr int kBytes=kIq4XsBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
        const int high=word16(b,2);
#pragma unroll
        for(int group=0;group<8;++group) {
            const int local=((b[4+group/2]>>(4*(group%2)))&15)|(((high>>(2*group))&3)<<4);
            const float scale=d*(local-32);
#pragma unroll
            for(int lane=0;lane<16;++lane) {
                const int byte=b[8+group*16+lane];
                const int col=group*32+lane;
                acc[group%2]=gemv_term(x,col,scale*kIq4[byte&15],acc[group%2]);
                acc[2+group%2]=gemv_term(x,col+16,scale*kIq4[byte>>4],acc[2+group%2]);
            }
        }
    }
    // Groups go in pairs so the slot (group parity) stays a compile-time index.
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
        const int high=word16(b,2);
#pragma unroll 1
        for(int pair=0;pair<4;++pair) {
#pragma unroll
            for(int odd=0;odd<2;++odd) {
                const int group=pair*2+odd;
                const int local=((b[4+pair]>>(4*odd))&15)|(((high>>(2*group))&3)<<4);
                const float scale=d*(local-32);
#pragma unroll 8
                for(int lane=0;lane<16;++lane) {
                    const int byte=b[8+group*16+lane];
                    visit(group*32+lane,odd,scale*kIq4[byte&15]);
                    visit(group*32+lane+16,2+odd,scale*kIq4[byte>>4]);
                }
            }
        }
    }
};

struct Iq3XxsGemv {
    static constexpr int kBlock=kKQuantBlock;
    static constexpr int kBytes=kIq3XxsBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        decode(b,[&](int col,int slot,float value) { acc[slot]=gemv_term(x,col,value,acc[slot]); });
    }
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
#pragma unroll 2
        for(int group=0;group<8;++group) {
            const uint32_t meta=word32(b,66+group*4);
            const float scale=(d*(0.5f+float(meta>>28)))*0.5f;
#pragma unroll
            for(int octet=0;octet<4;++octet) {
                const uint32_t sign=signs((meta>>(7*octet))&127);
#pragma unroll
                for(int part=0;part<2;++part) {
                    const int index=b[2+group*8+octet*2+part];
#pragma unroll
                    for(int pos=0;pos<4;++pos) {
                        const int lane=part*4+pos;
                        const float decoded=scale*grid(kIq3XxsGrid,index,4,pos);
                        visit(group*32+octet*8+lane,lane%4,sign&(1U<<lane) ? -decoded : decoded);
                    }
                }
            }
        }
    }
};

struct Iq3SGemv {
    static constexpr int kBlock=kKQuantBlock;
    static constexpr int kBytes=kIq3SBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        decode(b,[&](int col,int slot,float value) { acc[slot]=gemv_term(x,col,value,acc[slot]); });
    }
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
#pragma unroll 2
        for(int group=0;group<8;++group) {
            const int local=(b[106+group/2]>>(4*(group%2)))&15;
            const float scale=d*(1+2*local);
            const int high=b[66+group];
#pragma unroll
            for(int octet=0;octet<4;++octet) {
                const int sign=b[74+group*4+octet];
#pragma unroll
                for(int part=0;part<2;++part) {
                    const int index=b[2+group*8+octet*2+part]|(((high>>(octet*2+part))&1)<<8);
#pragma unroll
                    for(int pos=0;pos<4;++pos) {
                        const int lane=part*4+pos;
                        const float decoded=scale*grid(kIq3SGrid,index,4,pos);
                        visit(group*32+octet*8+lane,lane%4,sign&(1<<lane) ? -decoded : decoded);
                    }
                }
            }
        }
    }
};

struct Iq2SGemv {
    static constexpr int kBlock=kKQuantBlock;
    static constexpr int kBytes=kIq2SBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        decode(b,[&](int col,int slot,float value) { acc[slot]=gemv_term(x,col,value,acc[slot]); });
    }
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
#pragma unroll 2
        for(int group=0;group<8;++group) {
            const int high=b[66+group];
            const int scales=b[74+group];
#pragma unroll
            for(int octet=0;octet<4;++octet) {
                const int index=b[2+group*4+octet]|(((high>>(2*octet))&3)<<8);
                const int local=(scales>>(4*(octet/2)))&15;
                const float scale=(d*(0.5f+local))*0.25f;
                const int sign=b[34+group*4+octet];
#pragma unroll
                for(int lane=0;lane<8;++lane) {
                    const float decoded=scale*grid(kIq2SGrid,index,8,lane);
                    visit(group*32+octet*8+lane,lane%4,sign&(1<<lane) ? -decoded : decoded);
                }
            }
        }
    }
};

constexpr int kIq2XxsBytes = 66;
constexpr int kIq2XsBytes = 74;
constexpr int kIq1SBytes = 50;
constexpr int kIq1MBytes = 56;
constexpr int kIq2XxsGrid = 0;
constexpr int kIq2XsGrid = 2048;
constexpr int kIq1Grid = 17408;

struct Iq2XxsGemv {
    static constexpr int kBlock=kKQuantBlock;
    static constexpr int kBytes=kIq2XxsBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        decode(b,[&](int col,int slot,float value) { acc[slot]=gemv_term(x,col,value,acc[slot]); });
    }
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
#pragma unroll 2
        for(int group=0;group<8;++group) {
            const uint32_t meta=word32(b,6+group*8);
            const float scale=(d*(0.5f+float(meta>>28)))*0.25f;
#pragma unroll
            for(int octet=0;octet<4;++octet) {
                const int index=b[2+group*8+octet];
                const uint32_t sign=signs((meta>>(7*octet))&127);
#pragma unroll
                for(int lane=0;lane<8;++lane) {
                    const float decoded=scale*grid(kIq2XxsGrid,index,8,lane);
                    visit(group*32+octet*8+lane,lane%4,sign&(1U<<lane) ? -decoded : decoded);
                }
            }
        }
    }
};

struct Iq2XsGemv {
    static constexpr int kBlock=kKQuantBlock;
    static constexpr int kBytes=kIq2XsBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        decode(b,[&](int col,int slot,float value) { acc[slot]=gemv_term(x,col,value,acc[slot]); });
    }
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
#pragma unroll 2
        for(int group=0;group<8;++group) {
            const int scales=b[66+group];
#pragma unroll
            for(int octet=0;octet<4;++octet) {
                const uint16_t code=word16(b,2+(group*4+octet)*2);
                const int local=(scales>>(4*(octet/2)))&15;
                const float scale=(d*(0.5f+local))*0.25f;
                const uint32_t sign=signs(code>>9);
#pragma unroll
                for(int lane=0;lane<8;++lane) {
                    const float decoded=scale*grid(kIq2XsGrid,code&511,8,lane);
                    visit(group*32+octet*8+lane,lane%4,sign&(1U<<lane) ? -decoded : decoded);
                }
            }
        }
    }
};

struct Iq1SGemv {
    static constexpr int kBlock=kKQuantBlock;
    static constexpr int kBytes=kIq1SBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        decode(b,[&](int col,int slot,float value) { acc[slot]=gemv_term(x,col,value,acc[slot]); });
    }
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
#pragma unroll 2
        for(int group=0;group<8;++group) {
            const uint16_t high=word16(b,34+group*2);
            const float scale=d*(2*((high>>12)&7)+1);
            const float delta=high&0x8000 ? -0.125f : 0.125f;
#pragma unroll
            for(int octet=0;octet<4;++octet) {
                const int index=b[2+group*4+octet]|(((high>>(3*octet))&7)<<8);
#pragma unroll
                for(int lane=0;lane<8;++lane)
                    visit(group*32+octet*8+lane,lane%4,scale*(float(int8_t(iq_codebooks[kIq1Grid+index*8+lane]))+delta));
            }
        }
    }
};

struct Iq1MGemv {
    static constexpr int kBlock=kKQuantBlock;
    static constexpr int kBytes=kIq1MBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const half* x,float (&acc)[kGemvAccumulators]) {
        decode(b,[&](int col,int slot,float value) { acc[slot]=gemv_term(x,col,value,acc[slot]); });
    }
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const uint16_t a=word16(b,48),c=word16(b,50),e=word16(b,52),f=word16(b,54);
        const float base=__half2float(__ushort_as_half((a>>12)|((c>>8)&0xf0)|((e>>4)&0xf00)|(f&0xf000)));
#pragma unroll 2
        for(int octet=0;octet<32;++octet) {
            const int local=(word16(b,48+(octet/8)*2)>>(3*((octet/2)%4)))&7;
            const int high=b[32+octet/2]>>(4*(octet%2));
            const int index=b[octet]|((high&7)<<8);
            const float delta=high&8 ? -0.125f : 0.125f;
            const float scale=base*(2*local+1);
#pragma unroll
            for(int lane=0;lane<8;++lane)
                visit(octet*8+lane,lane%4,scale*(float(int8_t(iq_codebooks[kIq1Grid+index*8+lane]))+delta));
        }
    }
};

// One block owns a 32-row byte-plane tile; up to one warp per K block, reduced in warp order.
template<typename Format>
__global__ void __launch_bounds__(kGemvMaxWarps*kWarp) iq_dense_gemv(GgufIqArgs a) {
    __shared__ float partial[kGemvMaxWarps][kWarp];
    const int warps=blockDim.x/kWarp;
    const int warp=threadIdx.x/kWarp;
    const int lane=threadIdx.x%kWarp;
    const uint64_t tile=uint64_t(blockIdx.x)*a.row_bytes*kWarp+lane;
    float acc[kGemvAccumulators]={};
    for(int block=warp;block<a.k/Format::kBlock;block+=warps)
        Format::accumulate(EncodedBlock{a.weight+tile+uint64_t(block)*Format::kBytes*kWarp,kWarp},
                           a.input+block*Format::kBlock,acc);
    partial[warp][lane]=((acc[0]+acc[1])+acc[2])+acc[3];
    __syncthreads();
    const int row=blockIdx.x*kWarp+lane;
    if(warp==0 && row<a.n) {
        float sum=partial[0][lane];
#pragma unroll
        for(int w=1;w<warps;++w) sum+=partial[w][lane];
        store_output(a,row,sum);
    }
}

// Warp partials of up to kGroupTokens inputs on one tile, each in accumulate()'s per-slot order: bit-identical to M=1.
template<typename Format>
__device__ __forceinline__ void group_partials(const uint8_t* tile,int k,const half* const (&x)[kGroupTokens],int count,
                                               bool valid,float (&partial)[kGemvMaxWarps][kGroupTokens][kWarp]) {
    const int warps=blockDim.x/kWarp;
    const int warp=threadIdx.x/kWarp;
    const int lane=threadIdx.x%kWarp;
    float acc[kGroupTokens][kGemvAccumulators]={};
    if(valid)
        for(int block=warp;block<k/Format::kBlock;block+=warps) {
            const int start=block*Format::kBlock;
            Format::decode(EncodedBlock{tile+uint64_t(block)*Format::kBytes*kWarp,kWarp},[&](int col,int slot,float value) {
                const float coefficient=__half2float(__float2half_rn(value));
#pragma unroll
                for(int t=0;t<kGroupTokens;++t)
                    if(t<count) acc[t][slot]=fmaf(__half2float(x[t][start+col]),coefficient,acc[t][slot]);
            });
        }
#pragma unroll
    for(int t=0;t<kGroupTokens;++t) partial[warp][t][lane]=((acc[t][0]+acc[t][1])+acc[t][2])+acc[t][3];
}

// Dense M > 1: blockIdx.y picks kGroupTokens tokens, so a tile is decoded once per group.
template<typename Format>
__global__ void __launch_bounds__(kGemvMaxWarps*kWarp) iq_dense_batch(GgufIqArgs a) {
    __shared__ float partial[kGemvMaxWarps][kGroupTokens][kWarp];
    const int warps=blockDim.x/kWarp;
    const int warp=threadIdx.x/kWarp;
    const int lane=threadIdx.x%kWarp;
    const int row=blockIdx.x*kWarp+lane;
    const int first=blockIdx.y*kGroupTokens;
    const int count=a.tokens-first<kGroupTokens ? a.tokens-first : kGroupTokens;
    // Rows past count are never read (group_partials guards on t<count); clamping them made ptxas spill.
    const half* x[kGroupTokens];
#pragma unroll
    for(int t=0;t<kGroupTokens;++t) x[t]=a.input+(uint64_t(first)+t)*a.k;
    group_partials<Format>(a.weight+uint64_t(blockIdx.x)*a.row_bytes*kWarp+lane,a.k,x,count,true,partial);
    __syncthreads();
    if(row<a.n)
        for(int t=warp;t<count;t+=warps) {
            float sum=partial[0][t][lane];
            for(int w=1;w<warps;++w) sum+=partial[w][t][lane];
            store_output(a,uint64_t(first+t)*a.n+row,sum);
        }
}

// A warp copies a 32-row region of the tiled layout into shared memory with 16-byte loads. Lane r then reads row r's
// bytes at stride 32 as it would from global memory; a word holds one byte of four rows, so no two lanes conflict.
__device__ __forceinline__ const uint8_t* stage_region(const uint8_t* region,int bytes,uint4* staged,int lane) {
    const uint4* source=reinterpret_cast<const uint4*>(region);
    __syncwarp();
    for(int i=lane;i<bytes/int(sizeof(uint4));i+=kWarp) staged[i]=__ldcs(source+i);
    __syncwarp();
    return reinterpret_cast<const uint8_t*>(staged)+lane;
}

// stage_region for a whole CTA, between barriers, so every thread copies and every warp may read any of it.
__device__ __forceinline__ const uint8_t* stage_region_cta(const uint8_t* region,int bytes,uint4* staged) {
    const uint4* source=reinterpret_cast<const uint4*>(region);
    __syncthreads();
    for(int i=threadIdx.x;i<bytes/int(sizeof(uint4));i+=blockDim.x) staged[i]=__ldcs(source+i);
    __syncthreads();
    return reinterpret_cast<const uint8_t*>(staged);
}

// One accumulator slot of Format::decode over a block for up to kGroupTokens inputs. kSlot is a compile-time constant,
// so the other slots' decode folds away; each slot sums in decode()'s order, which is accumulate()'s.
template<typename Format,int kSlot>
__device__ __forceinline__ void slot_block(EncodedBlock b,const half* const (&x)[kGroupTokens],int start,int count,
                                           float (&acc)[kGroupTokens]) {
    if(count==1) {
        Format::decode(b,[&](int col,int slot,float value) {
            if(slot==kSlot) acc[0]=gemv_term(x[0]+start,col,value,acc[0]);
        });
        return;
    }
    Format::decode(b,[&](int col,int slot,float value) {
        if(slot!=kSlot) return;
        const float coefficient=__half2float(__float2half_rn(value));
#pragma unroll
        for(int t=0;t<kGroupTokens;++t)
            if(t<count) acc[t]=fmaf(__half2float(x[t][start+col]),coefficient,acc[t]);
    });
}

// A split GEMV CTA's blocks: part takes blocks part, part + parts, ... of one 32-row tile, staged by the whole CTA, and
// warp `slot` owns accumulator slot `slot`, whose sums per token it leaves in acc.
template<typename Format>
__device__ __forceinline__ void split_slots(const uint8_t* weights,const half* input,int k,int count,int part,int parts,
                                            uint4* staged,float (&acc)[kGroupTokens]) {
    constexpr int kRegion=Format::kBytes*kWarp;
    const int slot=threadIdx.x/kWarp;
    const int lane=threadIdx.x%kWarp;
    const half* x[kGroupTokens];
#pragma unroll
    for(int t=0;t<kGroupTokens;++t) x[t]=input+uint64_t(t)*k;
    for(int block=part;block<k/Format::kBlock;block+=parts) {
        const uint8_t* rows=stage_region_cta(weights+uint64_t(block)*kRegion,kRegion,staged);
        const EncodedBlock b{rows+lane,kWarp};
        const int start=block*Format::kBlock;
        switch(slot) {
        case 0: slot_block<Format,0>(b,x,start,count,acc); break;
        case 1: slot_block<Format,1>(b,x,start,count,acc); break;
        case 2: slot_block<Format,2>(b,x,start,count,acc); break;
        default: slot_block<Format,3>(b,x,start,count,acc); break;
        }
    }
}

// The 4 slot sums of each token combined in iq_dense_gemv's order, ((s0 + s1) + s2) + s3, by warp 0 of the CTA.
__device__ __forceinline__ void combine_slots(const float (&acc)[kGroupTokens],int count,float* partials,
                                              float (&sums)[kGemvAccumulators][kGroupTokens][kWarp]) {
    const int slot=threadIdx.x/kWarp;
    const int lane=threadIdx.x%kWarp;
#pragma unroll
    for(int t=0;t<kGroupTokens;++t)
        if(t<count) sums[slot][t][lane]=acc[t];
    __syncthreads();
    if(slot!=0) return;
    for(int t=0;t<count;++t)
        partials[t*kWarp+lane]=((sums[0][t][lane]+sums[1][t][lane])+sums[2][t][lane])+sums[3][t][lane];
}

// iq_dense_gemv and iq_dense_batch with their warps spread over CTAs and each warp's 4 accumulator slots over the 4
// warps of a CTA: blockIdx.y is the warp of those kernels, whose partials go to the split workspace; the tile's last
// CTA sums them in the same warp order, so the outputs match bit for bit. That CTA also clears the tile's counter for
// the next call. A slot warp walks a quarter of the decode, so a tile has 4x the warps and each a 4x shorter chain
// (phase B nsys: one warp per tile and K block left GDN qkv at ~130 GB/s and the 160-row shexp at ~10 GB/s).
template<typename Format>
__global__ void __launch_bounds__(kGemvAccumulators*kWarp) iq_dense_split(GgufIqArgs a) {
    extern __shared__ __align__(16) uint4 staged_rows[];
    __shared__ float sums[kGemvAccumulators][kGroupTokens][kWarp];
    const int parts=gridDim.y;
    const int part=blockIdx.y;
    const int lane=threadIdx.x%kWarp;
    const int tile=blockIdx.x;
    const int count=a.tokens;
    uint32_t* counter=a.split+tile;
    float* partials=reinterpret_cast<float*>(a.split+kSplitCounters)+uint64_t(tile)*kGemvMaxWarps*kGroupTokens*kWarp;
    float acc[kGroupTokens]={};
    split_slots<Format>(a.weight+uint64_t(tile)*a.row_bytes*kWarp,a.input,a.k,count,part,parts,staged_rows,acc);
    combine_slots(acc,count,partials+part*kGroupTokens*kWarp,sums);
    if(threadIdx.x>=kWarp) return;
    __threadfence();
    __syncwarp();
    uint32_t last=0;
    if(lane==0) last=atomicAdd(counter,1u)==uint32_t(parts-1);
    if(!__shfl_sync(0xffffffffu,last,0)) return;
    __threadfence();
    const int row=tile*kWarp+lane;
    for(int t=0;t<count;++t) {
        float sum=__ldcg(partials+t*kWarp+lane);
        for(int w=1;w<parts;++w) sum+=__ldcg(partials+(w*kGroupTokens+t)*kWarp+lane);
        if(row<a.n) store_output(a,uint64_t(t)*a.n+row,sum);
    }
    if(lane==0) *counter=0;
}

// iq_head for a whole Q6_K K: a CTA owns a 32-row tile and walks every block in order through shared memory, one warp
// per accumulator slot, which is exactly iq_head's per-row sum.
__global__ void __launch_bounds__(kGemvAccumulators*kWarp) iq_head_staged(GgufIqArgs a) {
    extern __shared__ __align__(16) uint4 head_staged[];
    __shared__ float sums[kGemvAccumulators][kWarp];
    const int slot=threadIdx.x/kWarp;
    const int lane=threadIdx.x%kWarp;
    const int row=blockIdx.x*kWarp+lane;
    float acc[kGroupTokens]={};
    split_slots<Q6KGemv>(a.weight+uint64_t(blockIdx.x)*a.row_bytes*kWarp,a.input,a.k,1,0,1,head_staged,acc);
    sums[slot][lane]=acc[0];
    __syncthreads();
    if(slot==0 && row<a.n)
        static_cast<half*>(a.output)[row]=__float2half_rn(((sums[0][lane]+sums[1][lane])+sums[2][lane])+sums[3][lane]);
}

template<typename Format>
int launch_dense_gemv(const GgufIqArgs& a,cudaStream_t stream) {
    if(a.k%Format::kBlock) return int(cudaErrorInvalidValue);
    const int blocks=a.k/Format::kBlock;
    const int warps=blocks<kGemvMaxWarps ? blocks : kGemvMaxWarps;
    const unsigned tiles=(a.n+kWarp-1)/kWarp;
    if(a.split && tiles<=unsigned(kSplitMaxTiles) && a.tokens<=kGroupTokens)
        iq_dense_split<Format><<<dim3(tiles,warps),kGemvAccumulators*kWarp,Format::kBytes*kWarp,stream>>>(a);
    else if(a.tokens==1) iq_dense_gemv<Format><<<tiles,warps*kWarp,0,stream>>>(a);
    else iq_dense_batch<Format><<<dim3(tiles,(a.tokens+kGroupTokens-1)/kGroupTokens),warps*kWarp,0,stream>>>(a);
    return int(cudaGetLastError());
}

// Same tile and warp split as iq_dense_gemv; blockIdx.y selects the route and its expert's rows.
template<typename Format>
__global__ void __launch_bounds__(kGemvMaxWarps*kWarp) iq_expert_gemv(GgufIqArgs a) {
    __shared__ float partial[kGemvMaxWarps][kWarp];
    const int warps=blockDim.x/kWarp;
    const int warp=threadIdx.x/kWarp;
    const int lane=threadIdx.x%kWarp;
    const uint64_t route=blockIdx.y;
    const uint32_t expert=a.ids[route];
    assert(expert<uint32_t(a.experts));
    const uint64_t input_row=route/a.topk*a.input_slots+(a.input_slots==1 ? 0 : route%a.topk);
    const int row=blockIdx.x*kWarp+lane;
    const uint64_t weight_row=uint64_t(expert)*a.n+row;
    const uint64_t base=weight_row/kWarp*a.row_bytes*kWarp+weight_row%kWarp;
    float acc[kGemvAccumulators]={};
    if(row<a.n)
        for(int block=warp;block<a.k/Format::kBlock;block+=warps)
            Format::accumulate(EncodedBlock{a.weight+base+uint64_t(block)*Format::kBytes*kWarp,kWarp},
                               a.input+input_row*a.k+block*Format::kBlock,acc);
    partial[warp][lane]=((acc[0]+acc[1])+acc[2])+acc[3];
    __syncthreads();
    if(warp==0 && row<a.n) {
        float sum=partial[0][lane];
#pragma unroll
        for(int w=1;w<warps;++w) sum+=partial[w][lane];
        static_cast<half*>(a.output)[route*a.n+row]=__float2half_rn(sum);
    }
}

template<typename Format>
int launch_expert_gemv(const GgufIqArgs& a,cudaStream_t stream) {
    if(a.k%Format::kBlock) return int(cudaErrorInvalidValue);
    const int blocks=a.k/Format::kBlock;
    const int warps=blocks<kGemvMaxWarps ? blocks : kGemvMaxWarps;
    const uint64_t routes=uint64_t(a.tokens)*a.topk;
    // Chunks stay whole tokens so route/topk keeps indexing the right input row.
    const uint64_t chunk=uint64_t(kMaxGridY/a.topk)*a.topk;
    for(uint64_t start=0;start<routes;start+=chunk) {
        GgufIqArgs part=a;
        part.ids=a.ids+start;
        part.input=a.input+start/a.topk*a.input_slots*uint64_t(a.k);
        part.output=static_cast<half*>(a.output)+start*a.n;
        const unsigned count=unsigned(routes-start<chunk ? routes-start : chunk);
        iq_expert_gemv<Format><<<dim3((a.n+kWarp-1)/kWarp,count),warps*kWarp,0,stream>>>(part);
        const int status=int(cudaGetLastError());
        if(status) return status;
    }
    return int(cudaSuccess);
}

// Counting sort of routes by expert; order inside an expert is irrelevant because each route owns its output row.
__global__ void iq_expert_sort(const uint32_t* ids,uint32_t routes,int experts,uint32_t* offsets,uint32_t* order) {
    extern __shared__ uint32_t cursor[];
    for(int e=threadIdx.x;e<experts;e+=blockDim.x) cursor[e]=0;
    __syncthreads();
    for(uint32_t r=threadIdx.x;r<routes;r+=blockDim.x) {
        assert(ids[r]<uint32_t(experts));
        atomicAdd(&cursor[ids[r]],1u);
    }
    __syncthreads();
    if(threadIdx.x==0) {
        uint32_t sum=0;
        for(int e=0;e<experts;++e) {
            const uint32_t count=cursor[e];
            cursor[e]=sum;
            offsets[e]=sum;
            sum+=count;
        }
        offsets[experts]=sum;
    }
    __syncthreads();
    for(uint32_t r=threadIdx.x;r<routes;r+=blockDim.x) order[atomicAdd(&cursor[ids[r]],1u)]=r;
}

// One block owns a 32-row tile of one expert and walks its routes kGroupTokens at a time, decoding each block once per tile.
template<typename Format>
__global__ void __launch_bounds__(kGemvMaxWarps*kWarp) iq_expert_group(GgufIqArgs a,const uint32_t* offsets,const uint32_t* order) {
    __shared__ float partial[kGemvMaxWarps][kGroupTokens][kWarp];
    const uint32_t expert=blockIdx.y;
    const uint32_t begin=offsets[expert],end=offsets[expert+1];
    if(begin==end) return;
    const int warps=blockDim.x/kWarp;
    const int warp=threadIdx.x/kWarp;
    const int lane=threadIdx.x%kWarp;
    const int row=blockIdx.x*kWarp+lane;
    const uint64_t weight_row=uint64_t(expert)*a.n+row;
    const uint8_t* tile=a.weight+weight_row/kWarp*a.row_bytes*kWarp+weight_row%kWarp;
    for(uint32_t first=begin;first<end;first+=kGroupTokens) {
        const int count=end-first<uint32_t(kGroupTokens) ? int(end-first) : kGroupTokens;
        const half* x[kGroupTokens];
#pragma unroll
        for(int t=0;t<kGroupTokens;++t) {
            const uint64_t route=order[first+(t<count ? t : 0)];
            x[t]=a.input+(route/a.topk*a.input_slots+(a.input_slots==1 ? 0 : route%a.topk))*a.k;
        }
        group_partials<Format>(tile,a.k,x,count,row<a.n,partial);
        __syncthreads();
        if(row<a.n)
            for(int t=warp;t<count;t+=warps) {
                float sum=partial[0][t][lane];
                for(int w=1;w<warps;++w) sum+=partial[w][t][lane];
                static_cast<half*>(a.output)[uint64_t(order[first+t])*a.n+row]=__float2half_rn(sum);
            }
        __syncthreads();
    }
}

template<typename Format>
int launch_expert_group(const GgufIqArgs& a,cudaStream_t stream) {
    if(a.k%Format::kBlock) return int(cudaErrorInvalidValue);
    const int blocks=a.k/Format::kBlock;
    const int warps=blocks<kGemvMaxWarps ? blocks : kGemvMaxWarps;
    const uint64_t routes=uint64_t(a.tokens)*a.topk;
    uint32_t* offsets=reinterpret_cast<uint32_t*>(a.scratch);
    uint32_t* order=offsets+a.experts+1;
    iq_expert_sort<<<1,kSortThreads,a.experts*sizeof(uint32_t),stream>>>(a.ids,uint32_t(routes),a.experts,offsets,order);
    const int status=int(cudaGetLastError());
    if(status) return status;
    iq_expert_group<Format><<<dim3((a.n+kWarp-1)/kWarp,a.experts),warps*kWarp,0,stream>>>(a,offsets,order);
    return int(cudaGetLastError());
}

__global__ void iq_dequant(GgufIqArgs a,int start,int rows){
    const uint64_t index=uint64_t(blockIdx.x)*kThreads+threadIdx.x;
    if(index>=uint64_t(rows)*a.k)return;
    if(a.input && start==0 && index<uint64_t(a.k)) a.scratch[index]=__half2float(a.input[index]);
    const int row=a.f32_output ? index/a.k : index%rows;
    const int col=a.f32_output ? index%a.k : index/rows;
    const half value=operand(a,start+row,col);
    if(a.f32_output) static_cast<float*>(a.output)[index]=__half2float(value);
    else static_cast<half*>(a.output)[index]=value;
}

constexpr int kMmaTile = 32;
constexpr int kMmaAccumulators = 8;
constexpr int kMmaVectors = 64;
constexpr int kMmaGroupK = 64;
constexpr int kMmaRows = 8;
constexpr int kMmaValues = kMmaTile * kMmaRows;

// Preserve the reference sum near F16 boundaries that can change expert routing.
__device__ __forceinline__ float iq_round_guard(const GgufIqArgs& a, uint64_t index, float sum, bool valid) {
    if(!a.ids || a.f32_output) return sum;
    const float magnitude=fabsf(sum);
    const uint16_t bits=__half_as_ushort(__float2half_rn(magnitude));
    const float center=__half2float(__ushort_as_half(bits));
    const uint16_t neighbor=uint16_t(magnitude>center || bits==0 ? bits+1 : bits-1);
    const float adjacent=neighbor==kHalfInfinity ? kHalfOverflowNeighbor : __half2float(__ushort_as_half(neighbor));
    const float gap=fabsf(adjacent-center);
    const bool overflow=bits==kHalfInfinity && isfinite(magnitude);
    const float distance=overflow ? fabsf(magnitude-kHalfOverflowMidpoint) : 0.5f*gap-fabsf(magnitude-center);
    const float window=kRoundGuardAbsolute+kRoundGuardRelative*magnitude;
    unsigned pending=__ballot_sync(0xffffffff,valid && (bits<kHalfInfinity || overflow) && distance<=window);
    const int lane=threadIdx.x%kWarp;
    while(pending) {
        const int owner=__ffs(pending)-1;
        const uint64_t target=__shfl_sync(0xffffffff,static_cast<unsigned long long>(index),owner);
        const uint64_t slot=target/a.n;
        const uint32_t expert=a.ids[slot];
        const uint64_t input_row=slot/a.topk*a.input_slots+(a.input_slots==1 ? 0 : slot%a.topk);
        const uint64_t weight_row=uint64_t(expert)*a.n+target%a.n;
        float reference=0.0f;
        for(int col=lane;col<a.k;col+=kWarp)
            reference=fmaf(__half2float(a.input[input_row*a.k+col]),__half2float(operand(a,weight_row,col)),reference);
        for(int offset=kWarp/2;offset>0;offset/=2) reference+=__shfl_down_sync(0xffffffff,reference,offset);
        const float corrected=__shfl_sync(0xffffffff,reference,0);
        if(lane==owner) sum=corrected;
        pending&=pending-1;
    }
    return sum;
}

__device__ __forceinline__ void iq_mma_step(float (&acc)[kMmaAccumulators], uint4 x, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
          "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
        : "r"(x.x), "r"(x.y), "r"(b0), "r"(b1));
}

template<int Type>
__global__ void iq_mma(GgufIqArgs a) {
    extern __shared__ uint4 shared[];
    const int warp=threadIdx.x/kWarp;
    const int lane=threadIdx.x%kWarp;
    const uint64_t route=blockIdx.y;
    const int tile=blockIdx.x*kMmaTile;
    const bool routed=a.ids!=nullptr;
    const uint32_t expert=routed ? a.ids[route] : 0;
    assert(expert<uint32_t(a.experts));
    const uint64_t input_row=routed ? route/a.topk*a.input_slots+(a.input_slots==1 ? 0 : route%a.topk) : route*kMmaRows;
    const int row=tile+((lane>>2)&3)*8+(lane&3)+((lane&16) ? 4 : 0);
    const int token_row=(lane&3)+((lane&16) ? 4 : 0);
    const int groups=(a.k+kMmaGroupK-1)/kMmaGroupK;
    uint4* slot=shared+warp*kMmaVectors;
    a.type=Type;
    a.tiled=1;
    float acc[kMmaAccumulators]={};
    const int group_begin=groups*blockIdx.z/a.splits;
    const int group_end=groups*(blockIdx.z+1)/a.splits;
    for(int group=group_begin+warp;group<group_end;group+=kWarps) {
        for(int j=0;j<kMmaVectors/kWarp;++j) {
            const int index=lane+kWarp*j;
            const int col=group*kMmaGroupK+(index>>3)*8;
            uint4 value=make_uint4(0,0,0,0);
            const int local_row=index&7;
            if(routed ? local_row==0 : input_row+local_row<uint64_t(a.tokens)) {
                const uint64_t source_row=input_row+(routed ? 0 : local_row);
                uint32_t* words=reinterpret_cast<uint32_t*>(&value);
                for(int pair=0;pair<4;++pair) {
                    const int p=col+pair*2;
                    const uint32_t lo=p<a.k ? __half_as_ushort(a.input[source_row*a.k+p]) : 0;
                    const uint32_t hi=p+1<a.k ? __half_as_ushort(a.input[source_row*a.k+p+1]) : 0;
                    words[pair]=lo|(hi<<16);
                }
            }
            slot[index]=value;
        }
        __syncwarp();
        for(int step=0;step<kMmaGroupK/kWarp;++step) {
            const int start=group*kMmaGroupK+step*kWarp;
            uint32_t weights[16];
#pragma unroll
            for(int pair=0;pair<16;++pair) {
                const int col=start+pair*2;
                const uint64_t weight_row=uint64_t(expert)*a.n+row;
                const uint32_t lo=row<a.n && col<a.k ? __half_as_ushort(operand(a,weight_row,col)) : 0;
                const uint32_t hi=row<a.n && col+1<a.k ? __half_as_ushort(operand(a,weight_row,col+1)) : 0;
                weights[pair]=lo|(hi<<16);
            }
#pragma unroll
            for(int j=0;j<4;++j) {
                const uint4 x=slot[(step*4+j)*8+token_row];
                iq_mma_step(acc,x,weights[j*4],weights[j*4+1]);
                iq_mma_step(acc,make_uint4(x.z,x.w,0,0),weights[j*4+2],weights[j*4+3]);
            }
        }
        __syncwarp();
    }
    __syncthreads();
    float* reduce=reinterpret_cast<float*>(shared);
#pragma unroll
    for(int i=0;i<kMmaAccumulators;++i) reduce[warp*kMmaValues+lane*kMmaAccumulators+i]=acc[i];
    __syncthreads();
    for(int value=threadIdx.x;value<kMmaValues;value+=kThreads) {
        const int lv=value>>3,i=value&7;
        const int token=(i&2)|((lv&16) ? 4 : 0)|(lv&1);
        const int col=(i&1)|(((lv>>1)&1)<<1)|((i>>2)<<2);
        const int output_row=tile+((lv>>2)&3)*8+col;
        const bool valid=(routed ? token==0 : input_row+token<uint64_t(a.tokens)) && output_row<a.n;
        float sum=0.0f;
#pragma unroll
        for(int w=0;w<kWarps;++w) sum+=reduce[w*kMmaValues+value];
        const uint64_t index=(routed ? route : input_row+token)*a.n+output_row;
        if(a.splits==1) sum=iq_round_guard(a,index,sum,valid);
        if(valid) {
            if(a.splits>1) a.scratch[uint64_t(blockIdx.z)*a.tokens*a.topk*a.n+index]=sum;
            else if(a.f32_output) static_cast<float*>(a.output)[index]=sum;
            else static_cast<half*>(a.output)[index]=__float2half_rn(sum);
        }
    }
}

__global__ void iq_mma_reduce(GgufIqArgs a) {
    const uint64_t index=uint64_t(blockIdx.x)*kThreads+threadIdx.x;
    const uint64_t count=uint64_t(a.tokens)*a.topk*a.n;
    const bool valid=index<count;
    float sum=0.0f;
    if(valid) for(int split=0;split<a.splits;++split) sum+=a.scratch[uint64_t(split)*count+index];
    sum=iq_round_guard(a,index,sum,valid);
    if(valid) {
        if(a.f32_output) static_cast<float*>(a.output)[index]=sum;
        else static_cast<half*>(a.output)[index]=__float2half_rn(sum);
    }
}
}

extern "C" int mistralrs_v100_gguf_iq_mma(const GgufIqArgs* args,cudaStream_t stream) {
    if(!args->tiled) return int(cudaErrorInvalidValue);
    const dim3 grid((args->n+kMmaTile-1)/kMmaTile,args->ids ? args->tokens*args->topk : (args->tokens+kMmaRows-1)/kMmaRows,args->splits);
    switch(args->type) {
#define IQ_CASE(type) case type: iq_mma<type><<<grid,kThreads,kWarps*kMmaVectors*sizeof(uint4),stream>>>(*args); break
    IQ_CASE(12); IQ_CASE(13); IQ_CASE(14); IQ_CASE(16); IQ_CASE(17); IQ_CASE(18);
    IQ_CASE(19); IQ_CASE(20); IQ_CASE(21); IQ_CASE(22); IQ_CASE(23); IQ_CASE(29); IQ_CASE(42);
#undef IQ_CASE
    default: return int(cudaErrorInvalidValue);
    }
    if(args->splits>1) {
        const int status=int(cudaGetLastError());
        if(status) return status;
        const uint64_t count=uint64_t(args->tokens)*args->topk*args->n;
        iq_mma_reduce<<<(count+kThreads-1)/kThreads,kThreads,0,stream>>>(*args);
    }
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_gguf_iq_head(const GgufIqArgs* args,cudaStream_t stream) {
    if(args->tiled && args->column_offset==0 && args->k%kQ6Block==0)
        iq_head_staged<<<(args->n+kWarp-1)/kWarp,kGemvAccumulators*kWarp,kQ6Bytes*kWarp,stream>>>(*args);
    else
        iq_head<<<(args->n+kThreads-1)/kThreads,kThreads,0,stream>>>(*args);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_gguf_iq_expert_gemv(const GgufIqArgs* args,cudaStream_t stream) {
    if(!args->tiled || !args->ids || !args->input || args->f32_output || args->column_offset || args->topk<1)
        return int(cudaErrorInvalidValue);
    switch(args->type) {
    case 16: return launch_expert_gemv<Iq2XxsGemv>(*args,stream);
    case 17: return launch_expert_gemv<Iq2XsGemv>(*args,stream);
    case 29: return launch_expert_gemv<Iq1MGemv>(*args,stream);
    case 18: return launch_expert_gemv<Iq3XxsGemv>(*args,stream);
    case 21: return launch_expert_gemv<Iq3SGemv>(*args,stream);
    case 22: return launch_expert_gemv<Iq2SGemv>(*args,stream);
    case 23: return launch_expert_gemv<Iq4XsGemv>(*args,stream);
    default: return int(cudaErrorInvalidValue);
    }
}

// scratch holds experts + 1 offsets followed by tokens * topk route indices.
extern "C" int mistralrs_v100_gguf_iq_expert_group(const GgufIqArgs* args,cudaStream_t stream) {
    if(!args->tiled || !args->ids || !args->input || !args->scratch || args->f32_output || args->column_offset
       || args->topk<1 || args->experts<1 || args->experts>int(kMaxGridY)
       || uint64_t(args->tokens)*args->topk>uint64_t(UINT32_MAX))
        return int(cudaErrorInvalidValue);
    switch(args->type) {
    case 16: return launch_expert_group<Iq2XxsGemv>(*args,stream);
    case 17: return launch_expert_group<Iq2XsGemv>(*args,stream);
    case 29: return launch_expert_group<Iq1MGemv>(*args,stream);
    case 18: return launch_expert_group<Iq3XxsGemv>(*args,stream);
    case 21: return launch_expert_group<Iq3SGemv>(*args,stream);
    case 22: return launch_expert_group<Iq2SGemv>(*args,stream);
    case 23: return launch_expert_group<Iq4XsGemv>(*args,stream);
    default: return int(cudaErrorInvalidValue);
    }
}

extern "C" int mistralrs_v100_gguf_iq_split_words() { return kSplitWords; }

namespace {
// Wide projections of whole superblocks run on the tensor-core GEMV; the narrow shared-expert shapes keep the strict
// warp kernels.
constexpr int kMmaMinRows = 1024;
// A CTA part spans about this many superblocks: one slice of the K range per warp of the CTA.
constexpr int kMmaBlocksPerPart = 4;

bool mma_dense_type(int type) { return type==12 || type==16 || type==17 || type==18 || type==21 || type==22 || type==23; }

bool mma_dense_shape(int n,int k,int tokens) {
    return n>=kMmaMinRows && k%dense_mma::kBlockK==0 && tokens>=1 && tokens<=dense_mma::kMaxTokens;
}

int mma_parts(int tiles,int blocks,bool has_workspace,int max_tiles) {
    if(!has_workspace || tiles>max_tiles) return 1;
    return std::max(1,std::min((blocks+kMmaBlocksPerPart-1)/kMmaBlocksPerPart,dense_mma::kMaxParts));
}

int launch_dense_mma(const GgufIqArgs& a,cudaStream_t stream) {
    const int tiles=(a.n+kWarp-1)/kWarp;
    const dense_mma::Args m{a.weight,a.input,a.output,a.split,a.row_bytes,a.n,a.k,a.tokens,a.f32_output,
                            mma_parts(tiles,a.k/dense_mma::kBlockK,a.split!=nullptr,kSplitMaxTiles)};
    switch(a.type) {
    case 12: return int(dense_mma::launch<dense_mma::Q4K>(m,stream));
    case 16: return int(dense_mma::launch<dense_mma::Iq2<0>>(m,stream));
    case 17: return int(dense_mma::launch<dense_mma::Iq2<1>>(m,stream));
    case 18: return int(dense_mma::launch<dense_mma::Iq3Xxs>(m,stream));
    case 21: return int(dense_mma::launch<dense_mma::Iq3S>(m,stream));
    case 22: return int(dense_mma::launch<dense_mma::Iq2<2>>(m,stream));
    default: return int(dense_mma::launch<dense_mma::Iq4Xs>(m,stream));
    }
}

__global__ void q4_chunk_pack(const uint8_t* planes,uint4* chunks,uint64_t row_bytes,int tiles,int blocks) {
    const uint64_t index=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t count=uint64_t(tiles)*blocks*dense_mma::Q4KChunk::kChunks*kWarp;
    if(index>=count) return;
    const int lane=int(index%kWarp);
    const int chunk=int(index/kWarp%dense_mma::Q4KChunk::kChunks);
    const uint64_t unit=index/kWarp/dense_mma::Q4KChunk::kChunks;
    const uint8_t* source=planes+(unit/blocks*row_bytes+unit%blocks*kQ4KBytes
                                 +chunk*dense_mma::Q4KChunk::kChunkBytes)*kWarp+lane;
    uint32_t words[4]={};
#pragma unroll
    for(int b=0;b<dense_mma::Q4KChunk::kChunkBytes;++b)
        words[b/4]|=uint32_t(source[b*kWarp])<<(8*(b&3));
    chunks[index]=make_uint4(words[0],words[1],words[2],words[3]);
}
}

extern "C" int mistralrs_v100_gguf_q4_chunk_pack(const uint8_t* planes,uint8_t* chunks,uint64_t row_bytes,int n,int k,
                                                cudaStream_t stream) {
    const int tiles=(n+kWarp-1)/kWarp;
    const int blocks=k/dense_mma::kBlockK;
    const uint64_t count=uint64_t(tiles)*blocks*dense_mma::Q4KChunk::kChunks*kWarp;
    q4_chunk_pack<<<unsigned((count+kThreads-1)/kThreads),kThreads,0,stream>>>(
        planes,reinterpret_cast<uint4*>(chunks),row_bytes,tiles,blocks);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_gguf_iq_dense_q4_chunks(const GgufIqArgs* args,cudaStream_t stream) {
    const GgufIqArgs& a=*args;
    if(a.type!=12 || !a.tiled || a.ids || a.column_offset || !mma_dense_shape(a.n,a.k,a.tokens))
        return int(cudaErrorInvalidValue);
    const int tiles=(a.n+kWarp-1)/kWarp;
    const dense_mma::Args m{a.weight,a.input,a.output,a.split,a.row_bytes,a.n,a.k,a.tokens,a.f32_output,
                            mma_parts(tiles,a.k/dense_mma::kBlockK,a.split!=nullptr,kSplitMaxTiles)};
    return int(dense_mma::launch<dense_mma::Q4KChunk>(m,stream));
}

extern "C" int mistralrs_v100_gguf_iq_dense_gemv(const GgufIqArgs* args,cudaStream_t stream) {
    if(!args->tiled || args->ids || args->tokens<1 || args->column_offset
       || (uint64_t(args->tokens)+kGroupTokens-1)/kGroupTokens>kMaxGridY)
        return int(cudaErrorInvalidValue);
    if(mma_dense_type(args->type) && mma_dense_shape(args->n,args->k,args->tokens))
        return launch_dense_mma(*args,stream);
    switch(args->type) {
    case 12: return launch_dense_gemv<KQuantGemv<12>>(*args,stream);
    case 13: return launch_dense_gemv<KQuantGemv<13>>(*args,stream);
    case 14: return launch_dense_gemv<Q6KGemv>(*args,stream);
    case 16: return launch_dense_gemv<Iq2XxsGemv>(*args,stream);
    case 17: return launch_dense_gemv<Iq2XsGemv>(*args,stream);
    case 18: return launch_dense_gemv<Iq3XxsGemv>(*args,stream);
    case 19: return launch_dense_gemv<Iq1SGemv>(*args,stream);
    case 20: return launch_dense_gemv<Iq4NlGemv>(*args,stream);
    case 21: return launch_dense_gemv<Iq3SGemv>(*args,stream);
    case 22: return launch_dense_gemv<Iq2SGemv>(*args,stream);
    case 23: return launch_dense_gemv<Iq4XsGemv>(*args,stream);
    case 29: return launch_dense_gemv<Iq1MGemv>(*args,stream);
    default: return int(cudaErrorInvalidValue);
    }
}

extern "C" int mistralrs_v100_gguf_iq_matmul(const GgufIqArgs* args, cudaStream_t stream) {
    const uint64_t count=uint64_t(args->tokens)*args->topk*args->n;
    iq_matmul<<<(count+kWarps-1)/kWarps,kThreads,0,stream>>>(*args);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_gguf_iq_embedding(const GgufIqArgs* args, cudaStream_t stream) {
    const uint64_t count=uint64_t(args->tokens)*args->k;
    iq_embedding<<<(count+kThreads-1)/kThreads,kThreads,0,stream>>>(*args);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_gguf_iq_dequant(const GgufIqArgs* args,int start,int rows,cudaStream_t stream){
    const uint64_t count=uint64_t(rows)*args->k;
    iq_dequant<<<(count+kThreads-1)/kThreads,kThreads,0,stream>>>(*args,start,rows);
    return int(cudaGetLastError());
}

namespace {
// Fused routed-expert decode of a few tokens: gate and up of every route in one launch with silu(gate) * up as its
// epilogue, then down with the weighted route sum and the gated shared expert, both over the row-tiled planes of
// iq_expert_gemv and iq_mma. Epilogue roundings follow the unfused ops, as nvfp4_moe_gate_up / down_reduce do.
constexpr int kMoeMaxTokens = 8;
constexpr int kMoeMaxTopk = 16;
constexpr int kSuperBlock = 256;
constexpr int kQ2_0Block = 64;
constexpr int kQ2_0Bytes = 18;
constexpr int kXVector = 8;
// Virtual warps of the shared gate dot: a fixed count keeps its f32 order independent of the block size.
constexpr int kSharedGateWarps = 32;
// Dynamic shared memory a launch may use without opting in.
constexpr size_t kDefaultSharedBytes = 48*1024;
// The most shared memory one SM70 block can opt into, static and dynamic together.
constexpr size_t kOptInSharedBytes = 96*1024;

struct GgufMoeArgs {
    const half* x;
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    const uint32_t* ids;
    const float* topk_weights;
    const half* shared_out;
    const half* shared_gate_weight;
    float* shared_gate;
    half* act;
    half* out;
    uint64_t gate_row_bytes;
    uint64_t down_row_bytes;
    int gate_type, down_type, down_column_offset, tokens, topk, hidden, inter;
};

__device__ __forceinline__ float silu_f(float v) { return v / (1.0f + __expf(-v)); }

// Eight consecutive f16 activations from a 16-byte aligned address.
__device__ __forceinline__ void load_x8(const half* x,float (&v)[kXVector]) {
    const uint4 packed=*reinterpret_cast<const uint4*>(x);
    const half2* h=reinterpret_cast<const half2*>(&packed);
#pragma unroll
    for(int i=0;i<kXVector/2;++i) {
        const float2 f=__half22float2(h[i]);
        v[2*i]=f.x;
        v[2*i+1]=f.y;
    }
}

// gemv_term with the activation already in a register.
__device__ __forceinline__ float moe_term(float x,float coefficient,float sum) {
    return fmaf(x,__half2float(__float2half_rn(coefficient)),sum);
}

// The lattice codebook of a gate/up format as 32-bit words in shared memory; IQ4_XS reads kIq4 instead.
template<int Type> struct ExpertBook { static constexpr int kOffset=0, kWords=0; };
template<> struct ExpertBook<18> { static constexpr int kOffset=kIq3XxsGrid, kWords=256; };
template<> struct ExpertBook<21> { static constexpr int kOffset=kIq3SGrid, kWords=512; };
template<> struct ExpertBook<22> { static constexpr int kOffset=kIq2SGrid, kWords=2048; };

template<int Type>
__device__ __forceinline__ void stage_book(uint32_t* book) {
    for(int i=threadIdx.x;i<ExpertBook<Type>::kWords;i+=blockDim.x) {
        book[i]=*reinterpret_cast<const uint32_t*>(iq_codebooks+ExpertBook<Type>::kOffset+4*i);
    }
}

// A decoded weight is the f16 rounding of d * m * g (m the block's integer scale factor, g the grid value, a power of two
// folded in), as the f32 product is exact; the packed form below rounds the same exact product once. 1024 + g is an exact
// f16 (0x64gg), the fused multiply-add by m/2^s then cancels the 1024 and leaves g * m / 2^s, and multiplying by d rounds once.
constexpr uint32_t kHalfExponentBytes = 0x64646464u;
constexpr uint32_t kHalf1024Pair = 0x64006400u;
constexpr uint32_t kHalfSignPair = 0x80008000u;
// The sign byte S copied 15 bits up: bit e of the first copy and bit e + 1 of the second are 16 positions apart.
constexpr uint32_t kSignPairCopy = 0x8001u;

__device__ __forceinline__ half2 as_half2(uint32_t bits) { return *reinterpret_cast<const half2*>(&bits); }
__device__ __forceinline__ uint32_t as_bits(half2 pair) { return *reinterpret_cast<const uint32_t*>(&pair); }

// m (below 1024) in both halves, exact.
__device__ __forceinline__ half2 splat_count(int m) {
    return __hsub2(as_half2(kHalf1024Pair | (uint32_t(m) * 0x00010001u)),as_half2(kHalf1024Pair));
}

// m / 2^kShift and -1024 m / 2^kShift, both halves each.
struct LatticeScale {
    half2 factor;
    half2 bias;
};

template<int kShift>
__device__ __forceinline__ LatticeScale lattice_scale(int m) {
    half2 factor=splat_count(m);
    if(kShift>0) factor=__hmul2(factor,as_half2(kShift==2 ? 0x34003400u : 0x30003000u));
    return {factor,__hmul2(factor,as_half2(0xe400e400u))};
}

// Two grid values (bytes 2 * pair, 2 * pair + 1 of the word) times the scale and d, rounded once.
__device__ __forceinline__ uint32_t lattice_pair(uint32_t word,int pair,const LatticeScale& scale,half2 d) {
    const uint32_t biased=__byte_perm(word,kHalfExponentBytes,pair ? 0x5342 : 0x5140);
    return as_bits(__hmul2(__hfma2(as_half2(biased),scale.factor,scale.bias),d));
}

// acc0 += x0 * c0 and acc1 += x1 * c1 for the two f16 halves of `coefficients`, negated where S has bit e (half 0) and
// e + 1 (half 1) set; `copies` is S * kSignPairCopy.
__device__ __forceinline__ void signed_pair(int bit,uint32_t coefficients,uint32_t copies,float x0,float x1,float& acc0,float& acc1) {
    const uint32_t flipped=coefficients^((copies<<(15-bit))&kHalfSignPair);
    const float2 c=__half22float2(as_half2(flipped));
    acc0=fmaf(x0,c.x,acc0);
    acc1=fmaf(x1,c.y,acc1);
}

// One superblock of one lane's row, with the coefficients, slots and order of the matching *Gemv::accumulate.
template<int Type> struct ExpertRows;

template<> struct ExpertRows<21> {
    static constexpr int kBytes=kIq3SBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const uint32_t* book,const half* x,float (&acc)[kGemvAccumulators]) {
        const half2 d=__half2half2(__ushort_as_half(word16(b,0)));
#pragma unroll 2
        for(int group=0;group<8;++group) {
            const int local=(b[106+group/2]>>(4*(group%2)))&15;
            const LatticeScale scale=lattice_scale<0>(1+2*local);
            const int high=b[66+group];
#pragma unroll
            for(int octet=0;octet<4;++octet) {
                const uint32_t copies=uint32_t(b[74+group*4+octet])*kSignPairCopy;
                float xv[kXVector];
                load_x8(x+group*32+octet*8,xv);
#pragma unroll
                for(int part=0;part<2;++part) {
                    const uint32_t word=book[b[2+group*8+octet*2+part]|(((high>>(octet*2+part))&1)<<8)];
                    signed_pair(4*part,lattice_pair(word,0,scale,d),copies,xv[4*part],xv[4*part+1],acc[0],acc[1]);
                    signed_pair(4*part+2,lattice_pair(word,1,scale,d),copies,xv[4*part+2],xv[4*part+3],acc[2],acc[3]);
                }
            }
        }
    }
};

template<> struct ExpertRows<18> {
    static constexpr int kBytes=kIq3XxsBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const uint32_t* book,const half* x,float (&acc)[kGemvAccumulators]) {
        const half2 d=__half2half2(__ushort_as_half(word16(b,0)));
#pragma unroll 2
        for(int group=0;group<8;++group) {
            const uint32_t meta=word32(b,66+group*4);
            const LatticeScale scale=lattice_scale<2>(1+2*int(meta>>28));
#pragma unroll
            for(int octet=0;octet<4;++octet) {
                const uint32_t copies=signs((meta>>(7*octet))&127)*kSignPairCopy;
                float xv[kXVector];
                load_x8(x+group*32+octet*8,xv);
#pragma unroll
                for(int part=0;part<2;++part) {
                    const uint32_t word=book[b[2+group*8+octet*2+part]];
                    signed_pair(4*part,lattice_pair(word,0,scale,d),copies,xv[4*part],xv[4*part+1],acc[0],acc[1]);
                    signed_pair(4*part+2,lattice_pair(word,1,scale,d),copies,xv[4*part+2],xv[4*part+3],acc[2],acc[3]);
                }
            }
        }
    }
};

template<> struct ExpertRows<22> {
    static constexpr int kBytes=kIq2SBytes;
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const uint32_t* book,const half* x,float (&acc)[kGemvAccumulators]) {
        const half2 d=__half2half2(__ushort_as_half(word16(b,0)));
#pragma unroll 2
        for(int group=0;group<8;++group) {
            const int high=b[66+group];
            const int scales=b[74+group];
#pragma unroll
            for(int octet=0;octet<4;++octet) {
                const int index=b[2+group*4+octet]|(((high>>(2*octet))&3)<<8);
                const LatticeScale scale=lattice_scale<3>(1+2*((scales>>(4*(octet/2)))&15));
                const uint32_t copies=uint32_t(b[34+group*4+octet])*kSignPairCopy;
                float xv[kXVector];
                load_x8(x+group*32+octet*8,xv);
#pragma unroll
                for(int part=0;part<2;++part) {
                    const uint32_t word=book[2*index+part];
                    signed_pair(4*part,lattice_pair(word,0,scale,d),copies,xv[4*part],xv[4*part+1],acc[0],acc[1]);
                    signed_pair(4*part+2,lattice_pair(word,1,scale,d),copies,xv[4*part+2],xv[4*part+3],acc[2],acc[3]);
                }
            }
        }
    }
};

template<> struct ExpertRows<23> {
    static constexpr int kBytes=kIq4XsBytes;
    // Pairs of groups keep the slot a compile-time index; unrolling all eight overran the instruction cache (ncu:
    // no_instruction 8.6 cycles per issue, twice the IQ3_S time at one token).
    __device__ __forceinline__ static void accumulate(EncodedBlock b,const uint32_t*,const half* x,float (&acc)[kGemvAccumulators]) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
        const int high=word16(b,2);
#pragma unroll 1
        for(int pair=0;pair<4;++pair) {
#pragma unroll
            for(int odd=0;odd<2;++odd) {
                const int group=pair*2+odd;
                const int local=((b[4+pair]>>(4*odd))&15)|(((high>>(2*group))&3)<<4);
                const float scale=d*(local-32);
                float xv[4][kXVector];
#pragma unroll
                for(int v=0;v<4;++v) load_x8(x+group*32+v*kXVector,xv[v]);
#pragma unroll
                for(int lane=0;lane<16;++lane) {
                    const int byte=b[8+group*16+lane];
                    acc[odd]=moe_term(xv[lane/8][lane%8],scale*kIq4[byte&15],acc[odd]);
                    acc[2+odd]=moe_term(xv[2+lane/8][lane%8],scale*kIq4[byte>>4],acc[2+odd]);
                }
            }
        }
    }
};

// One staged block of a lane's expert down row times the route's activations.
template<int Type> struct DownRows;

// Both down formats hold 18 bytes per block, so one block of a 32-row tile stages through this many bytes.
constexpr int kDownRegion = 18*kWarp;
static_assert(kIq4NlBytes==18 && kQ2_0Bytes==18, "down formats stage one 18-byte block per row");
// Blocks of a route's K window staged per round. A TP4 rank's whole window (5 IQ4_NL or 3 Q2_0 blocks) takes one, so a
// warp waits on memory once instead of once per block (ncu: long scoreboard was the top down stall).
constexpr int kDownStageBlocks = 8;

// The row's K window starts `offset` values into its first block (a TP cut inside a 64-value Q2_0 block).
__host__ __device__ __forceinline__ int down_blocks(int type,int k,int offset) {
    return type==20 ? k/kIq4NlBlock : (offset+k+kQ2_0Block-1)/kQ2_0Block;
}

__host__ __device__ __forceinline__ int down_stage_blocks(int type,int k,int offset) {
    const int blocks=down_blocks(type,k,offset);
    return blocks<kDownStageBlocks ? blocks : kDownStageBlocks;
}

// Pairs of down weights as f16: a byte of IQ4_NL holds the values of columns j and j + 16, a nibble pair of Q2_0 two
// adjacent columns, so one shared word per byte (nibble pair) gives both multipliers and multiplying by d rounds once.
template<int Type> struct DownTable { static constexpr int kWords=1; };
template<> struct DownTable<20> { static constexpr int kWords=256; };
template<> struct DownTable<42> { static constexpr int kWords=16; };

__device__ __forceinline__ uint32_t half_pair_bits(int low,int high) {
    return as_bits(__halves2half2(__int2half_rn(low),__int2half_rn(high)));
}

template<int Type>
__device__ __forceinline__ void stage_down_table(uint32_t* table) {
    for(int i=threadIdx.x;i<DownTable<Type>::kWords;i+=blockDim.x) {
        if(Type==20) table[i]=half_pair_bits(kIq4[i&15],kIq4[i>>4]);
        else if(Type==42) table[i]=half_pair_bits((i&3)-1,((i>>2)&3)-1);
    }
}

template<> struct DownRows<20> {
    __device__ __forceinline__ static void accumulate(EncodedBlock b,int block,const half* x,int,int,const uint32_t* table,
                                                      float (&acc)[kGemvAccumulators]) {
        const half2 d=__half2half2(__ushort_as_half(word16(b,0)));
        float xv[4][kXVector];
#pragma unroll
        for(int v=0;v<4;++v) load_x8(x+block*kIq4NlBlock+v*kXVector,xv[v]);
#pragma unroll
        for(int lane=0;lane<16;++lane) {
            const float2 c=__half22float2(__hmul2(as_half2(table[b[2+lane]]),d));
            acc[lane%2]=fmaf(xv[lane/8][lane%8],c.x,acc[lane%2]);
            acc[2+lane%2]=fmaf(xv[2+lane/8][lane%8],c.y,acc[2+lane%2]);
        }
    }
};

template<> struct DownRows<42> {
    __device__ __forceinline__ static void accumulate(EncodedBlock b,int block,const half* x,int k,int offset,const uint32_t* table,
                                                      float (&acc)[kGemvAccumulators]) {
        const half2 d=__half2half2(__ushort_as_half(word16(b,0)));
#pragma unroll
        for(int octet=0;octet<kQ2_0Block/kXVector;++octet) {
            const int col=block*kQ2_0Block+octet*kXVector-offset;
            if(col<0 || col>=k) continue;
            float xv[kXVector];
            load_x8(x+col,xv);
            const int codes=b[2+octet*2]|(b[3+octet*2]<<8);
#pragma unroll
            for(int pair=0;pair<kXVector/2;++pair) {
                const float2 c=__half22float2(__hmul2(as_half2(table[(codes>>(4*pair))&15]),d));
                acc[(2*pair)%4]=fmaf(xv[2*pair],c.x,acc[(2*pair)%4]);
                acc[(2*pair+1)%4]=fmaf(xv[2*pair+1],c.y,acc[(2*pair+1)%4]);
            }
        }
    }
};

// A route's down dot for one lane's row: the K window's blocks staged kDownStageBlocks at a time, summed in block order.
template<int Type>
__device__ __forceinline__ float down_dot(const uint8_t* tile,uint4* staged,int stage_blocks,int lane,const half* x,
                                          int k,int offset,const uint32_t* table) {
    float acc[kGemvAccumulators]={};
    const int blocks=down_blocks(Type,k,offset);
    for(int first=0;first<blocks;first+=stage_blocks) {
        const int count=blocks-first<stage_blocks ? blocks-first : stage_blocks;
        const uint8_t* rows=stage_region(tile+uint64_t(first)*kDownRegion,count*kDownRegion,staged,lane);
        for(int i=0;i<count;++i)
            DownRows<Type>::accumulate(EncodedBlock{rows+i*kDownRegion,kWarp},first+i,x,k,offset,table,acc);
    }
    return ((acc[0]+acc[1])+acc[2])+acc[3];
}

__device__ __forceinline__ float dot8(const uint4& a,const uint4& b) {
    const half2* ha=reinterpret_cast<const half2*>(&a);
    const half2* hb=reinterpret_cast<const half2*>(&b);
    float acc=0.0f;
#pragma unroll
    for(int i=0;i<kXVector/2;++i) {
        const float2 fa=__half22float2(ha[i]);
        const float2 fb=__half22float2(hb[i]);
        acc=fmaf(fa.x,fb.x,acc);
        acc=fmaf(fa.y,fb.y,acc);
    }
    return acc;
}

// K superblocks per projection go to gate_up_split() warps, iq_expert_gemv's split, so both projections sum exactly as it
// does. Up to this many warps a CTA runs the gate and the up warps side by side (ncu at one token: 10 warps per SM left
// 70% of the issue slots idle); wider K walks gate and then up with the same warps, which keeps the register budget.
constexpr int kGateUpMaxWarps = 20;

__host__ __device__ __forceinline__ int gate_up_split(int hidden) {
    const int blocks=hidden/kSuperBlock;
    return blocks<kGemvMaxWarps ? blocks : kGemvMaxWarps;
}

// SMs of the current device, read once per process; the fused MoE launches pick their shape from it.
int sm_count() {
    static const int count=[] {
        int device=0;
        int value=0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&value,cudaDevAttrMultiProcessorCount,device);
        return value;
    }();
    return count;
}

// Side by side only while every CTA has an SM to itself: the doubled staging takes most of an SM's shared memory, and
// past one CTA per SM two of the narrower CTAs keep more warps resident (phase B: side by side -11..15% at one token,
// +1..9% at 2-8 tokens).
int gate_up_warps(int hidden,unsigned ctas) {
    const int split=gate_up_split(hidden);
    return 2*split<=kGateUpMaxWarps && ctas<=unsigned(sm_count()) ? 2*split : split;
}

// grid: (inter / 32, routes), block: gate_up_warps() warps. Block (0, t) of a call with a shared expert also forms
// token t's gate factor, sigmoid of the f16-rounded logit.
template<int Type>
__global__ void __launch_bounds__(kGateUpMaxWarps*kWarp,1) iq_moe_gate_up(GgufMoeArgs a) {
    extern __shared__ __align__(16) uint32_t moe_shared[];
    __shared__ float gate_part[kSharedGateWarps];
    const int warps=blockDim.x/kWarp;
    const int warp=threadIdx.x/kWarp;
    const int lane=threadIdx.x%kWarp;
    const int split=gate_up_split(a.hidden);
    const bool side_by_side=warps==2*split;
    constexpr int kRegion=ExpertRows<Type>::kBytes*kWarp;
    uint32_t* book=moe_shared;
    float* partial=reinterpret_cast<float*>(moe_shared+ExpertBook<Type>::kWords);
    uint4* staged=reinterpret_cast<uint4*>(partial+2*split*kWarp)+warp*(kRegion/int(sizeof(uint4)));
    stage_book<Type>(book);
    __syncthreads();
    const int route=blockIdx.y;
    const uint64_t row0=uint64_t(a.ids[route])*a.inter+blockIdx.x*kWarp;
    const uint64_t tile=row0/kWarp*a.gate_row_bytes*kWarp;
    const half* x=a.x+uint64_t(route/a.topk)*a.hidden;
    const bool forms_gate=a.shared_gate!=nullptr && blockIdx.x==0 && blockIdx.y<a.tokens;
#pragma unroll
    for(int projection=0;projection<2;++projection) {
        if(side_by_side && warp/split!=projection) continue;
        const int part=side_by_side ? warp%split : warp;
        const uint8_t* plane=(projection ? a.up : a.gate)+tile;
        float acc[kGemvAccumulators]={};
        for(int block=part;block<a.hidden/kSuperBlock;block+=split) {
            const uint8_t* row=stage_region(plane+uint64_t(block)*kRegion,kRegion,staged,lane);
            ExpertRows<Type>::accumulate(EncodedBlock{row,kWarp},book,x+block*kSuperBlock,acc);
        }
        partial[(projection*split+part)*kWarp+lane]=((acc[0]+acc[1])+acc[2])+acc[3];
    }
    if(forms_gate) {
        const uint4* xs=reinterpret_cast<const uint4*>(a.x+uint64_t(blockIdx.y)*a.hidden);
        const uint4* ws=reinterpret_cast<const uint4*>(a.shared_gate_weight);
        for(int w=warp;w<kSharedGateWarps;w+=warps) {
            float g=0.0f;
            for(int v=w*kWarp+lane;v<a.hidden/kXVector;v+=kSharedGateWarps*kWarp) g+=dot8(__ldg(ws+v),__ldg(xs+v));
#pragma unroll
            for(int offset=kWarp/2;offset>0;offset/=2) g+=__shfl_xor_sync(0xffffffffu,g,offset);
            if(lane==0) gate_part[w]=g;
        }
    }
    __syncthreads();
    if(warp!=0) return;
    float g=partial[lane];
    float u=partial[split*kWarp+lane];
    for(int w=1;w<split;++w) {
        g+=partial[w*kWarp+lane];
        u+=partial[(split+w)*kWarp+lane];
    }
    const half gh=__float2half_rn(g);
    const half uh=__float2half_rn(u);
    const half act=__float2half_rn(silu_f(__half2float(gh)));
    a.act[uint64_t(route)*a.inter+blockIdx.x*kWarp+lane]=__float2half_rn(__half2float(uh)*__half2float(act));
    if(forms_gate && lane==0) {
        float logit=0.0f;
        for(int i=0;i<kSharedGateWarps;++i) logit+=gate_part[i];
        a.shared_gate[blockIdx.y]=1.0f/(1.0f+__expf(-__half2float(__float2half_rn(logit))));
    }
}

// grid: (hidden / 32, tokens), block: one warp per route slot. Each route's down output is rounded to f16 like the
// unfused gather, weighted and summed in slot order, then the gated shared expert output is added.
template<int Type>
__global__ void __launch_bounds__(kMoeMaxTopk*kWarp) iq_moe_down(GgufMoeArgs a,int stage_blocks) {
    extern __shared__ __align__(16) uint4 down_staged[];
    __shared__ float part[kMoeMaxTopk][kWarp];
    __shared__ uint32_t table[DownTable<Type>::kWords];
    stage_down_table<Type>(table);
    __syncthreads();
    const int lane=threadIdx.x%kWarp;
    const int slot=threadIdx.x/kWarp;
    const int token=blockIdx.y;
    const int route=token*a.topk+slot;
    const int col=blockIdx.x*kWarp+lane;
    const uint64_t row0=uint64_t(a.ids[route])*a.hidden+blockIdx.x*kWarp;
    uint4* staged=down_staged+slot*(stage_blocks*kDownRegion/int(sizeof(uint4)));
    const float v=down_dot<Type>(a.down+row0/kWarp*a.down_row_bytes*kWarp,staged,stage_blocks,lane,
                                 a.act+uint64_t(route)*a.inter,a.inter,a.down_column_offset,table);
    // Read after the main loop: held across it these would spill.
    float shared_value=0.0f;
    float gate=0.0f;
    if(slot==0 && a.shared_out!=nullptr) {
        shared_value=__half2float(a.shared_out[uint64_t(token)*a.hidden+col]);
        gate=a.shared_gate[token];
    }
    part[slot][lane]=a.topk_weights[route]*__half2float(__float2half_rn(v));
    __syncthreads();
    if(slot!=0) return;
    float total=0.0f;
    for(int i=0;i<a.topk;++i) total+=part[i][lane];
    if(a.shared_out!=nullptr) total=fmaf(gate,shared_value,total);
    a.out[uint64_t(token)*a.hidden+col]=__float2half_rn(total);
}

// A GLU's gate and up over one input, each of its own dense format: iq_dense_split for both projections at once.
struct GgufGluArgs {
    const uint8_t* weight[2];
    const half* input;
    half* output;
    uint32_t* split;
    uint64_t row_bytes[2];
    int type[2];
    int n, k, tokens;
};

constexpr int kGluSlice = kGemvMaxWarps*kGroupTokens*kWarp;

__host__ __device__ __forceinline__ int glu_warps(int type,int k) {
    const int blocks=k/(type==20 ? kIq4NlBlock : kKQuantBlock);
    return blocks<kGemvMaxWarps ? blocks : kGemvMaxWarps;
}

// One CTA's partials of one projection, as iq_dense_split computes them.
template<typename Format>
__device__ __forceinline__ void glu_partials(const GgufGluArgs& a,const uint8_t* weight,uint64_t row_bytes,int part,
                                             int parts,uint4* staged,float* partials,
                                             float (&sums)[kGemvAccumulators][kGroupTokens][kWarp]) {
    float acc[kGroupTokens]={};
    split_slots<Format>(weight+uint64_t(blockIdx.x)*row_bytes*kWarp,a.input,a.k,a.tokens,part,parts,staged,acc);
    combine_slots(acc,a.tokens,partials+part*kGroupTokens*kWarp,sums);
}

// grid: (tiles, max parts, 2), blockIdx.z picks gate or up and each sums exactly as iq_dense_split does on its own; the
// tile's last CTA of both writes f16(f16(up) * f16(silu(f16(gate)))) and clears the tile's counter.
__global__ void __launch_bounds__(kGemvAccumulators*kWarp) iq_dense_glu(GgufGluArgs a) {
    extern __shared__ __align__(16) uint4 glu_staged[];
    __shared__ float sums[kGemvAccumulators][kGroupTokens][kWarp];
    const int projection=blockIdx.z;
    const int part=blockIdx.y;
    const int lane=threadIdx.x%kWarp;
    const int tile=blockIdx.x;
    const int gate_warps=glu_warps(a.type[0],a.k);
    const int up_warps=glu_warps(a.type[1],a.k);
    const int parts=projection ? up_warps : gate_warps;
    if(part>=parts) return;
    uint32_t* counter=a.split+tile;
    float* gate_partials=reinterpret_cast<float*>(a.split+kSplitCounters)+uint64_t(tile)*2*kGluSlice;
    float* up_partials=gate_partials+kGluSlice;
    float* partials=projection ? up_partials : gate_partials;
    // Selects, not a runtime index into the parameter arrays: indexing them copies the struct to the stack.
    const uint8_t* weight=projection ? a.weight[1] : a.weight[0];
    const uint64_t row_bytes=projection ? a.row_bytes[1] : a.row_bytes[0];
    switch(projection ? a.type[1] : a.type[0]) {
    case 12: glu_partials<KQuantGemv<12>>(a,weight,row_bytes,part,parts,glu_staged,partials,sums); break;
    case 13: glu_partials<KQuantGemv<13>>(a,weight,row_bytes,part,parts,glu_staged,partials,sums); break;
    case 14: glu_partials<Q6KGemv>(a,weight,row_bytes,part,parts,glu_staged,partials,sums); break;
    case 18: glu_partials<Iq3XxsGemv>(a,weight,row_bytes,part,parts,glu_staged,partials,sums); break;
    case 20: glu_partials<Iq4NlGemv>(a,weight,row_bytes,part,parts,glu_staged,partials,sums); break;
    case 21: glu_partials<Iq3SGemv>(a,weight,row_bytes,part,parts,glu_staged,partials,sums); break;
    case 22: glu_partials<Iq2SGemv>(a,weight,row_bytes,part,parts,glu_staged,partials,sums); break;
    default: glu_partials<Iq4XsGemv>(a,weight,row_bytes,part,parts,glu_staged,partials,sums); break;
    }
    if(threadIdx.x>=kWarp) return;
    __threadfence();
    __syncwarp();
    uint32_t last=0;
    if(lane==0) last=atomicAdd(counter,1u)==uint32_t(gate_warps+up_warps-1);
    if(!__shfl_sync(0xffffffffu,last,0)) return;
    __threadfence();
    const int row=tile*kWarp+lane;
    for(int t=0;t<a.tokens;++t) {
        float g=__ldcg(gate_partials+t*kWarp+lane);
        for(int w=1;w<gate_warps;++w) g+=__ldcg(gate_partials+(w*kGroupTokens+t)*kWarp+lane);
        float u=__ldcg(up_partials+t*kWarp+lane);
        for(int w=1;w<up_warps;++w) u+=__ldcg(up_partials+(w*kGroupTokens+t)*kWarp+lane);
        if(row<a.n) {
            const half gh=__float2half_rn(g);
            const half uh=__float2half_rn(u);
            const half act=__float2half_rn(silu_f(__half2float(gh)));
            a.output[uint64_t(t)*a.n+row]=__float2half_rn(__half2float(uh)*__half2float(act));
        }
    }
    if(lane==0) *counter=0;
}

bool glu_type(int type) {
    return type==12 || type==13 || type==14 || type==18 || type==20 || type==21 || type==22 || type==23;
}

int glu_region_bytes(int type) {
    switch(type) {
    case 12: return kQ4KBytes*kWarp;
    case 13: return kQ5KBytes*kWarp;
    case 14: return kQ6Bytes*kWarp;
    case 18: return kIq3XxsBytes*kWarp;
    case 20: return kIq4NlBytes*kWarp;
    case 21: return kIq3SBytes*kWarp;
    case 22: return kIq2SBytes*kWarp;
    default: return kIq4XsBytes*kWarp;
    }
}

bool moe_gate_type(int type) { return type==18 || type==21 || type==22 || type==23; }
bool moe_down_type(int type) { return type==20 || type==42; }

// Lets `kernel` take every byte of shared memory an SM70 block may opt into besides its static part. Done once per
// kernel from a function-local static, so launches under graph capture never call it again.
template<typename Kernel>
cudaError_t allow_shared(Kernel* kernel,size_t static_bytes) {
    return cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(kOptInSharedBytes-static_bytes));
}

template<int Type>
int launch_moe_gate_up(const GgufMoeArgs& a,cudaStream_t stream) {
    constexpr size_t kStatic=kSharedGateWarps*sizeof(float);
    static_assert((ExpertBook<Type>::kWords+2*kGemvMaxWarps*kWarp)*sizeof(uint32_t)
                      +size_t(kGateUpMaxWarps)*ExpertRows<Type>::kBytes*kWarp+kStatic<=kOptInSharedBytes,
                  "the widest gate/up block fits the SM70 shared memory");
    const int split=gate_up_split(a.hidden);
    const int warps=gate_up_warps(a.hidden,unsigned(a.inter/kWarp)*unsigned(a.tokens*a.topk));
    const size_t smem=(ExpertBook<Type>::kWords+2*split*kWarp)*sizeof(uint32_t)
                      +size_t(warps)*ExpertRows<Type>::kBytes*kWarp;
    if(smem+kStatic>kDefaultSharedBytes) {
        static const cudaError_t allowed=allow_shared(iq_moe_gate_up<Type>,kStatic);
        if(allowed!=cudaSuccess) return int(allowed);
    }
    iq_moe_gate_up<Type><<<dim3(a.inter/kWarp,a.tokens*a.topk),warps*kWarp,smem,stream>>>(a);
    return int(cudaGetLastError());
}

template<int Type>
int launch_moe_down(const GgufMoeArgs& a,cudaStream_t stream) {
    constexpr size_t kStatic=kMoeMaxTopk*kWarp*sizeof(float)+DownTable<Type>::kWords*sizeof(uint32_t);
    static_assert(size_t(kMoeMaxTopk)*kDownStageBlocks*kDownRegion+kStatic<=kOptInSharedBytes,
                  "the widest down block fits the SM70 shared memory");
    // A whole window per round only while every CTA has an SM to itself; past that, one block per round keeps the
    // CTAs small enough for several to stay resident.
    const unsigned ctas=unsigned(a.hidden/kWarp)*unsigned(a.tokens);
    const int stage_blocks=ctas<=unsigned(sm_count()) ? down_stage_blocks(Type,a.inter,a.down_column_offset) : 1;
    const size_t smem=size_t(a.topk)*stage_blocks*kDownRegion;
    if(smem+kStatic>kDefaultSharedBytes) {
        static const cudaError_t allowed=allow_shared(iq_moe_down<Type>,kStatic);
        if(allowed!=cudaSuccess) return int(allowed);
    }
    iq_moe_down<Type><<<dim3(a.hidden/kWarp,a.tokens),a.topk*kWarp,smem,stream>>>(a,stage_blocks);
    return int(cudaGetLastError());
}
}

// Gate/up IQ3_XXS, IQ3_S, IQ2_S or IQ4_XS over whole superblocks, down IQ4_NL or Q2_0 (whose K window may start a
// whole number of 8-value groups into its first block), 32-row tiles, a few tokens.
extern "C" bool mistralrs_v100_gguf_moe_decode_supported(int gate_type,int down_type,int down_column_offset,int tokens,
                                                         int topk,int hidden,int inter) {
    return moe_gate_type(gate_type) && moe_down_type(down_type) && tokens>=1 && tokens<=kMoeMaxTokens && topk>=1
        && topk<=kMoeMaxTopk && hidden>0 && hidden%kSuperBlock==0 && inter>0 && inter%kWarp==0
        && (down_type==20 ? down_column_offset==0
                          : down_column_offset>=0 && down_column_offset<kQ2_0Block && down_column_offset%kXVector==0);
}

extern "C" int mistralrs_v100_gguf_moe_decode(const GgufMoeArgs* args,cudaStream_t stream) {
    const GgufMoeArgs& a=*args;
    if(!mistralrs_v100_gguf_moe_decode_supported(a.gate_type,a.down_type,a.down_column_offset,a.tokens,a.topk,a.hidden,
                                                 a.inter)
       || (a.shared_out!=nullptr && (a.shared_gate==nullptr || a.shared_gate_weight==nullptr)))
        return int(cudaErrorInvalidValue);
    int status;
    switch(a.gate_type) {
    case 18: status=launch_moe_gate_up<18>(a,stream); break;
    case 21: status=launch_moe_gate_up<21>(a,stream); break;
    case 22: status=launch_moe_gate_up<22>(a,stream); break;
    default: status=launch_moe_gate_up<23>(a,stream); break;
    }
    if(status) return status;
    return a.down_type==20 ? launch_moe_down<20>(a,stream) : launch_moe_down<42>(a,stream);
}

// Gate and up of one input, each Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S or IQ4_XS over whole blocks, a few
// tokens, as many 32-row tiles as half the split workspace holds; wide pairs of tensor-core formats also take IQ2_XXS and
// IQ2_XS.
extern "C" bool mistralrs_v100_gguf_glu_supported(int gate_type,int up_type,int n,int k,int tokens) {
    const auto whole=[k](int type) { return k%(type==20 ? kIq4NlBlock : kKQuantBlock)==0; };
    if(n<=0 || k<=0 || (n+kWarp-1)/kWarp>kSplitMaxTiles/2 || tokens<1 || tokens>kGroupTokens) return false;
    if(mma_dense_type(gate_type) && mma_dense_type(up_type) && mma_dense_shape(n,k,tokens)) return true;
    return glu_type(gate_type) && glu_type(up_type) && whole(gate_type) && whole(up_type);
}

extern "C" bool mistralrs_v100_gguf_glu_q4_chunks_supported(int gate_type,int up_type,int n,int k,int tokens) {
    return mistralrs_v100_gguf_glu_supported(gate_type,up_type,n,k,tokens)
        && mma_dense_type(gate_type) && mma_dense_type(up_type) && mma_dense_shape(n,k,tokens);
}

static int launch_dense_glu_mma(const GgufGluArgs& a,int chunk_mask,cudaStream_t stream) {
    const int tiles=(a.n+kWarp-1)/kWarp;
    const dense_mma::GluArgs m{{a.weight[0],a.weight[1]},a.input,a.output,a.split,{a.row_bytes[0],a.row_bytes[1]},
                               {a.type[0],a.type[1]},a.n,a.k,a.tokens,
                               mma_parts(tiles,a.k/dense_mma::kBlockK,true,kSplitMaxTiles/2),chunk_mask};
    return int(dense_mma::launch_glu(m,stream));
}

extern "C" int mistralrs_v100_gguf_glu_q4_chunks(const GgufGluArgs* args,int chunk_mask,cudaStream_t stream) {
    const GgufGluArgs& a=*args;
    if(!mistralrs_v100_gguf_glu_q4_chunks_supported(a.type[0],a.type[1],a.n,a.k,a.tokens)
       || a.split==nullptr || (chunk_mask&~3) || ((chunk_mask&1) && a.type[0]!=12)
       || ((chunk_mask&2) && a.type[1]!=12))
        return int(cudaErrorInvalidValue);
    return launch_dense_glu_mma(a,chunk_mask,stream);
}

extern "C" int mistralrs_v100_gguf_glu(const GgufGluArgs* args,cudaStream_t stream) {
    const GgufGluArgs& a=*args;
    if(!mistralrs_v100_gguf_glu_supported(a.type[0],a.type[1],a.n,a.k,a.tokens) || a.split==nullptr)
        return int(cudaErrorInvalidValue);
    if(mma_dense_type(a.type[0]) && mma_dense_type(a.type[1]) && mma_dense_shape(a.n,a.k,a.tokens)) {
        return launch_dense_glu_mma(a,0,stream);
    }
    const int gate_region=glu_region_bytes(a.type[0]);
    const int up_region=glu_region_bytes(a.type[1]);
    const int gate_warps=glu_warps(a.type[0],a.k);
    const int up_warps=glu_warps(a.type[1],a.k);
    const dim3 grid((a.n+kWarp-1)/kWarp,gate_warps>up_warps ? gate_warps : up_warps,2);
    iq_dense_glu<<<grid,kGemvAccumulators*kWarp,gate_region>up_region ? gate_region : up_region,stream>>>(a);
    return int(cudaGetLastError());
}

// tile-gemm begin
namespace wm = nvcuda::wmma;

namespace {
// Tensor-core tile GEMM over the row-tiled planes for more rows than the GEMVs take: the decode-once counterpart of
// iq_dense_gemv / iq_expert_gemv. A CTA decodes kTileN weight rows' slice of K into an F16 tile once (Format::decode,
// so every weight is exactly operand()) and multiplies it with kTileM activation rows on WMMA, accumulating in FP32.
// Routed experts take their rows gathered by expert from a counting sort (every tile belongs to one expert); a dense
// weight (no ids) takes the tokens in order. The two weight tiles of a CTA stage their K slice through shared memory
// in plane layout, and the four warps of a tile decode one accumulator slot each, as iq_dense_split does.
constexpr int kTileThreads = 256;
constexpr int kTileM = 64;
constexpr int kTileN = 2*kWarp;
constexpr int kTileK = 256;
// Pitch of the A and B tiles in halves; 264 keeps WMMA's 16-byte ldm rule and spreads the rows over banks.
constexpr int kTileLd = kTileK+8;
constexpr int kTileLdC = kTileN+4;
constexpr int kWmmaDim = 16;
constexpr int kTileVecHalves = 8;
constexpr uint32_t kNoRow = 0xffffffffu;
constexpr size_t kTileOperandBytes = size_t(kTileM)*kTileLd*sizeof(half);
static_assert(kTileThreads/kWarp==2*kGemvAccumulators,"two weight tiles of four slot warps");
static_assert(size_t(kTileM)*kTileLdC*sizeof(float)<=kTileOperandBytes,"the f32 output tile fits the A tile");

// Q2_0: 64 values per block, an f16 scale and 2-bit codes four to a byte, value d * (code - 1).
struct Q2_0Gemv {
    static constexpr int kBlock=kQ2_0Block;
    static constexpr int kBytes=kQ2_0Bytes;
    template<typename Visit>
    __device__ __forceinline__ static void decode(EncodedBlock b,Visit&& visit) {
        const float d=__half2float(__ushort_as_half(word16(b,0)));
#pragma unroll
        for(int byte=0;byte<16;++byte) {
            const int packed=b[2+byte];
#pragma unroll
            for(int code=0;code<4;++code) visit(byte*4+code,byte%4,d*float(((packed>>(2*code))&3)-1));
        }
    }
};

// Formats whose K window may start inside a block, as a TP cut of the K axis leaves it; the rest need whole blocks.
template<typename Format> struct TileWindow { static constexpr bool kEnabled=false; };
template<> struct TileWindow<Q2_0Gemv> { static constexpr bool kEnabled=true; };

// Blocks one K step reaches; a window that starts inside a block reaches one more.
template<typename Format>
__host__ __device__ constexpr int tile_step_blocks() { return kTileK/Format::kBlock+(TileWindow<Format>::kEnabled ? 1 : 0); }

// Bytes of one weight tile's blocks in a K step, in plane layout.
template<typename Format>
__host__ __device__ constexpr size_t tile_raw_bytes() { return size_t(tile_step_blocks<Format>())*Format::kBytes*kWarp; }

// I8 copy of a routed stack for the prefill GEMM, for the formats whose value is d * (L * k): d the block's f16 scale, L
// a factor per group of values and k a small integer, with L * k exact in f16 (IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S and Q2_0;
// IQ4_XS's L * k takes 12 bits). A weight row keeps a code k + kI8Bias per value and an f16 L and d per kI8Group values
// (IQ2_S: 16). f16(d * (L * k)) is the decode's f32 value rounded once, so the GEMM's operands match operand() bit for bit.
constexpr int kI8Bias = 128;
constexpr int kI8Group = 32;
constexpr int kI8Shift = 5;
constexpr int kI8NarrowShift = 4;
constexpr int kI8Words = kI8Group/4;
static_assert(kI8Group==1<<kI8Shift && kI8NarrowShift<kI8Shift,"a record covers at most one 32-value group");

// values(b, group, words, factor): the codes of values group * kI8Group .. +kI8Group of a block, four to a word, and the
// L of each half of them, in Format::decode's indexing.
template<typename Format> struct I8Decode { static constexpr bool kEnabled=false; };

// Four grid bytes of a codebook entry; the table is 16-byte aligned and the grids' entries are 4 or 8 bytes.
__device__ __forceinline__ uint32_t codebook_word(int offset) {
    return *reinterpret_cast<const uint32_t*>(iq_codebooks+offset);
}

// The codes of four grid magnitudes (each below kI8Bias) under the low four bits of `sign`, bit i for byte i: the
// multiply spreads bit i to bit 8 * i, and no byte carries or borrows.
__device__ __forceinline__ uint32_t i8_signed_word(uint32_t magnitudes,uint32_t sign) {
    const uint32_t negative=(((sign&15u)*0x00204081u)&0x01010101u)*0xffu;
    const uint32_t bias=kI8Bias*0x01010101u;
    return ((bias+magnitudes)&~negative)|((bias-magnitudes)&negative);
}

template<> struct I8Decode<Iq3XxsGemv> {
    static constexpr bool kEnabled=true;
    static constexpr int kShift=kI8Shift;
    __device__ __forceinline__ static void values(EncodedBlock b,int group,uint32_t (&words)[kI8Words],half (&factor)[2]) {
        const uint32_t meta=word32(b,66+group*4);
        factor[0]=factor[1]=__float2half_rn((0.5f+float(meta>>28))*0.5f);
#pragma unroll
        for(int octet=0;octet<4;++octet) {
            const uint32_t sign=signs((meta>>(7*octet))&127);
#pragma unroll
            for(int part=0;part<2;++part)
                words[octet*2+part]=i8_signed_word(codebook_word(kIq3XxsGrid+b[2+group*8+octet*2+part]*4),sign>>(4*part));
        }
    }
};

template<> struct I8Decode<Iq3SGemv> {
    static constexpr bool kEnabled=true;
    static constexpr int kShift=kI8Shift;
    __device__ __forceinline__ static void values(EncodedBlock b,int group,uint32_t (&words)[kI8Words],half (&factor)[2]) {
        const int local=(b[106+group/2]>>(4*(group%2)))&15;
        factor[0]=factor[1]=__float2half_rn(float(1+2*local));
        const int high=b[66+group];
#pragma unroll
        for(int octet=0;octet<4;++octet) {
            const uint32_t sign=b[74+group*4+octet];
#pragma unroll
            for(int part=0;part<2;++part) {
                const int index=b[2+group*8+octet*2+part]|(((high>>(octet*2+part))&1)<<8);
                words[octet*2+part]=i8_signed_word(codebook_word(kIq3SGrid+index*4),sign>>(4*part));
            }
        }
    }
};

template<> struct I8Decode<Iq2SGemv> {
    static constexpr bool kEnabled=true;
    static constexpr int kShift=kI8NarrowShift;
    __device__ __forceinline__ static void values(EncodedBlock b,int group,uint32_t (&words)[kI8Words],half (&factor)[2]) {
        const int high=b[66+group];
        const int scales=b[74+group];
        factor[0]=__float2half_rn((0.5f+float(scales&15))*0.25f);
        factor[1]=__float2half_rn((0.5f+float(scales>>4))*0.25f);
#pragma unroll
        for(int octet=0;octet<4;++octet) {
            const int index=b[2+group*4+octet]|(((high>>(2*octet))&3)<<8);
            const uint32_t sign=b[34+group*4+octet];
#pragma unroll
            for(int part=0;part<2;++part)
                words[octet*2+part]=i8_signed_word(codebook_word(kIq2SGrid+index*8+part*4),sign>>(4*part));
        }
    }
};

// The f16 d of a block: its first two bytes, except IQ1_M, which spreads it over the top nibbles of its four scale words.
template<typename Format>
__device__ __forceinline__ half i8_scale(EncodedBlock b) { return __ushort_as_half(word16(b,0)); }

template<>
__device__ __forceinline__ half i8_scale<Iq1MGemv>(EncodedBlock b) {
    const uint16_t a=word16(b,48),c=word16(b,50),e=word16(b,52),f=word16(b,54);
    return __ushort_as_half((a>>12)|((c>>8)&0xf0)|((e>>4)&0xf00)|(f&0xf000));
}

// IQ1_M is d * (L * k): L = (2 l + 1) / 8 per 16 values, k = 8 g + 8 delta in {-9,-7,-1,1,7,9}, code k + kI8Bias.
template<> struct I8Decode<Iq1MGemv> {
    static constexpr bool kEnabled=true;
    static constexpr int kShift=kI8NarrowShift;
    __device__ __forceinline__ static void values(EncodedBlock b,int group,uint32_t (&words)[kI8Words],half (&factor)[2]) {
#pragma unroll
        for(int half_group=0;half_group<2;++half_group) {
            const int pair=group*2+half_group;
            const int local=(word16(b,48+(pair/4)*2)>>(3*(pair%4)))&7;
            factor[half_group]=__float2half_rn(float(2*local+1)*0.125f);
        }
#pragma unroll
        for(int octet=0;octet<4;++octet) {
            const int global=group*4+octet;
            const int high=b[32+global/2]>>(4*(global%2));
            const int index=b[global]|((high&7)<<8);
            const uint32_t negative_delta=(high&8) ? 1u : 0u;
            // grid bytes are -1/0/1; each becomes 8 g + 8 delta + kI8Bias, the bias carrying the sign of delta
#pragma unroll
            for(int part=0;part<2;++part) {
                const uint32_t grid_word=codebook_word(kIq1Grid+index*8+part*4);
                const uint32_t negative=(grid_word>>7)&0x01010101u;
                const uint32_t positive=(grid_word&0x01010101u)^negative;
                const uint32_t bias=negative_delta ? 0x7f7f7f7fu : 0x81818181u;
                words[octet*2+part]=bias+(positive<<3)-(negative<<3);
            }
        }
    }
};

template<> struct I8Decode<Iq2XxsGemv> {
    static constexpr bool kEnabled=true;
    static constexpr int kShift=kI8Shift;
    __device__ __forceinline__ static void values(EncodedBlock b,int group,uint32_t (&words)[kI8Words],half (&factor)[2]) {
        const uint32_t meta=word32(b,6+group*8);
        factor[0]=factor[1]=__float2half_rn((0.5f+float(meta>>28))*0.25f);
#pragma unroll
        for(int octet=0;octet<4;++octet) {
            const uint32_t sign=signs((meta>>(7*octet))&127);
            const int index=b[2+group*8+octet];
#pragma unroll
            for(int part=0;part<2;++part)
                words[octet*2+part]=i8_signed_word(codebook_word(kIq2XxsGrid+index*8+part*4),sign>>(4*part));
        }
    }
};

template<> struct I8Decode<Iq2XsGemv> {
    static constexpr bool kEnabled=true;
    static constexpr int kShift=kI8NarrowShift;
    __device__ __forceinline__ static void values(EncodedBlock b,int group,uint32_t (&words)[kI8Words],half (&factor)[2]) {
        const int scales=b[66+group];
        factor[0]=__float2half_rn((0.5f+float(scales&15))*0.25f);
        factor[1]=__float2half_rn((0.5f+float(scales>>4))*0.25f);
#pragma unroll
        for(int octet=0;octet<4;++octet) {
            const uint16_t code=word16(b,2+(group*4+octet)*2);
            const uint32_t sign=signs(code>>9);
#pragma unroll
            for(int part=0;part<2;++part)
                words[octet*2+part]=i8_signed_word(codebook_word(kIq2XsGrid+(code&511)*8+part*4),sign>>(4*part));
        }
    }
};

template<> struct I8Decode<Iq4NlGemv> {
    static constexpr bool kEnabled=true;
    static constexpr int kShift=kI8Shift;
    // kIq4 + kI8Bias, four entries to a word.
    static constexpr uint32_t kCodes0=0x3f2d1801u;
    static constexpr uint32_t kCodes1=0x766a5d4fu;
    static constexpr uint32_t kCodes2=0xa6998d81u;
    static constexpr uint32_t kCodes3=0xf1d9c5b5u;

    // The codes of four 4-bit indices, one per byte: a byte select from entries 0-7 and from 8-15 by the low three bits
    // (kept below 8, which would select the sign-replicate mode), then the one bit 3 picks.
    __device__ __forceinline__ static uint32_t codes(uint32_t indices) {
        const uint32_t low=indices&0x07070707u;
        const uint32_t nibbles=low|low>>4;
        const uint32_t selector=(nibbles&0xffu)|(nibbles>>8&0xff00u);
        const uint32_t upper=((indices>>3)&0x01010101u)*0xffu;
        return (__byte_perm(kCodes0,kCodes1,selector)&~upper)|(__byte_perm(kCodes2,kCodes3,selector)&upper);
    }

    __device__ __forceinline__ static void values(EncodedBlock b,int,uint32_t (&words)[kI8Words],half (&factor)[2]) {
        factor[0]=factor[1]=__float2half_rn(1.0f);
#pragma unroll
        for(int word=0;word<kI8Words/2;++word) {
            const uint32_t bytes=uint32_t(b[2+word*4])|uint32_t(b[3+word*4])<<8|uint32_t(b[4+word*4])<<16
                                 |uint32_t(b[5+word*4])<<24;
            words[word]=codes(bytes&0x0f0f0f0fu);
            words[kI8Words/2+word]=codes(bytes>>4&0x0f0f0f0fu);
        }
    }
};

template<> struct I8Decode<Q2_0Gemv> {
    static constexpr bool kEnabled=true;
    static constexpr int kShift=kI8Shift;
    __device__ __forceinline__ static void values(EncodedBlock b,int group,uint32_t (&words)[kI8Words],half (&factor)[2]) {
        factor[0]=factor[1]=__float2half_rn(1.0f);
#pragma unroll
        for(int byte=0;byte<kI8Words;++byte) {
            const uint32_t packed=b[2+group*kI8Words+byte];
            words[byte]=((packed&3u)|(packed&0xcu)<<6|(packed&0x30u)<<12|(packed&0xc0u)<<18)+(kI8Bias-1)*0x01010101u;
        }
    }
};

struct TileShared {
    half* a;           // [kTileM][kTileLd] activation rows
    half* b;           // [kTileN][kTileLd] decoded weight rows
    uint8_t* raw;      // [2][raw bytes] the K step's blocks of the two weight tiles
    float* c;          // [kTileM][kTileLdC] output tile, over a
    uint32_t* row_in;  // [kTileM] activation row of each tile row, kNoRow past the segment
    uint32_t* row_out; // [kTileM] output row of each tile row
};

struct TileJob {
    uint32_t expert;
    uint32_t seg_begin;
    uint32_t seg_rows;
    int m_base;
    int n_base;
    int tiles_here; // 32-row weight tiles this CTA reads: 2, or 1 at the end of an odd tile count
    uint64_t first_tile;
};

using TileAcc = wm::fragment<wm::accumulator,kWmmaDim,kWmmaDim,kWmmaDim,float>;

// Which expert and rows a CTA owns; false for a grid position past the work. tile counts per expert come from
// iq_tile_starts, the last expert at or before `tile` owns it (an empty expert starts where the next one does).
__device__ __forceinline__ bool tile_locate(const GgufIqArgs& a,const uint32_t* offsets,const uint32_t* tile_starts,int tile,
                                            int n_block,TileJob& job) {
    job.n_base=n_block*kTileN;
    if(job.n_base>=a.n) return false;
    job.expert=0;
    job.seg_begin=0;
    job.seg_rows=uint32_t(a.tokens);
    job.m_base=tile*kTileM;
    if(offsets) {
        if(tile>=int(tile_starts[a.experts])) return false;
        int lo=0,hi=a.experts-1;
        while(lo<hi) {
            const int mid=(lo+hi+1)>>1;
            if(int(tile_starts[mid])<=tile) lo=mid;
            else hi=mid-1;
        }
        job.expert=uint32_t(lo);
        job.seg_begin=offsets[lo];
        job.seg_rows=offsets[lo+1]-offsets[lo];
        job.m_base=(tile-int(tile_starts[lo]))*kTileM;
    }
    if(job.m_base>=int(job.seg_rows)) return false;
    job.first_tile=(uint64_t(job.expert)*a.n+job.n_base)/kWarp;
    job.tiles_here=a.n-job.n_base>kWarp ? 2 : 1;
    return true;
}

__device__ __forceinline__ void tile_row_maps(const GgufIqArgs& a,const uint32_t* order,const TileJob& job,int tid,
                                              const TileShared& s) {
    if(tid>=kTileM) return;
    const uint32_t m=uint32_t(job.m_base+tid);
    uint32_t in=kNoRow,out=kNoRow;
    if(m<job.seg_rows) {
        if(order) {
            const uint32_t route=order[job.seg_begin+m];
            in=route/uint32_t(a.topk)*uint32_t(a.input_slots)+(a.input_slots==1 ? 0u : route%uint32_t(a.topk));
            out=route;
        } else {
            in=m;
            out=m;
        }
    }
    s.row_in[tid]=in;
    s.row_out[tid]=out;
}

struct TileStep {
    int first_block;
    int blocks;
    int skip; // values of the first block before the step's first column
};

template<typename Format>
__device__ __forceinline__ TileStep tile_step(const GgufIqArgs& a,int k0,int ks) {
    const int start=(TileWindow<Format>::kEnabled ? a.column_offset : 0)+k0;
    const int first=start/Format::kBlock;
    return {first,(start+ks-1)/Format::kBlock-first+1,start%Format::kBlock};
}

// The K step's blocks of both weight tiles, 16 bytes per thread per load.
template<typename Format>
__device__ __forceinline__ void tile_stage_raw(const GgufIqArgs& a,const TileJob& job,int first_block,int blocks,int tid,
                                               const TileShared& s) {
    const int vectors=blocks*Format::kBytes*kWarp/int(sizeof(uint4));
    for(int t=0;t<job.tiles_here;++t) {
        const uint4* source=reinterpret_cast<const uint4*>(a.weight+(job.first_tile+t)*a.row_bytes*kWarp
                                                           +uint64_t(first_block)*Format::kBytes*kWarp);
        uint4* target=reinterpret_cast<uint4*>(s.raw+t*tile_raw_bytes<Format>());
        for(int i=tid;i<vectors;i+=kTileThreads) target[i]=__ldcs(source+i);
    }
}

// The step's slice [k0, k0 + ks) of every activation row; rows past the segment are zero.
__device__ __forceinline__ void tile_load_a(const GgufIqArgs& a,int k0,int ks,int tid,const TileShared& s) {
    const int row_vectors=ks/kTileVecHalves;
    for(int v=tid;v<kTileM*row_vectors;v+=kTileThreads) {
        const int row=v/row_vectors;
        const int vec=v%row_vectors;
        uint4 value=make_uint4(0,0,0,0);
        if(s.row_in[row]!=kNoRow)
            value=*reinterpret_cast<const uint4*>(a.input+uint64_t(s.row_in[row])*a.k+k0+vec*kTileVecHalves);
        *reinterpret_cast<uint4*>(s.a+row*kTileLd+vec*kTileVecHalves)=value;
    }
}

// One accumulator slot of a row's staged blocks into its row of the B tile, the columns [0, ks) of the K window.
template<typename Format,int kSlot>
__device__ __forceinline__ void tile_decode_slot(const uint8_t* raw,const TileStep& step,int ks,half* row) {
    for(int j=0;j<step.blocks;++j) {
        const int base=j*Format::kBlock-step.skip;
        Format::decode(EncodedBlock{raw+j*Format::kBytes*kWarp,kWarp},[row,base,ks](int col,int slot,float value) {
            if(slot!=kSlot) return;
            if constexpr(TileWindow<Format>::kEnabled) {
                if(base+col<0 || base+col>=ks) return;
            }
            row[base+col]=__float2half_rn(value);
        });
    }
}

// Warp w decodes slot w % 4 of the 32 rows of weight tile w / 4; a missing second tile reads as zeros.
template<typename Format>
__device__ __forceinline__ void tile_decode(const TileJob& job,const TileStep& step,int ks,int tid,const TileShared& s) {
    const int warp=tid/kWarp;
    const int lane=tid%kWarp;
    const int t=warp/kGemvAccumulators;
    const int slot=warp%kGemvAccumulators;
    half* row=s.b+(t*kWarp+lane)*kTileLd;
    if(t>=job.tiles_here) {
        for(int col=slot;col<ks;col+=kGemvAccumulators) row[col]=__float2half_rn(0.0f);
        return;
    }
    const uint8_t* raw=s.raw+t*tile_raw_bytes<Format>()+lane;
    switch(slot) {
    case 0: tile_decode_slot<Format,0>(raw,step,ks,row); break;
    case 1: tile_decode_slot<Format,1>(raw,step,ks,row); break;
    case 2: tile_decode_slot<Format,2>(raw,step,ks,row); break;
    default: tile_decode_slot<Format,3>(raw,step,ks,row); break;
    }
}

// Warp w owns rows 16 * (w / 2) .. +16 and columns 32 * (w % 2) .. +32 of the output tile.
__device__ __forceinline__ void tile_mma(TileAcc& acc0,TileAcc& acc1,const TileShared& s,int ks,int warp) {
    const int warp_m=warp/2;
    const int warp_n=warp%2;
    for(int kk=0;kk<ks;kk+=kWmmaDim) {
        wm::fragment<wm::matrix_a,kWmmaDim,kWmmaDim,kWmmaDim,half,wm::row_major> fa;
        wm::fragment<wm::matrix_b,kWmmaDim,kWmmaDim,kWmmaDim,half,wm::col_major> fb;
        wm::load_matrix_sync(fa,s.a+warp_m*kWmmaDim*kTileLd+kk,kTileLd);
        wm::load_matrix_sync(fb,s.b+warp_n*2*kWmmaDim*kTileLd+kk,kTileLd);
        wm::mma_sync(acc0,fa,fb,acc0);
        wm::load_matrix_sync(fb,s.b+(warp_n*2+1)*kWmmaDim*kTileLd+kk,kTileLd);
        wm::mma_sync(acc1,fa,fb,acc1);
    }
}

__device__ __forceinline__ void tile_store_acc(const TileAcc& acc0,const TileAcc& acc1,const TileShared& s,int warp) {
    float* base=s.c+(warp/2)*kWmmaDim*kTileLdC+(warp%2)*2*kWmmaDim;
    wm::store_matrix_sync(base,acc0,kTileLdC,wm::mem_row_major);
    wm::store_matrix_sync(base+kWmmaDim,acc1,kTileLdC,wm::mem_row_major);
}

// Output [rows, n]: a routed row goes to its route's row, a dense row to its token's.
__device__ __forceinline__ void tile_write(const GgufIqArgs& a,const TileJob& job,int tid,const TileShared& s) {
    for(int i=tid;i<kTileM*kTileN;i+=kTileThreads) {
        const int row=i/kTileN;
        const int n=job.n_base+i%kTileN;
        const uint32_t out_row=s.row_out[row];
        if(out_row==kNoRow || n>=a.n) continue;
        const float sum=s.c[row*kTileLdC+i%kTileN];
        store_output(a,uint64_t(out_row)*a.n+n,sum);
    }
}

template<typename Format>
__global__ void __launch_bounds__(kTileThreads,1) iq_tile_gemm(GgufIqArgs a,const uint32_t* offsets,const uint32_t* order,
                                                               const uint32_t* tile_starts,int tile_base) {
    extern __shared__ __align__(128) uint8_t tile_dynamic[];
    __shared__ uint32_t row_in[kTileM];
    __shared__ uint32_t row_out[kTileM];
    TileJob job;
    if(!tile_locate(a,offsets,tile_starts,int(blockIdx.y)+tile_base,int(blockIdx.x),job)) return;
    const TileShared s{reinterpret_cast<half*>(tile_dynamic),
                       reinterpret_cast<half*>(tile_dynamic)+kTileM*kTileLd,
                       tile_dynamic+2*kTileOperandBytes,
                       reinterpret_cast<float*>(tile_dynamic),
                       row_in,
                       row_out};
    const int tid=threadIdx.x;
    const int warp=tid/kWarp;
    TileAcc acc0,acc1;
    wm::fill_fragment(acc0,0.0f);
    wm::fill_fragment(acc1,0.0f);
    tile_row_maps(a,order,job,tid,s);
    __syncthreads();
    for(int k0=0;k0<a.k;k0+=kTileK) {
        const int ks=a.k-k0<kTileK ? a.k-k0 : kTileK;
        const TileStep step=tile_step<Format>(a,k0,ks);
        tile_stage_raw<Format>(a,job,step.first_block,step.blocks,tid,s);
        tile_load_a(a,k0,ks,tid,s);
        __syncthreads();
        tile_decode<Format>(job,step,ks,tid,s);
        __syncthreads();
        tile_mma(acc0,acc1,s,ks,warp);
        __syncthreads();
    }
    tile_store_acc(acc0,acc1,s,warp);
    __syncthreads();
    tile_write(a,job,tid,s);
}

// A K step (kTileK values) of the 32 weight rows of one tile as F16. Each weight is Format::decode's value rounded once,
// which is operand(); the four warps of a CTA decode one accumulator slot each from the step's blocks staged in plane
// layout.
constexpr int kDequantThreads = kGemvAccumulators*kWarp;

// Where slab row r, column c of an F16 copy goes: (r / block_rows) * block_stride + c * ld + r % block_rows. The prefill
// HGEMM reads one column-major block (block_rows = ld = the slab's rows); the expert GEMM reads one [k, n] block per
// expert, so the K rows of a weight tile stay n halves apart.
struct F16Layout {
    int block_rows;
    uint64_t block_stride;
    uint64_t ld;
};

__host__ __device__ inline F16Layout column_major_layout(int rows) { return {rows,0,uint64_t(rows)}; }

__host__ __device__ inline F16Layout expert_layout(int n,int k) { return {n,uint64_t(n)*uint64_t(k),uint64_t(n)}; }

__host__ __device__ inline uint64_t layout_row(const F16Layout& l,int row) {
    return uint64_t(row/l.block_rows)*l.block_stride+uint64_t(row%l.block_rows);
}

template<typename Format,int kSlot>
__device__ __forceinline__ void dequant_slot(const uint8_t* raw,const TileStep& step,int ks,half* column0,uint64_t ld) {
    for(int j=0;j<step.blocks;++j) {
        const int base=j*Format::kBlock-step.skip;
        Format::decode(EncodedBlock{raw+j*Format::kBytes*kWarp,kWarp},[column0,ld,base,ks](int col,int slot,float value) {
            if(slot!=kSlot) return;
            if constexpr(TileWindow<Format>::kEnabled) {
                if(base+col<0 || base+col>=ks) return;
            }
            column0[uint64_t(base+col)*ld]=__float2half_rn(value);
        });
    }
}

template<typename Format>
__device__ __forceinline__ void dequant_row(const uint8_t* raw,const TileStep& step,int ks,int slot,half* column0,
                                            uint64_t ld) {
    switch(slot) {
    case 0: dequant_slot<Format,0>(raw,step,ks,column0,ld); break;
    case 1: dequant_slot<Format,1>(raw,step,ks,column0,ld); break;
    case 2: dequant_slot<Format,2>(raw,step,ks,column0,ld); break;
    default: dequant_slot<Format,3>(raw,step,ks,column0,ld); break;
    }
}

// grid: (32-row tiles of the slab, K steps); `start` is the slab's first weight row (a multiple of 32), rows past
// the slab or the matrix are skipped.
template<typename Format>
__global__ void __launch_bounds__(kDequantThreads) iq_dequant_tiled(GgufIqArgs a,int start,int rows,F16Layout layout) {
    extern __shared__ __align__(16) uint8_t dequant_raw[];
    const int tid=threadIdx.x;
    const int slot=tid/kWarp;
    const int lane=tid%kWarp;
    const int k0=int(blockIdx.y)*kTileK;
    const int ks=a.k-k0<kTileK ? a.k-k0 : kTileK;
    const TileStep step=tile_step<Format>(a,k0,ks);
    const uint4* source=reinterpret_cast<const uint4*>(a.weight+(uint64_t(start/kWarp)+blockIdx.x)*a.row_bytes*kWarp
                                                       +uint64_t(step.first_block)*Format::kBytes*kWarp);
    uint4* target=reinterpret_cast<uint4*>(dequant_raw);
    for(int i=tid;i<step.blocks*Format::kBytes*kWarp/int(sizeof(uint4));i+=kDequantThreads) target[i]=__ldcs(source+i);
    __syncthreads();
    const int row=int(blockIdx.x)*kWarp+lane;
    if(row>=rows || start+row>=a.n) return;
    dequant_row<Format>(dequant_raw+lane,step,ks,slot,
                        static_cast<half*>(a.output)+layout_row(layout,row)+uint64_t(k0)*layout.ld,layout.ld);
}

// A group of experts' I8 copy: per expert a [k][n] block of codes (the F16 copy's expert_layout), then the factors L and
// the scales d of the records, [k >> shift][rows] halves each; `n` is one expert's rows.
struct I8Copy {
    uint8_t* codes;
    half* factors;
    half* scales;
    int rows;
    int shift;
    int n;
};

// Row pitch of the staged codes in words, odd so that the 32 rows of a word column lie on distinct banks.
constexpr int kI8StageWords = kTileK/4+1;
// Rows of one transposed 16-byte store; the two lanes of a k write its 32 rows' sector together.
constexpr int kI8TransposeRows = 16;

// Bytes j of four words, word i into byte i: a 4 x 4 byte transpose.
__device__ __forceinline__ void i8_transpose(const uint32_t (&rows)[4],uint32_t (&columns)[4]) {
    const uint32_t low01=__byte_perm(rows[0],rows[1],0x5140);
    const uint32_t low23=__byte_perm(rows[2],rows[3],0x5140);
    const uint32_t high01=__byte_perm(rows[0],rows[1],0x7362);
    const uint32_t high23=__byte_perm(rows[2],rows[3],0x7362);
    columns[0]=__byte_perm(low01,low23,0x5410);
    columns[1]=__byte_perm(low01,low23,0x7632);
    columns[2]=__byte_perm(high01,high23,0x5410);
    columns[3]=__byte_perm(high01,high23,0x7632);
}

// grid as iq_dequant_tiled's; warp w decodes the 32-value groups w, w + 4, ... of its lane's row in the K step into
// shared memory, then each thread transposes 4 k values of 16 rows into the expert's [k][n] block, so that a 16-byte
// store holds 16 rows of one k. The slab is whole experts of whole 32-row tiles, so a CTA's tile is in one expert.
template<typename Format>
__global__ void __launch_bounds__(kDequantThreads) iq_dequant_i8(GgufIqArgs a,int start,int rows,I8Copy copy) {
    static_assert(I8Decode<Format>::kEnabled,"the format has an I8 copy");
    extern __shared__ __align__(16) uint8_t dequant_raw[];
    __shared__ uint32_t staged[kWarp*kI8StageWords];
    const int tid=threadIdx.x;
    const int warp=tid/kWarp;
    const int lane=tid%kWarp;
    const int k0=int(blockIdx.y)*kTileK;
    const int ks=a.k-k0<kTileK ? a.k-k0 : kTileK;
    const int row0=int(blockIdx.x)*kWarp;
    if(row0>=rows) return;
    const TileStep step=tile_step<Format>(a,k0,ks);
    const uint4* source=reinterpret_cast<const uint4*>(a.weight+(uint64_t(start/kWarp)+blockIdx.x)*a.row_bytes*kWarp
                                                       +uint64_t(step.first_block)*Format::kBytes*kWarp);
    uint4* target=reinterpret_cast<uint4*>(dequant_raw);
    for(int i=tid;i<step.blocks*Format::kBytes*kWarp/int(sizeof(uint4));i+=kDequantThreads) target[i]=__ldcs(source+i);
    __syncthreads();
    const int row=row0+lane;
    for(int group=warp;group*kI8Group<ks;group+=kDequantThreads/kWarp) {
        const int position=step.skip+group*kI8Group;
        const EncodedBlock block{dequant_raw+(position/Format::kBlock)*Format::kBytes*kWarp+lane,kWarp};
        uint32_t words[kI8Words];
        half factor[2];
        I8Decode<Format>::values(block,position%Format::kBlock/kI8Group,words,factor);
#pragma unroll
        for(int w=0;w<kI8Words;++w) staged[lane*kI8StageWords+group*kI8Words+w]=words[w];
        const half d=i8_scale<Format>(block);
        const int k=k0+group*kI8Group;
#pragma unroll
        for(int part=0;part<kI8Group>>I8Decode<Format>::kShift;++part) {
            const uint64_t record=uint64_t((k>>I8Decode<Format>::kShift)+part)*copy.rows+row;
            copy.factors[record]=factor[part];
            copy.scales[record]=d;
        }
    }
    __syncthreads();
    const int expert=row0/copy.n;
    uint8_t* const codes=copy.codes+uint64_t(expert)*a.k*copy.n+(row0-expert*copy.n);
    for(int task=tid;task<ks/4*(kWarp/kI8TransposeRows);task+=kDequantThreads) {
        const int quad=task/(kWarp/kI8TransposeRows);
        const int first=task%(kWarp/kI8TransposeRows)*kI8TransposeRows;
        uint32_t columns[kI8TransposeRows/4][4];
#pragma unroll
        for(int b=0;b<kI8TransposeRows/4;++b) {
            uint32_t words[4];
#pragma unroll
            for(int i=0;i<4;++i) words[i]=staged[(first+b*4+i)*kI8StageWords+quad];
            i8_transpose(words,columns[b]);
        }
#pragma unroll
        for(int j=0;j<4;++j)
            *reinterpret_cast<uint4*>(codes+uint64_t(k0+quad*4+j)*copy.n+first)=
                make_uint4(columns[0][j],columns[1][j],columns[2][j],columns[3][j]);
    }
}

// The CTA of grid slot `slot` and n-block `n_block` (n_tile columns) for the experts [first, last); false past the work.
__device__ __forceinline__ bool f16_locate(const GgufIqArgs& a,const uint32_t* offsets,const uint32_t* tile_starts,int first,
                                           int last,int slot,int n_block,int n_tile,TileJob& job) {
    job.n_base=n_block*n_tile;
    if(job.n_base>=a.n) return false;
    const int tile=int(tile_starts[first])+slot;
    if(tile>=int(tile_starts[last])) return false;
    int lo=first,hi=last-1;
    while(lo<hi) {
        const int mid=(lo+hi+1)>>1;
        if(int(tile_starts[mid])<=tile) lo=mid;
        else hi=mid-1;
    }
    job.expert=uint32_t(lo);
    job.seg_begin=offsets[lo];
    job.seg_rows=offsets[lo+1]-offsets[lo];
    job.m_base=(tile-int(tile_starts[lo]))*kTileM;
    return job.m_base<int(job.seg_rows);
}

// Routed experts from a copy of their weights. iq_tile_gemm decodes every weight once per 64 activation rows; here
// iq_dequant_tiled (F16) or iq_dequant_i8 (I8) decodes a group of experts once into the prefill slab (slab row 0 =
// expert `first`) and expert_wide_gemm multiplies it on tensor cores. A CTA owns kTileM routed rows of one expert by
// kWideN columns, four warps of 32 x 80, so each B fragment feeds two MMAs and each A fragment five (16 x 32 warps loaded
// 1.5 fragments per MMA and waited on shared memory). K steps of kWideK in two shared buffers, the next step's global
// loads in flight while the current one is multiplied. The operands and the k order are iq_tile_gemm's, so the results
// are bit for bit the same.
constexpr int kWideThreads = 128;
constexpr int kWideN = 160;
constexpr int kWideK = 32;
constexpr int kWideWarpM = 32;
constexpr int kWideWarpN = 80;
constexpr int kWideFragsM = kWideWarpM/kWmmaDim;
constexpr int kWideFragsN = kWideWarpN/kWmmaDim;
constexpr int kWideLdA = kWideK+8;
constexpr int kWideLdC = kWideN+4;
// Pitch of a warp's staged 16 x 16 output fragment in the short loop: 8-column reads of its 16 rows by a warp are
// conflict-free.
constexpr int kWideFragLdC = kWmmaDim+4;
// The short loop's last n-block: 16 x 80 f32 of a warp at this pitch, read in four-column pieces.
constexpr int kWideWarpLdC = kWideWarpN+4;
constexpr int kWidePieceFloats = 4;
constexpr int kWideWarpPieces = kWideWarpN/kWidePieceFloats;
constexpr int kWideARowVectors = kWideK/kTileVecHalves;
constexpr int kWideBRowVectors = kWideN/kTileVecHalves;
constexpr int kWideBLoads = kWideK*kWideBRowVectors/kWideThreads;
constexpr size_t kWideABytes = size_t(kTileM)*kWideLdA*sizeof(half);
static_assert(kTileM==2*kWideWarpM && kWideN==2*kWideWarpN && kWideThreads==4*kWarp,"four warps tile the CTA");
static_assert(kTileM*kWideARowVectors%kWideThreads==0 && kWideK*kWideBRowVectors%kWideThreads==0,"whole loads per thread");

// High bytes of f16 1024, so that 0x64xx is 1024 + xx; and f16 -1152 = -(1024 + kI8Bias), twice.
constexpr uint32_t kI8Exponents = 0x64646464u;
constexpr uint32_t kI8NegatedBias = 0xe480e480u;

using WideAcc = TileAcc[kWideFragsM][kWideFragsN];

__device__ __forceinline__ uint32_t pack_half2(float low,float high) {
    const half2 pair=__halves2half2(__float2half_rn(low),__float2half_rn(high));
    return *reinterpret_cast<const uint32_t*>(&pair);
}

// Operands of 8 columns at one k from their codes, factors L and scales d: (1024 + code) - 1152 is the code's value k,
// k * L is exact, and the product with d rounds once.
__device__ __forceinline__ uint4 i8_operands(uint2 codes,uint4 factors,uint4 scales) {
    const uint32_t negated=kI8NegatedBias;
    const uint32_t words[2]={codes.x,codes.y};
    const uint32_t l[4]={factors.x,factors.y,factors.z,factors.w};
    const uint32_t d[4]={scales.x,scales.y,scales.z,scales.w};
    uint32_t out[4];
#pragma unroll
    for(int i=0;i<4;++i) {
        const uint32_t biased=__byte_perm(words[i/2],kI8Exponents,i%2 ? 0x4342 : 0x4140);
        const half2 k=__hadd2(*reinterpret_cast<const half2*>(&biased),*reinterpret_cast<const half2*>(&negated));
        const half2 value=__hmul2(__hmul2(k,*reinterpret_cast<const half2*>(&l[i])),*reinterpret_cast<const half2*>(&d[i]));
        out[i]=*reinterpret_cast<const uint32_t*>(&value);
    }
    return make_uint4(out[0],out[1],out[2],out[3]);
}

// A thread's 16-byte loads of the K step's gathered activation rows.
template<int kThreads>
struct ALoads {
    static constexpr int kCount=kTileM*kWideARowVectors/kThreads;
    uint4 a[kCount];
};

template<int kThreads>
__device__ __forceinline__ void prefetch_a(const GgufIqArgs& a,const uint32_t* row_in,int k0,int ks,int tid,
                                           ALoads<kThreads>& p) {
#pragma unroll
    for(int i=0;i<ALoads<kThreads>::kCount;++i) {
        const int v=tid+i*kThreads;
        const int row=v/kWideARowVectors;
        const int vec=v%kWideARowVectors;
        uint4 value=make_uint4(0,0,0,0);
        if(row_in[row]!=kNoRow && vec*kTileVecHalves<ks)
            value=*reinterpret_cast<const uint4*>(a.input+uint64_t(row_in[row])*a.k+k0+vec*kTileVecHalves);
        p.a[i]=value;
    }
}

template<int kThreads>
__device__ __forceinline__ void store_a(const ALoads<kThreads>& p,int tid,uint8_t* stage) {
    half* sa=reinterpret_cast<half*>(stage);
#pragma unroll
    for(int i=0;i<ALoads<kThreads>::kCount;++i) {
        const int v=tid+i*kThreads;
        *reinterpret_cast<uint4*>(sa+(v/kWideARowVectors)*kWideLdA+(v%kWideARowVectors)*kTileVecHalves)=p.a[i];
    }
}

// The I8 records of a K step of kColumns columns staged in shared memory, [factors | scales][part][kColumns] halves (part:
// the step's second 16-value group under IQ2_S), one 16-byte load of 8 columns' factors or scales per thread below this
// count.
template<int kColumns>
__device__ __forceinline__ int i8_side_vectors(int shift) { return 2*(kWideK>>shift)*(kColumns/kTileVecHalves); }

// Factors (plane 0) or scales of 8 columns from `vector`'s place in the staged layout: plane, part, column.
template<int kColumns>
__device__ __forceinline__ void i8_side_place(int vector,int shift,int& plane,int& part,int& column) {
    const int per_plane=(kWideK>>shift)*(kColumns/kTileVecHalves);
    plane=vector/per_plane;
    part=vector%per_plane/(kColumns/kTileVecHalves);
    column=vector%(kColumns/kTileVecHalves)*kTileVecHalves;
}

// The operands of a thread's I8 load (8 columns from `column` at k row `step` of the K step) from its codes and the
// staged records.
template<int kColumns>
__device__ __forceinline__ uint4 i8_rebuild(uint2 codes,const uint8_t* side,int shift,int step,int column) {
    const half* planes=reinterpret_cast<const half*>(side);
    const int part=step>>shift;
    return i8_operands(codes,*reinterpret_cast<const uint4*>(planes+part*kColumns+column),
                       *reinterpret_cast<const uint4*>(planes+((kWideK>>shift)+part)*kColumns+column));
}

// The B operand of expert_wide_gemm. Per K step `load` issues a thread's global loads of the kWideN columns from
// `origin` (origin() of the CTA's expert and n-block), `convert` turns them into operands (with kConvertHalfway halfway
// through the current step's MMAs, where the rebuild overlaps tensor work, else just before the store) and `store` puts
// them in the row-major [k][kLdB] tile after the A rows of the stage, `fragment` being the WMMA load address of k row
// kk, column n. With kSide, `load_side` and `store_side` stage a K step's per-column data in a kSideBytes buffer two
// steps ahead, which `convert` reads. kShortLoop picks the kernel body: wide_long_k for these, wide_short_k for the
// short-K sources below.
// F16 copy, [k, n] blocks per expert: 16-byte loads of 8 columns.
template<int kLdB_>
struct F16Wide {
    static constexpr int kLdB=kLdB_;
    static constexpr size_t kBytes=size_t(kWideK)*kLdB*sizeof(half);
    static constexpr bool kShortLoop=false;
    static constexpr bool kSide=false;
    static constexpr size_t kSideBytes=0;
    static constexpr bool kConvertHalfway=false;
    using Layout=wm::row_major;
    using Origin=uint64_t;
    struct Loads { uint4 b[kWideBLoads]; };
    struct Side {};
    const half* weights;
    F16Layout layout;

    __device__ __forceinline__ Origin origin(const GgufIqArgs& a,int expert,int n_base) const {
        return layout_row(layout,expert*a.n+n_base);
    }
    __device__ __forceinline__ void load(const GgufIqArgs& a,Origin column,int n_base,int k0,int ks,int tid,
                                         Loads& p) const {
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) {
            const int v=tid+i*kWideThreads;
            const int step=v/kWideBRowVectors;
            const int vec=v%kWideBRowVectors;
            uint4 value=make_uint4(0,0,0,0);
            if(step<ks && n_base+vec*kTileVecHalves<a.n)
                value=*reinterpret_cast<const uint4*>(weights+uint64_t(k0+step)*layout.ld+column+vec*kTileVecHalves);
            p.b[i]=value;
        }
    }
    __device__ __forceinline__ void convert(Loads&,const uint8_t*,int) const {}
    __device__ __forceinline__ void store(const Loads& p,int tid,uint8_t* stage) const {
        half* sb=reinterpret_cast<half*>(stage+kWideABytes);
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) {
            const int v=tid+i*kWideThreads;
            *reinterpret_cast<uint4*>(sb+(v/kWideBRowVectors)*kLdB+(v%kWideBRowVectors)*kTileVecHalves)=p.b[i];
        }
    }
    __device__ __forceinline__ static const half* fragment(const half* sb,int kk,int n) { return sb+kk*kLdB+n; }
};

// I8 copy: 8 codes of one k row per load from the expert's [k][n] block, in the F16 loads' order, rebuilt into the same
// tile. Every K step is whole (the I8 copy needs K % kI8Group == 0).
template<int kLdB_,bool kConvertHalfway_>
struct I8Wide {
    static constexpr int kLdB=kLdB_;
    static constexpr size_t kBytes=size_t(kWideK)*kLdB*sizeof(half);
    static constexpr bool kShortLoop=false;
    static constexpr bool kSide=true;
    static constexpr size_t kSideBytes=size_t(2*(kWideK/16))*kWideN*sizeof(half);
    static constexpr bool kConvertHalfway=kConvertHalfway_;
    using Layout=wm::row_major;
    struct Origin {
        uint64_t codes;
        uint64_t row;
    };
    struct Loads {
        uint2 codes[kWideBLoads];
        uint4 operands[kWideBLoads];
    };
    struct Side { uint4 vector; };
    I8Copy copy;

    __device__ __forceinline__ Origin origin(const GgufIqArgs& a,int expert,int n_base) const {
        return {uint64_t(expert)*a.k*a.n+n_base,uint64_t(expert)*a.n+n_base};
    }
    __device__ __forceinline__ void load(const GgufIqArgs& a,Origin o,int n_base,int k0,int,int tid,Loads& p) const {
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) {
            const int v=tid+i*kWideThreads;
            const int column=v%kWideBRowVectors*kTileVecHalves;
            p.codes[i]=make_uint2(0,0);
            if(n_base+column<a.n)
                p.codes[i]=*reinterpret_cast<const uint2*>(copy.codes+o.codes+uint64_t(k0+v/kWideBRowVectors)*a.n+column);
        }
    }
    __device__ __forceinline__ void load_side(const GgufIqArgs& a,Origin o,int n_base,int k0,int tid,Side& s) const {
        s.vector=make_uint4(0,0,0,0);
        if(tid>=i8_side_vectors<kWideN>(copy.shift)) return;
        int plane,part,column;
        i8_side_place<kWideN>(tid,copy.shift,plane,part,column);
        if(n_base+column<a.n)
            s.vector=*reinterpret_cast<const uint4*>((plane ? copy.scales : copy.factors)
                                                     +uint64_t((k0>>copy.shift)+part)*copy.rows+o.row+column);
    }
    __device__ __forceinline__ void store_side(const Side& s,int tid,uint8_t* side) const {
        if(tid<i8_side_vectors<kWideN>(copy.shift)) reinterpret_cast<uint4*>(side)[tid]=s.vector;
    }
    __device__ __forceinline__ void convert(Loads& p,const uint8_t* side,int tid) const {
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) {
            const int v=tid+i*kWideThreads;
            p.operands[i]=i8_rebuild<kWideN>(p.codes[i],side,copy.shift,v/kWideBRowVectors,
                                             v%kWideBRowVectors*kTileVecHalves);
        }
    }
    __device__ __forceinline__ void store(const Loads& p,int tid,uint8_t* stage) const {
        half* sb=reinterpret_cast<half*>(stage+kWideABytes);
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) {
            const int v=tid+i*kWideThreads;
            *reinterpret_cast<uint4*>(sb+(v/kWideBRowVectors)*kLdB+(v%kWideBRowVectors)*kTileVecHalves)=p.operands[i];
        }
    }
    __device__ __forceinline__ static const half* fragment(const half* sb,int kk,int n) { return sb+kk*kLdB+n; }
};

// When the short loop's next K step leaves a thread's registers: converted and stored after the current step's MMAs, or
// halfway through them, so that the second half of the MMAs holds no loads.
enum class WideHandoff { kAfter, kStoreHalfway };

// Threads per k row of a short-K B step: load i of a thread is the 8-column vector wide_b_vector(tid, i) of k row
// wide_b_row(tid), so its loads share one address per K step; a warp's load reads 8 rows, 64 bytes each from F16, 32 from I8.
constexpr int kWideBRowThreads = kWideBRowVectors/kWideBLoads;
static_assert(kWideBRowVectors%kWideBLoads==0 && kWideK*kWideBRowThreads==kWideThreads,"a thread loads part of a k row");

__device__ __forceinline__ int wide_b_row(int tid) { return tid/kWideBRowThreads; }
__device__ __forceinline__ int wide_b_vector(int tid,int i) { return tid%kWideBRowThreads+i*kWideBRowThreads; }

// The short-K sources, as the ones above in wide_short_k's thread layout, `convert_store` converting and storing at
// once; with kSide, `side_buffer` is the buffer of a K step's records.
// F16 copy.
template<int kLdB_,WideHandoff kHandoff_>
struct F16Short {
    static constexpr int kLdB=kLdB_;
    static constexpr size_t kBytes=size_t(kWideK)*kLdB*sizeof(half);
    static constexpr bool kShortLoop=true;
    static constexpr bool kSide=false;
    static constexpr size_t kSideBytes=0;
    static constexpr WideHandoff kHandoff=kHandoff_;
    using Layout=wm::row_major;
    using Origin=uint64_t;
    struct Loads { uint4 b[kWideBLoads]; };
    struct Side {};
    const half* weights;
    F16Layout layout;

    __device__ __forceinline__ static uint8_t* side_buffer(uint8_t* dynamic,int) { return dynamic; }
    __device__ __forceinline__ Origin origin(const GgufIqArgs& a,int expert,int n_base) const {
        return layout_row(layout,expert*a.n+n_base);
    }
    __device__ __forceinline__ void load(const GgufIqArgs& a,Origin column,int n_base,int k0,int ks,int tid,
                                         Loads& p) const {
        const int step=wide_b_row(tid);
        const half* row=weights+uint64_t(k0+step)*layout.ld+column+wide_b_vector(tid,0)*kTileVecHalves;
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) {
            uint4 value=make_uint4(0,0,0,0);
            if(step<ks && n_base+wide_b_vector(tid,i)*kTileVecHalves<a.n)
                value=*reinterpret_cast<const uint4*>(row+i*kWideBRowThreads*kTileVecHalves);
            p.b[i]=value;
        }
    }
    __device__ __forceinline__ void convert(Loads&,const uint8_t*,int) const {}
    __device__ __forceinline__ void store(const Loads& p,int tid,uint8_t* stage) const {
        half* sb=reinterpret_cast<half*>(stage+kWideABytes)+wide_b_row(tid)*kLdB+wide_b_vector(tid,0)*kTileVecHalves;
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) *reinterpret_cast<uint4*>(sb+i*kWideBRowThreads*kTileVecHalves)=p.b[i];
    }
    __device__ __forceinline__ static const half* fragment(const half* sb,int kk,int n) { return sb+kk*kLdB+n; }
};

// i8_operands where every L is 1 (IQ4_NL, Q2_0): k * 1 is k, so the one rounding is k * d's.
__device__ __forceinline__ uint4 i8_unit_operands(uint2 codes,uint4 scales) {
    const uint32_t negated=kI8NegatedBias;
    const uint32_t words[2]={codes.x,codes.y};
    const uint32_t d[4]={scales.x,scales.y,scales.z,scales.w};
    uint32_t out[4];
#pragma unroll
    for(int i=0;i<4;++i) {
        const uint32_t biased=__byte_perm(words[i/2],kI8Exponents,i%2 ? 0x4342 : 0x4140);
        const half2 k=__hadd2(*reinterpret_cast<const half2*>(&biased),*reinterpret_cast<const half2*>(&negated));
        const half2 value=__hmul2(k,*reinterpret_cast<const half2*>(&d[i]));
        out[i]=*reinterpret_cast<const uint32_t*>(&value);
    }
    return make_uint4(out[0],out[1],out[2],out[3]);
}

// I8 copy of 32-value records (one part, shift kI8Shift). A step's records, 16-byte vectors [plane][column vector] of
// factors and scales (kUnitFactors: scales only), sit in the unread pad columns of the stage's own A rows, a vector per
// row, which leaves room for three CTAs per SM.
template<int kLdB_,WideHandoff kHandoff_,bool kUnitFactors_>
struct I8Short {
    static constexpr int kLdB=kLdB_;
    static constexpr size_t kBytes=size_t(kWideK)*kLdB*sizeof(half);
    static constexpr bool kShortLoop=true;
    static constexpr bool kSide=true;
    static constexpr size_t kSideBytes=0;
    static constexpr WideHandoff kHandoff=kHandoff_;
    static constexpr bool kUnitFactors=kUnitFactors_;
    static constexpr int kPlanes=kUnitFactors ? 1 : 2;
    static constexpr int kSideVectors=kPlanes*kWideBRowVectors;
    static_assert(kSideVectors<=kTileM && kWideLdA-kWideK>=kTileVecHalves,"a step's records fit the pads of its A rows");
    using Layout=wm::row_major;
    struct Origin {
        uint64_t codes;
        uint64_t row;
    };
    struct Loads {
        uint2 codes[kWideBLoads];
        uint4 operands[kWideBLoads];
    };
    struct Side { uint4 vector; };
    I8Copy copy;

    __device__ __forceinline__ static uint8_t* side_buffer(uint8_t* dynamic,int step) {
        return dynamic+step%2*(kWideABytes+kBytes);
    }
    // Byte offset of staged record vector `vector` in its stage: the pad columns of A row `vector`.
    __device__ __forceinline__ static int side_offset(int vector) { return (vector*kWideLdA+kWideK)*int(sizeof(half)); }
    __device__ __forceinline__ Origin origin(const GgufIqArgs& a,int expert,int n_base) const {
        return {uint64_t(expert)*a.k*a.n+n_base,uint64_t(expert)*a.n+n_base};
    }
    __device__ __forceinline__ void load(const GgufIqArgs& a,Origin o,int n_base,int k0,int,int tid,Loads& p) const {
        const uint8_t* row=copy.codes+o.codes+uint64_t(k0+wide_b_row(tid))*a.n+wide_b_vector(tid,0)*kTileVecHalves;
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) {
            p.codes[i]=make_uint2(0,0);
            if(n_base+wide_b_vector(tid,i)*kTileVecHalves<a.n)
                p.codes[i]=*reinterpret_cast<const uint2*>(row+i*kWideBRowThreads*kTileVecHalves);
        }
    }
    __device__ __forceinline__ void load_side(const GgufIqArgs& a,Origin o,int n_base,int k0,int tid,Side& s) const {
        s.vector=make_uint4(0,0,0,0);
        if(tid>=kSideVectors) return;
        const int column=tid%kWideBRowVectors*kTileVecHalves;
        if(n_base+column<a.n)
            s.vector=*reinterpret_cast<const uint4*>((kUnitFactors || tid>=kWideBRowVectors ? copy.scales : copy.factors)
                                                     +uint64_t(k0>>kI8Shift)*copy.rows+o.row+column);
    }
    __device__ __forceinline__ void store_side(const Side& s,int tid,uint8_t* side) const {
        if(tid<kSideVectors) *reinterpret_cast<uint4*>(side+side_offset(tid))=s.vector;
    }
    __device__ __forceinline__ uint4 rebuild(const Loads& p,const uint8_t* side,int tid,int i) const {
        const int vector=wide_b_vector(tid,i);
        const uint4 scales=*reinterpret_cast<const uint4*>(side+side_offset((kPlanes-1)*kWideBRowVectors+vector));
        if constexpr(kUnitFactors) return i8_unit_operands(p.codes[i],scales);
        else return i8_operands(p.codes[i],*reinterpret_cast<const uint4*>(side+side_offset(vector)),scales);
    }
    __device__ __forceinline__ static uint4* slot(uint8_t* stage,int tid,int i) {
        return reinterpret_cast<uint4*>(reinterpret_cast<half*>(stage+kWideABytes)+wide_b_row(tid)*kLdB
                                        +wide_b_vector(tid,i)*kTileVecHalves);
    }
    __device__ __forceinline__ void convert(Loads& p,const uint8_t* side,int tid) const {
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) p.operands[i]=rebuild(p,side,tid,i);
    }
    __device__ __forceinline__ void store(const Loads& p,int tid,uint8_t* stage) const {
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) *slot(stage,tid,i)=p.operands[i];
    }
    __device__ __forceinline__ void convert_store(Loads& p,const uint8_t* side,int tid,uint8_t* stage) const {
#pragma unroll
        for(int i=0;i<kWideBLoads;++i) *slot(stage,tid,i)=rebuild(p,side,tid,i);
    }
    __device__ __forceinline__ static const half* fragment(const half* sb,int kk,int n) { return sb+kk*kLdB+n; }
};

// A long K loop (gate and up, K = 2560) keeps a 176-half B pitch and two CTAs per SM, whose register budget holds the
// loop without spills (three CTAs slowed gate and up by a fifth), and rebuilds I8 operands before the store, as the
// GLU, which lost 4% to halfway. A short one (TP4 down, K = 160) waits on occupancy instead and takes three CTAs per SM
// in wide_short_k: its 32-value I8 records sit in the A pads, so two stages at the conflict-free 176-half B pitch fill
// the SM's 96 KB of shared memory exactly; IQ2_S's two parts keep record buffers, two CTAs and the long body, which
// rebuilds halfway through the MMAs there (5% faster on a short loop).
using F16WideLongK = F16Wide<kWideN+16>;
using I8WideLongK = I8Wide<kWideN+16,false>;
using I8WideShortKNarrow = I8Wide<kWideN+16,true>;
using F16WideShortK = F16Short<kWideN+16,WideHandoff::kAfter>;
using I8WideShortK = I8Short<kWideN+16,WideHandoff::kStoreHalfway,false>;
using I8WideShortKUnit = I8Short<kWideN+16,WideHandoff::kStoreHalfway,true>;
constexpr int kF16LongKBlocks = 2;
constexpr int kI8WideBlocks = 2;
constexpr int kShortKBlocks = 3;
constexpr int kWideShortKMax = 256;
// The short loop leaves the second kk of a step unscheduled ahead of the first, for three CTAs' register budget.
constexpr int kShortMmaUnroll = 1;
// n-blocks a short-loop CTA takes in turn: two beat one by 3-4% on the TP4 down projection, three and four lost F16
// time to the longer CTAs.
constexpr int kShortNBlocks = 2;

// IQ4_NL and Q2_0 decode with L = 1 (I8Decode).
__host__ __device__ inline bool i8_unit_factors(int type) { return type==20 || type==42; }

// Warp w owns rows 32 * (w / kWarpsN) .. +32 and columns 80 * (w % kWarpsN) .. +80 of the output tile; `halfway` runs
// once after the first kWmmaDim values of k.
template<typename Source,int kWarpsN,int kUnroll=2,typename Halfway>
__device__ __forceinline__ void expert_mma(WideAcc& acc,const uint8_t* stage,int ks,int warp,Halfway&& halfway) {
    const half* sa=reinterpret_cast<const half*>(stage)+(warp/kWarpsN)*kWideWarpM*kWideLdA;
    const half* sb=reinterpret_cast<const half*>(stage+kWideABytes);
    const int n=(warp%kWarpsN)*kWideWarpN;
#pragma unroll kUnroll
    for(int kk=0;kk<ks;kk+=kWmmaDim) {
        wm::fragment<wm::matrix_a,kWmmaDim,kWmmaDim,kWmmaDim,half,wm::row_major> fa[kWideFragsM];
#pragma unroll
        for(int i=0;i<kWideFragsM;++i) wm::load_matrix_sync(fa[i],sa+i*kWmmaDim*kWideLdA+kk,kWideLdA);
#pragma unroll
        for(int j=0;j<kWideFragsN;++j) {
            wm::fragment<wm::matrix_b,kWmmaDim,kWmmaDim,kWmmaDim,half,typename Source::Layout> fb;
            wm::load_matrix_sync(fb,Source::fragment(sb,kk,n+j*kWmmaDim),Source::kLdB);
#pragma unroll
            for(int i=0;i<kWideFragsM;++i) wm::mma_sync(acc[i][j],fa[i],fb,acc[i][j]);
        }
        if(kk==0) halfway();
    }
}

template<typename Source>
__device__ __forceinline__ void wide_long_k(const GgufIqArgs& a,const Source& source,int first,int last,
                                            const uint32_t* offsets,const uint32_t* order,const uint32_t* tile_starts,
                                            int slot) {
    constexpr size_t kStageBytes=kWideABytes+Source::kBytes;
    extern __shared__ __align__(128) uint8_t wide_dynamic[];
    __shared__ uint32_t row_in[kTileM];
    __shared__ uint32_t row_out[kTileM];
    TileJob job;
    if(!f16_locate(a,offsets,tile_starts,first,last,slot,int(blockIdx.x),kWideN,job)) return;
    const TileShared maps{nullptr,nullptr,nullptr,nullptr,row_in,row_out};
    const int tid=threadIdx.x;
    const int warp=tid/kWarp;
    const typename Source::Origin origin=source.origin(a,int(job.expert-uint32_t(first)),job.n_base);
    WideAcc acc;
#pragma unroll
    for(int i=0;i<kWideFragsM;++i)
#pragma unroll
        for(int j=0;j<kWideFragsN;++j) wm::fill_fragment(acc[i][j],0.0f);
    tile_row_maps(a,order,job,tid,maps);
    __syncthreads();
    ALoads<kWideThreads> pa;
    typename Source::Loads pb;
    typename Source::Side ps;
    // K step j's side data sits in buffer j % 2.
    uint8_t* const side=wide_dynamic+2*kStageBytes;
    prefetch_a(a,row_in,0,a.k<kWideK ? a.k : kWideK,tid,pa);
    source.load(a,origin,job.n_base,0,a.k<kWideK ? a.k : kWideK,tid,pb);
    if constexpr(Source::kSide) {
        source.load_side(a,origin,job.n_base,0,tid,ps);
        source.store_side(ps,tid,side);
        if(kWideK<a.k) {
            source.load_side(a,origin,job.n_base,kWideK,tid,ps);
            source.store_side(ps,tid,side+Source::kSideBytes);
        }
        __syncthreads();
    }
    source.convert(pb,side,tid);
    store_a(pa,tid,wide_dynamic);
    source.store(pb,tid,wide_dynamic);
    __syncthreads();
    int stage=0;
    for(int k0=0;k0<a.k;k0+=kWideK) {
        const int ks=a.k-k0<kWideK ? a.k-k0 : kWideK;
        const int next=k0+kWideK;
        const int step=k0/kWideK;
        if(next<a.k) {
            prefetch_a(a,row_in,next,a.k-next<kWideK ? a.k-next : kWideK,tid,pa);
            source.load(a,origin,job.n_base,next,a.k-next<kWideK ? a.k-next : kWideK,tid,pb);
            if constexpr(Source::kSide)
                if(next+kWideK<a.k) source.load_side(a,origin,job.n_base,next+kWideK,tid,ps);
        }
        expert_mma<Source,kWideN/kWideWarpN>(acc,wide_dynamic+stage*kStageBytes,ks,warp,[&] {
            if constexpr(Source::kConvertHalfway)
                if(next<a.k) source.convert(pb,side+(step+1)%2*Source::kSideBytes,tid);
        });
        if(next<a.k) {
            if constexpr(!Source::kConvertHalfway) source.convert(pb,side+(step+1)%2*Source::kSideBytes,tid);
            store_a(pa,tid,wide_dynamic+(stage^1)*kStageBytes);
            source.store(pb,tid,wide_dynamic+(stage^1)*kStageBytes);
            if constexpr(Source::kSide)
                if(next+kWideK<a.k) source.store_side(ps,tid,side+step%2*Source::kSideBytes);
        }
        __syncthreads();
        stage^=1;
    }
    // The f32 tile leaves 32 rows at a time through the operand buffers.
    float* c=reinterpret_cast<float*>(wide_dynamic);
    for(int half_m=0;half_m<kTileM/kWideWarpM;++half_m) {
        if(warp/2==half_m) {
#pragma unroll
            for(int i=0;i<kWideFragsM;++i)
#pragma unroll
                for(int j=0;j<kWideFragsN;++j)
                    wm::store_matrix_sync(c+i*kWmmaDim*kWideLdC+(warp%2)*kWideWarpN+j*kWmmaDim,acc[i][j],kWideLdC,
                                          wm::mem_row_major);
        }
        __syncthreads();
        if(a.f32_output) {
            for(int i=tid;i<kWideWarpM*kWideN;i+=kWideThreads) {
                const int row=i/kWideN;
                const int n=job.n_base+i%kWideN;
                const uint32_t out_row=row_out[half_m*kWideWarpM+row];
                if(out_row==kNoRow || n>=a.n) continue;
                store_output(a,uint64_t(out_row)*a.n+n,c[row*kWideLdC+i%kWideN]);
            }
        } else {
            // Eight columns per 16-byte store; n and a.n are multiples of 8, so a vector is aligned and whole or past.
            for(int i=tid;i<kWideWarpM*kWideBRowVectors;i+=kWideThreads) {
                const int row=i/kWideBRowVectors;
                const int col=(i%kWideBRowVectors)*kTileVecHalves;
                const int n=job.n_base+col;
                const uint32_t out_row=row_out[half_m*kWideWarpM+row];
                if(out_row==kNoRow || n>=a.n) continue;
                const float* sum=c+row*kWideLdC+col;
                *reinterpret_cast<uint4*>(static_cast<half*>(a.output)+uint64_t(out_row)*a.n+n)=
                    make_uint4(pack_half2(sum[0],sum[1]),pack_half2(sum[2],sum[3]),pack_half2(sum[4],sum[5]),
                               pack_half2(sum[6],sum[7]));
            }
        }
        __syncthreads();
    }
}

// f16_locate by warp ballots: each round the lanes probe the remaining experts at kWarp even points, so 512 experts
// take two rounds of loads, and the last round loads the expert's offsets with its tile start.
__device__ __forceinline__ bool wide_locate(const GgufIqArgs& a,const uint32_t* offsets,const uint32_t* tile_starts,
                                            int first,int last,int slot,int n_block,TileJob& job) {
    job.n_base=n_block*kWideN;
    if(job.n_base>=a.n) return false;
    int start=int(tile_starts[first]);
    const int tile=start+slot;
    if(tile>=int(tile_starts[last])) return false;
    const int lane=threadIdx.x%kWarp;
    int lo=first,count=last-first;
    uint32_t begin=0,end=0;
    bool found=false;
    while(count>1) {
        const int step=(count+kWarp-1)/kWarp;
        const int probe=lo+lane*step;
        const bool inside=lane*step<count;
        const int probe_start=inside ? int(tile_starts[probe]) : INT32_MAX;
        uint32_t probe_begin=0,probe_end=0;
        if(step==1 && inside) {
            probe_begin=offsets[probe];
            probe_end=offsets[probe+1];
        }
        const int chosen=kWarp-1-__clz(int(__ballot_sync(0xffffffffu,probe_start<=tile)));
        start=__shfl_sync(0xffffffffu,probe_start,chosen);
        if(step==1) {
            begin=__shfl_sync(0xffffffffu,probe_begin,chosen);
            end=__shfl_sync(0xffffffffu,probe_end,chosen);
            found=true;
        }
        lo+=chosen*step;
        count=count-chosen*step<step ? count-chosen*step : step;
    }
    if(!found) {
        begin=offsets[lo];
        end=offsets[lo+1];
    }
    job.expert=uint32_t(lo);
    job.seg_begin=begin;
    job.seg_rows=end-begin;
    job.m_base=(tile-start)*kTileM;
    return job.m_base<int(job.seg_rows);
}

// Routed row `row` of a CTA's m-tile: the route's output row, kNoRow past the segment.
__device__ __forceinline__ uint32_t wide_route(const uint32_t* order,const TileJob& job,int row) {
    const uint32_t m=uint32_t(job.m_base+row);
    return m<job.seg_rows ? order[job.seg_begin+m] : kNoRow;
}

// The activation row of a route, as tile_row_maps maps it.
__device__ __forceinline__ uint32_t wide_input_row(const GgufIqArgs& a,uint32_t route) {
    if(route==kNoRow) return kNoRow;
    return route/uint32_t(a.topk)*uint32_t(a.input_slots)+(a.input_slots==1 ? 0u : route%uint32_t(a.topk));
}

// prefetch_a over the activation rows of a thread's loads, which stay the same for every K step.
template<int kThreads>
__device__ __forceinline__ void prefetch_a_rows(const GgufIqArgs& a,const uint32_t (&rows)[ALoads<kThreads>::kCount],
                                                int k0,int ks,int tid,ALoads<kThreads>& p) {
    const int vec=tid%kWideARowVectors;
#pragma unroll
    for(int i=0;i<ALoads<kThreads>::kCount;++i) {
        uint4 value=make_uint4(0,0,0,0);
        if(rows[i]!=kNoRow && vec*kTileVecHalves<ks)
            value=*reinterpret_cast<const uint4*>(a.input+uint64_t(rows[i])*a.k+k0+vec*kTileVecHalves);
        p.a[i]=value;
    }
}

// A K step of the short loop: the n-block it multiplies and its first k.
struct WideStep {
    int n_base;
    int k0;
};

__device__ __forceinline__ WideStep wide_next(const GgufIqArgs& a,WideStep step) {
    step.k0+=kWideK;
    if(step.k0>=a.k) {
        step.k0=0;
        step.n_base+=kWideN;
    }
    return step;
}

__device__ __forceinline__ int wide_step_values(const GgufIqArgs& a,WideStep step) {
    return a.k-step.k0<kWideK ? a.k-step.k0 : kWideK;
}

// An n-block's output inside the short loop: each warp stores its fragments one at a time to its slice of `rows` (B
// rows the pipeline does not read now) and writes 8 columns of one of the fragment's rows per lane; `routes` are the
// output rows of the lane's row in each fragment row. The accumulators are zeroed for the next n-block.
__device__ __forceinline__ void wide_short_out(const GgufIqArgs& a,WideAcc& acc,const uint32_t (&routes)[kWideFragsM],
                                               int n_base,int warp,uint8_t* rows) {
    const int lane=threadIdx.x%kWarp;
    float* c=reinterpret_cast<float*>(rows)+warp*kWmmaDim*kWideFragLdC;
    const float* piece=c+lane%kWmmaDim*kWideFragLdC+lane/kWmmaDim*kTileVecHalves;
#pragma unroll
    for(int i=0;i<kWideFragsM;++i)
#pragma unroll
        for(int j=0;j<kWideFragsN;++j) {
            wm::store_matrix_sync(c,acc[i][j],kWideFragLdC,wm::mem_row_major);
            wm::fill_fragment(acc[i][j],0.0f);
            __syncwarp();
            const int n=n_base+warp%(kWideN/kWideWarpN)*kWideWarpN+j*kWmmaDim+lane/kWmmaDim*kTileVecHalves;
            if(routes[i]!=kNoRow && n<a.n) {
                const float4 low=*reinterpret_cast<const float4*>(piece);
                const float4 high=*reinterpret_cast<const float4*>(piece+kTileVecHalves/2);
                if(a.f32_output) {
                    float4* out=reinterpret_cast<float4*>(static_cast<float*>(a.output)+uint64_t(routes[i])*a.n+n);
                    out[0]=low;
                    out[1]=high;
                } else {
                    *reinterpret_cast<uint4*>(static_cast<half*>(a.output)+uint64_t(routes[i])*a.n+n)=
                        make_uint4(pack_half2(low.x,low.y),pack_half2(low.z,low.w),pack_half2(high.x,high.y),
                                   pack_half2(high.z,high.w));
                }
            }
            __syncwarp();
        }
}

// The short loop: a CTA takes kShortNBlocks n-blocks of one m-tile in turn, the K steps of all of them through one
// pipeline, so that the locate, the route reads and the first loads' latency are paid once. No shared row maps (a
// thread keeps the activation rows of its A loads and the routes of its output rows) and wide_locate; a finished
// n-block but the last leaves at the start of the next one's first step, while that step's next loads are in flight,
// through the B rows of the stage the following step goes to. A short-K source's records of step j sit in
// side_buffer(j), staged two steps ahead.
template<typename Source>
__device__ __forceinline__ void wide_short_k(const GgufIqArgs& a,const Source& source,int first,int last,
                                             const uint32_t* offsets,const uint32_t* order,const uint32_t* tile_starts,
                                             int slot_base) {
    constexpr size_t kStageBytes=kWideABytes+Source::kBytes;
    static_assert(kWideThreads%kWideARowVectors==0,"a thread's A loads keep their vector");
    static_assert(size_t(kWideThreads/kWarp)*kWmmaDim*kWideFragLdC*sizeof(float)<=Source::kBytes
                  && size_t(kWideThreads/kWarp)*kWmmaDim*kWideWarpLdC*sizeof(float)<=2*kStageBytes,
                  "the output passes fit the operand buffers");
    extern __shared__ __align__(128) uint8_t wide_dynamic[];
    TileJob job;
    if(!wide_locate(a,offsets,tile_starts,first,last,int(blockIdx.y)+slot_base,int(blockIdx.x)*kShortNBlocks,job)) return;
    const int tid=threadIdx.x;
    const int warp=tid/kWarp;
    const int expert=int(job.expert-uint32_t(first));
    const int blocks=(a.n-job.n_base+kWideN-1)/kWideN<kShortNBlocks ? (a.n-job.n_base+kWideN-1)/kWideN : kShortNBlocks;
    const int total=blocks*((a.k+kWideK-1)/kWideK);
    WideAcc acc;
#pragma unroll
    for(int i=0;i<kWideFragsM;++i)
#pragma unroll
        for(int j=0;j<kWideFragsN;++j) wm::fill_fragment(acc[i][j],0.0f);
    ALoads<kWideThreads> pa;
    typename Source::Loads pb;
    typename Source::Side ps;
    uint32_t rows[ALoads<kWideThreads>::kCount];
#pragma unroll
    for(int i=0;i<ALoads<kWideThreads>::kCount;++i)
        rows[i]=wide_input_row(a,wide_route(order,job,(tid+i*kWideThreads)/kWideARowVectors));
    uint32_t routes[kWideFragsM];
#pragma unroll
    for(int i=0;i<kWideFragsM;++i)
        routes[i]=wide_route(order,job,warp/(kWideN/kWideWarpN)*kWideWarpM+i*kWmmaDim+tid%kWmmaDim);
    WideStep step{job.n_base,0};
    WideStep next=wide_next(a,step);
    WideStep staged=wide_next(a,next);
    source.load(a,source.origin(a,expert,step.n_base),step.n_base,0,wide_step_values(a,step),tid,pb);
    prefetch_a_rows(a,rows,0,wide_step_values(a,step),tid,pa);
    if constexpr(Source::kSide) {
        source.load_side(a,source.origin(a,expert,step.n_base),step.n_base,0,tid,ps);
        source.store_side(ps,tid,Source::side_buffer(wide_dynamic,0));
        if(1<total) {
            source.load_side(a,source.origin(a,expert,next.n_base),next.n_base,next.k0,tid,ps);
            source.store_side(ps,tid,Source::side_buffer(wide_dynamic,1));
        }
        __syncthreads();
    }
    source.convert(pb,Source::side_buffer(wide_dynamic,0),tid);
    store_a(pa,tid,wide_dynamic);
    source.store(pb,tid,wide_dynamic);
    __syncthreads();
    for(int t=0;t<total;++t) {
        uint8_t* const following=wide_dynamic+(t+1)%2*kStageBytes;
        if(t+1<total) {
            prefetch_a_rows(a,rows,next.k0,wide_step_values(a,next),tid,pa);
            source.load(a,source.origin(a,expert,next.n_base),next.n_base,next.k0,wide_step_values(a,next),tid,pb);
            if constexpr(Source::kSide)
                if(t+2<total) source.load_side(a,source.origin(a,expert,staged.n_base),staged.n_base,staged.k0,tid,ps);
        }
        if(t>0 && step.k0==0) {
            wide_short_out(a,acc,routes,step.n_base-kWideN,warp,following+kWideABytes);
            __syncthreads();
        }
        expert_mma<Source,kWideN/kWideWarpN,kShortMmaUnroll>(acc,wide_dynamic+t%2*kStageBytes,wide_step_values(a,step),
                                                             warp,[&] {
            if constexpr(Source::kHandoff==WideHandoff::kStoreHalfway)
                if(t+1<total) {
                    store_a(pa,tid,following);
                    source.convert_store(pb,Source::side_buffer(wide_dynamic,t+1),tid,following);
                }
        });
        if(t+1<total) {
            if constexpr(Source::kHandoff==WideHandoff::kAfter) {
                source.convert(pb,Source::side_buffer(wide_dynamic,t+1),tid);
                store_a(pa,tid,following);
                source.store(pb,tid,following);
            }
            if constexpr(Source::kSide)
                if(t+2<total) source.store_side(ps,tid,Source::side_buffer(wide_dynamic,t+2));
        }
        __syncthreads();
        step=next;
        next=staged;
        staged=wide_next(a,staged);
    }
    // The last n-block leaves 16 rows of a warp's tile at a time through the whole operand buffers.
    const int lane=tid%kWarp;
    const int n_last=job.n_base+(blocks-1)*kWideN;
    float* c=reinterpret_cast<float*>(wide_dynamic)+warp*kWmmaDim*kWideWarpLdC;
#pragma unroll
    for(int i=0;i<kWideFragsM;++i) {
#pragma unroll
        for(int j=0;j<kWideFragsN;++j) wm::store_matrix_sync(c+j*kWmmaDim,acc[i][j],kWideWarpLdC,wm::mem_row_major);
        __syncwarp();
#pragma unroll
        for(int q=lane;q<kWmmaDim*kWideWarpPieces;q+=kWarp) {
            const int row=q/kWideWarpPieces;
            const int col=q%kWideWarpPieces*kWidePieceFloats;
            const uint32_t out_row=__shfl_sync(0xffffffffu,routes[i],row);
            const int n=n_last+warp%(kWideN/kWideWarpN)*kWideWarpN+col;
            if(out_row==kNoRow || n>=a.n) continue;
            const float4 sum=*reinterpret_cast<const float4*>(c+row*kWideWarpLdC+col);
            if(a.f32_output) {
                *reinterpret_cast<float4*>(static_cast<float*>(a.output)+uint64_t(out_row)*a.n+n)=sum;
            } else {
                *reinterpret_cast<uint2*>(static_cast<half*>(a.output)+uint64_t(out_row)*a.n+n)=
                    make_uint2(pack_half2(sum.x,sum.y),pack_half2(sum.z,sum.w));
            }
        }
        __syncwarp();
    }
}

template<typename Source,int kMinBlocks,bool kCompactGrid=false>
__global__ void __launch_bounds__(kWideThreads,kMinBlocks) expert_wide_gemm(GgufIqArgs a,Source source,int first,int last,
                                                                            const uint32_t* offsets,const uint32_t* order,
                                                                            const uint32_t* tile_starts,int slot_base) {
    if constexpr(kCompactGrid) {
        static_assert(!Source::kShortLoop,"compact grid uses the long-K CTA");
        const unsigned active=tile_starts[last]-tile_starts[first];
        for(unsigned slot=blockIdx.y;slot<active;slot+=gridDim.y) {
            wide_long_k(a,source,first,last,offsets,order,tile_starts,int(slot));
        }
    } else if constexpr(Source::kShortLoop) {
        wide_short_k(a,source,first,last,offsets,order,tile_starts,slot_base);
    } else {
        wide_long_k(a,source,first,last,offsets,order,tile_starts,int(blockIdx.y)+slot_base);
    }
}

// One warp: starts[e] = the m-tiles of experts before e, starts[experts] the total.
__global__ void iq_tile_starts(const uint32_t* offsets,uint32_t* starts,int experts) {
    const int lane=threadIdx.x;
    const int per_lane=(experts+kWarp-1)/kWarp;
    const int first=lane*per_lane;
    const int last=first+per_lane<experts ? first+per_lane : experts;
    uint32_t local=0;
    for(int e=first;e<last;++e) local+=(offsets[e+1]-offsets[e]+kTileM-1)/kTileM;
    uint32_t prefix=local;
#pragma unroll
    for(int o=1;o<kWarp;o<<=1) {
        const uint32_t other=__shfl_up_sync(0xffffffffu,prefix,o);
        if(lane>=o) prefix+=other;
    }
    uint32_t running=prefix-local;
    for(int e=first;e<last;++e) {
        starts[e]=running;
        running+=(offsets[e+1]-offsets[e]+kTileM-1)/kTileM;
    }
    if(lane==kWarp-1) starts[experts]=prefix;
}

bool tile_type(int type) {
    return type==12 || type==13 || type==14 || type==16 || type==17 || type==18 || type==19 || type==20 || type==21
        || type==22 || type==23 || type==29 || type==42;
}

int tile_block(int type) { return type==20 ? kIq4NlBlock : type==42 ? kQ2_0Block : kKQuantBlock; }

// Whole blocks from column 0, except that a Q2_0 window may start inside a block.
bool tile_window(int type,int k,int column_offset) {
    return type==42 ? column_offset>=0 && column_offset<kQ2_0Block : column_offset==0 && k%tile_block(type)==0;
}

template<typename Format>
int launch_tile_gemm(const GgufIqArgs& a,const uint32_t* offsets,const uint32_t* order,const uint32_t* tile_starts,
                     cudaStream_t stream) {
    constexpr size_t kStatic=2*kTileM*sizeof(uint32_t);
    constexpr size_t kSmem=2*kTileOperandBytes+2*tile_raw_bytes<Format>();
    static_assert(kSmem+kStatic<=kOptInSharedBytes,"the tile GEMM fits the SM70 shared memory");
    static const cudaError_t allowed=allow_shared(iq_tile_gemm<Format>,kStatic);
    if(allowed!=cudaSuccess) return int(allowed);
    const uint64_t rows=a.ids ? uint64_t(a.tokens)*a.topk : uint64_t(a.tokens);
    // Each expert adds at most one partial tile; the grid's extra tiles return at once.
    const uint64_t tiles=(rows+kTileM-1)/kTileM+(a.ids ? uint64_t(a.experts) : 0);
    const unsigned n_blocks=unsigned((a.n+kTileN-1)/kTileN);
    for(uint64_t first=0;first<tiles;first+=kMaxGridY) {
        const unsigned chunk=unsigned(tiles-first<kMaxGridY ? tiles-first : kMaxGridY);
        iq_tile_gemm<Format><<<dim3(n_blocks,chunk),kTileThreads,kSmem,stream>>>(a,offsets,order,tile_starts,int(first));
        const int status=int(cudaGetLastError());
        if(status) return status;
    }
    return int(cudaSuccess);
}

template<typename Format>
int launch_dequant_tiled(const GgufIqArgs& a,int start,int rows,F16Layout layout,cudaStream_t stream) {
    const unsigned tiles=unsigned((rows+kWarp-1)/kWarp);
    const unsigned steps=unsigned((a.k+kTileK-1)/kTileK);
    iq_dequant_tiled<Format><<<dim3(tiles,steps),kDequantThreads,tile_raw_bytes<Format>(),stream>>>(a,start,rows,layout);
    return int(cudaGetLastError());
}

template<typename Format>
int launch_dequant_i8(const GgufIqArgs& a,int start,int rows,const I8Copy& copy,cudaStream_t stream) {
    if(copy.shift!=I8Decode<Format>::kShift) return int(cudaErrorInvalidValue);
    const unsigned tiles=unsigned((rows+kWarp-1)/kWarp);
    const unsigned steps=unsigned((a.k+kTileK-1)/kTileK);
    iq_dequant_i8<Format><<<dim3(tiles,steps),kDequantThreads,tile_raw_bytes<Format>(),stream>>>(a,start,rows,copy);
    return int(cudaGetLastError());
}

constexpr unsigned kCompactWideCtas = 320;

template<typename Source,int kMinBlocks,bool kCompactGrid=false>
int launch_wide_gemm(const GgufIqArgs& a,const Source& source,int first,int last,const uint32_t* offsets,
                     const uint32_t* order,const uint32_t* tile_starts,cudaStream_t stream) {
    constexpr size_t kSmem=2*(kWideABytes+Source::kBytes+Source::kSideBytes);
    constexpr size_t kStatic=Source::kShortLoop ? 0 : 2*kTileM*sizeof(uint32_t);
    static_assert(kSmem+kStatic<=kDefaultSharedBytes,"the wide expert GEMM needs no shared memory opt-in");
    static_assert(kMinBlocks*(kSmem+kStatic)<=kOptInSharedBytes,"the CTAs per SM fit the shared memory");
    static_assert(size_t(kWideWarpM)*kWideLdC*sizeof(float)<=2*(kWideABytes+Source::kBytes),
                  "half the f32 output tile fits the operand buffers");
    static const cudaError_t carved=cudaFuncSetAttribute(expert_wide_gemm<Source,kMinBlocks,kCompactGrid>,
                                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                                         int(cudaSharedmemCarveoutMaxShared));
    if(carved!=cudaSuccess) return int(carved);
    const uint64_t slots=(uint64_t(a.tokens)*a.topk+kTileM-1)/kTileM+uint64_t(last-first);
    if(slots>uint64_t(INT32_MAX)) return int(cudaErrorInvalidValue);
    constexpr int kBlocksPerCta=Source::kShortLoop ? kShortNBlocks : 1;
    const unsigned n_blocks=unsigned(((uint64_t(a.n)+kWideN-1)/kWideN+kBlocksPerCta-1)/kBlocksPerCta);
    if constexpr(kCompactGrid) {
        const unsigned cap=(kCompactWideCtas+n_blocks-1)/n_blocks;
        const unsigned chunk=unsigned(slots<cap ? slots : cap);
        expert_wide_gemm<Source,kMinBlocks,kCompactGrid><<<dim3(n_blocks,chunk),kWideThreads,kSmem,stream>>>(
            a,source,first,last,offsets,order,tile_starts,0);
        return int(cudaGetLastError());
    }
    for(uint64_t base=0;base<slots;base+=kMaxGridY) {
        const unsigned chunk=unsigned(slots-base<kMaxGridY ? slots-base : kMaxGridY);
        expert_wide_gemm<Source,kMinBlocks><<<dim3(n_blocks,chunk),kWideThreads,kSmem,stream>>>(a,source,first,last,offsets,
                                                                                               order,tile_starts,int(base));
        const int status=int(cudaGetLastError());
        if(status) return status;
    }
    return int(cudaSuccess);
}

int launch_i8_wide_gemm(const GgufIqArgs& a,const I8Copy& copy,int first,int last,const uint32_t* offsets,
                        const uint32_t* order,const uint32_t* tile_starts,cudaStream_t stream,bool compact) {
    if(a.k>kWideShortKMax) {
        if(compact)
            return launch_wide_gemm<I8WideLongK,kI8WideBlocks,true>(a,I8WideLongK{copy},first,last,offsets,order,
                                                                 tile_starts,stream);
        return launch_wide_gemm<I8WideLongK,kI8WideBlocks>(a,I8WideLongK{copy},first,last,offsets,order,tile_starts,stream);
    }
    if(copy.shift!=kI8Shift)
        return launch_wide_gemm<I8WideShortKNarrow,kI8WideBlocks>(a,I8WideShortKNarrow{copy},first,last,offsets,order,
                                                                  tile_starts,stream);
    return i8_unit_factors(a.type)
        ? launch_wide_gemm<I8WideShortKUnit,kShortKBlocks>(a,I8WideShortKUnit{copy},first,last,offsets,order,tile_starts,
                                                           stream)
        : launch_wide_gemm<I8WideShortK,kShortKBlocks>(a,I8WideShortK{copy},first,last,offsets,order,tile_starts,stream);
}

int launch_f16_wide_gemm(const GgufIqArgs& a,const half* weights,F16Layout layout,int first,int last,const uint32_t* offsets,
                         const uint32_t* order,const uint32_t* tile_starts,cudaStream_t stream) {
    return a.k<=kWideShortKMax
        ? launch_wide_gemm<F16WideShortK,kShortKBlocks>(a,F16WideShortK{weights,layout},first,last,offsets,order,
                                                        tile_starts,stream)
        : launch_wide_gemm<F16WideLongK,kF16LongKBlocks>(a,F16WideLongK{weights,layout},first,last,offsets,order,
                                                         tile_starts,stream);
}

// up * silu(gate) as candle rounds it: silu_fwd on __half (x / (1 + hexp(-x))) for usilu_f16, then bmul_f16.
__device__ __forceinline__ half silu_mul_f16(half gate,half up) {
    return __hmul(up,__hdiv(gate,__hadd(__ushort_as_half(0x3c00),hexp(__hneg(gate)))));
}

// gate and up of a routed call in one GEMM: a CTA owns kTileM routed rows of one expert by all kGluColumns gate columns
// and the same up columns, so the gathered activation rows are read once for both. Four producer warps load (and for
// the I8 copy rebuild) the K steps of kWideK into kGluStages shared buffers ahead of eight consumer warps of 32 x 80
// (16 x 80 when half the tile holds every row; warps w % 4 < 2 on gate), the k order of the separate calls, and
// silu(gate) * up rounded as the unfused gate call, up call and v100 silu mul round it.
constexpr int kGluColumns = kWideN;
constexpr int kGluN = 2*kGluColumns;
constexpr int kGluConsumers = 8*kWarp;
constexpr int kGluProducers = 4*kWarp;
constexpr int kGluThreads = kGluConsumers+kGluProducers;
constexpr int kGluWarpsN = kGluN/kWideWarpN;
constexpr int kGluStages = 3;
constexpr int kGluLdB = kGluN+16;
constexpr int kGluLdC = kGluN+4;
constexpr int kGluBRowVectors = kGluN/kTileVecHalves;
constexpr int kGluColumnVectors = kGluColumns/kTileVecHalves;
// A producer thread's B loads: kGluBRows consecutive k rows of the column vectors c, c + kGluBColumnThreads, ...
constexpr int kGluBColumnThreads = 8;
constexpr int kGluBColumnLoads = kGluBRowVectors/kGluBColumnThreads;
constexpr int kGluBRows = kWideK*kGluBColumnThreads/kGluProducers;
// A rows of kWideK halves, unpadded: chunk c (8 halves) of row r sits at c ^ glu_swizzle(r).
constexpr size_t kGluABytes = size_t(kTileM)*kWideK*sizeof(half);
// Barrier 0 is __syncthreads'; then a full and an empty barrier per stage.
constexpr int kGluFullBarrier = 1;
constexpr int kGluEmptyBarrier = kGluFullBarrier+kGluStages;
static_assert(kGluConsumers==kGluWarpsN*2*kWarp && kTileM==2*kWideWarpM,"eight consumer warps of 32 x 80 tile the CTA");
static_assert(kTileM*kWideARowVectors%kGluProducers==0 && kGluBColumnLoads*kGluBColumnThreads==kGluBRowVectors
              && kGluBRows*kGluProducers==kWideK*kGluBColumnThreads,"whole loads per thread");
static_assert((1<<kI8NarrowShift)%kGluBRows==0,"a thread's rows lie in one record part");

__device__ __forceinline__ void glu_sync(int barrier,int threads) {
    asm volatile("bar.sync %0, %1;" :: "r"(barrier),"r"(threads) : "memory");
}

__device__ __forceinline__ void glu_arrive(int barrier,int threads) {
    asm volatile("bar.arrive %0, %1;" :: "r"(barrier),"r"(threads) : "memory");
}

// The rows a quarter warp's A fragment loads read (0-3 and 8-11 of 16, or 4-7 and 12-15) take distinct banks.
__device__ __forceinline__ int glu_swizzle(int row) { return (row>>1&1)|(row>>2&2); }

// A producer thread's activation loads of a K step into the stage's A rows.
__device__ __forceinline__ void glu_store_a(const ALoads<kGluProducers>& p,int tid,uint8_t* stage) {
    half* sa=reinterpret_cast<half*>(stage);
#pragma unroll
    for(int i=0;i<ALoads<kGluProducers>::kCount;++i) {
        const int v=tid+i*kGluProducers;
        const int row=v/kWideARowVectors;
        *reinterpret_cast<uint4*>(sa+row*kWideK+(v%kWideARowVectors^glu_swizzle(row))*kTileVecHalves)=p.a[i];
    }
}

__device__ __forceinline__ int glu_b_row(int tid) { return tid/kGluBColumnThreads*kGluBRows; }

__device__ __forceinline__ int glu_b_vector(int tid,int i) { return tid%kGluBColumnThreads+i*kGluBColumnThreads; }

// A producer thread's B operands of a K step into the row-major [k][kGluLdB] tile after the stage's A rows;
// operands(i, column, out) gives the kGluBRows vectors of column load i.
template<typename Operands>
__device__ __forceinline__ void glu_store_b(Operands&& operands,int tid,uint8_t* stage) {
    half* sb=reinterpret_cast<half*>(stage+kGluABytes)+glu_b_row(tid)*kGluLdB;
#pragma unroll
    for(int i=0;i<kGluBColumnLoads;++i) {
        const int column=glu_b_vector(tid,i)*kTileVecHalves;
        uint4 out[kGluBRows];
        operands(i,column,out);
#pragma unroll
        for(int r=0;r<kGluBRows;++r) *reinterpret_cast<uint4*>(sb+r*kGluLdB+column)=out[r];
    }
}

// The B operand of expert_glu_gemm, as expert_wide_gemm's over [gate | up] columns n_base .. + kGluColumns into a
// row-major [k][kGluLdB] tile, loaded by the producer threads; origin() is the expert's.
// F16 copies: 16-byte loads of 8 columns.
struct F16Glu {
    static constexpr int kLdB=kGluLdB;
    static constexpr size_t kBytes=size_t(kWideK)*kGluLdB*sizeof(half);
    using Layout=wm::row_major;
    using Origin=uint64_t;
    struct Loads { uint4 b[kGluBRows][kGluBColumnLoads]; };
    const half* gate;
    const half* up;
    F16Layout layout;

    __device__ __forceinline__ Origin origin(const GgufIqArgs& a,int expert) const { return layout_row(layout,expert*a.n); }
    __device__ __forceinline__ void load(const GgufIqArgs& a,Origin column,int n_base,int k0,int ks,int tid,
                                         Loads& p) const {
#pragma unroll
        for(int i=0;i<kGluBColumnLoads;++i) {
            const int step=glu_b_row(tid);
            const int vec=glu_b_vector(tid,i);
            const int col=n_base+(vec%kGluColumnVectors)*kTileVecHalves;
            const half* row=(vec<kGluColumnVectors ? gate : up)+uint64_t(k0+step)*layout.ld+column+col;
#pragma unroll
            for(int r=0;r<kGluBRows;++r) {
                uint4 value=make_uint4(0,0,0,0);
                if(step+r<ks && col<a.n) value=*reinterpret_cast<const uint4*>(row+uint64_t(r)*layout.ld);
                p.b[r][i]=value;
            }
        }
    }
    __device__ __forceinline__ void store(const Loads& p,int tid,uint8_t* stage) const {
        glu_store_b([&](int i,int,uint4 (&out)[kGluBRows]) {
#pragma unroll
            for(int r=0;r<kGluBRows;++r) out[r]=p.b[r][i];
        },tid,stage);
    }
    __device__ __forceinline__ static const half* fragment(const half* sb,int kk,int n) { return sb+kk*kLdB+n; }
};

// I8 copies of gate and up, as I8Wide's over the kGluN columns. A thread's rows lie in one record part, so with its
// codes it loads one factor and one scale vector per column vector. Gate and up copies have the same rows and shift;
// a pointer, not a member of the by-value parameter, is selected per lane, which keeps the parameter out of local
// memory.
struct I8Glu {
    static constexpr int kLdB=kGluLdB;
    static constexpr size_t kBytes=size_t(kWideK)*kGluLdB*sizeof(half);
    using Layout=wm::row_major;
    struct Origin {
        uint64_t codes;
        uint64_t row;
    };
    struct Loads {
        uint2 codes[kGluBRows][kGluBColumnLoads];
        uint4 factors[kGluBColumnLoads];
        uint4 scales[kGluBColumnLoads];
    };
    I8Copy gate;
    I8Copy up;

    __device__ __forceinline__ Origin origin(const GgufIqArgs& a,int expert) const {
        return {uint64_t(expert)*a.k*a.n,uint64_t(expert)*a.n};
    }
    __device__ __forceinline__ void load(const GgufIqArgs& a,Origin o,int n_base,int k0,int,int tid,Loads& p) const {
        const int step=glu_b_row(tid);
        const uint64_t record=uint64_t((k0+step)>>gate.shift)*gate.rows+o.row;
#pragma unroll
        for(int i=0;i<kGluBColumnLoads;++i) {
            const int vec=glu_b_vector(tid,i);
            const bool is_gate=vec<kGluColumnVectors;
            const int col=n_base+(vec%kGluColumnVectors)*kTileVecHalves;
            const uint8_t* row=(is_gate ? gate.codes : up.codes)+o.codes+uint64_t(k0+step)*a.n+col;
            p.factors[i]=make_uint4(0,0,0,0);
            p.scales[i]=make_uint4(0,0,0,0);
            if(col<a.n) {
                p.factors[i]=*reinterpret_cast<const uint4*>((is_gate ? gate.factors : up.factors)+record+col);
                p.scales[i]=*reinterpret_cast<const uint4*>((is_gate ? gate.scales : up.scales)+record+col);
            }
#pragma unroll
            for(int r=0;r<kGluBRows;++r) {
                uint2 codes=make_uint2(0,0);
                if(col<a.n) codes=*reinterpret_cast<const uint2*>(row+uint64_t(r)*a.n);
                p.codes[r][i]=codes;
            }
        }
    }
    __device__ __forceinline__ void store(const Loads& p,int tid,uint8_t* stage) const {
        glu_store_b([&](int i,int,uint4 (&out)[kGluBRows]) {
#pragma unroll
            for(int r=0;r<kGluBRows;++r) out[r]=i8_operands(p.codes[r][i],p.factors[i],p.scales[i]);
        },tid,stage);
    }
    __device__ __forceinline__ static const half* fragment(const half* sb,int kk,int n) { return sb+kk*kLdB+n; }
};

// The producer warps of expert_glu_gemm: K step j goes to stage buffer j % kGluStages once the consumers are done with
// step j - kGluStages; its global loads are issued as soon as step j - 1 is stored.
template<typename Source>
struct GluFeed {
    using ALoad=ALoads<kGluProducers>;
    using BLoad=typename Source::Loads;
    static constexpr size_t kStageBytes=kGluABytes+Source::kBytes;
    const GgufIqArgs& a;
    const Source& source;
    const typename Source::Origin origin;
    const uint32_t* row_in;
    uint8_t* const stages;
    const int n_base;
    const int tid;
    const int steps;

    __device__ __forceinline__ void load(int step,ALoad& la,BLoad& lb) const {
        const int k0=step*kWideK;
        const int ks=a.k-k0<kWideK ? a.k-k0 : kWideK;
        prefetch_a(a,row_in,k0,ks,tid,la);
        source.load(a,origin,n_base,k0,ks,tid,lb);
    }
    __device__ __forceinline__ void run() const {
        ALoad pa;
        BLoad pb;
        load(0,pa,pb);
        for(int step=0;step<steps;++step) {
            const int stage=step%kGluStages;
            if(step>=kGluStages) glu_sync(kGluEmptyBarrier+stage,kGluThreads);
            glu_store_a(pa,tid,stages+stage*kStageBytes);
            source.store(pb,tid,stages+stage*kStageBytes);
            glu_arrive(kGluFullBarrier+stage,kGluThreads);
            if(step+1<steps) load(step+1,pa,pb);
        }
        // The consumers' last arrivals complete their empty barriers, so none is left pending.
        for(int step=steps>kGluStages ? steps-kGluStages : 0;step<steps;++step)
            glu_sync(kGluEmptyBarrier+step%kGluStages,kGluThreads);
    }
};

// SM70 runs a 16 x 16 x 16 WMMA as four m8n8k4 MMAs over k = 0-3, 4-7, 8-11 and 12-15, on elements 4c .. 4c + 3 of the
// A and B fragments and the accumulator as it is; slice c of one tile here.
constexpr int kMmaSliceK = 4;
constexpr int kMmaSlices = kWmmaDim/kMmaSliceK;

template<typename A,typename B>
__device__ __forceinline__ void mma_slice(TileAcc& acc,const A& a,const B& b,int c) {
    const uint32_t* x=reinterpret_cast<const uint32_t*>(a.x)+c*kMmaSliceK/2;
    const uint32_t* y=reinterpret_cast<const uint32_t*>(b.x)+c*kMmaSliceK/2;
    float* d=acc.x;
    asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
        : "r"(x[0]),"r"(x[1]),"r"(y[0]),"r"(y[1]));
}

// A consumer warp's MMAs of one K step: rows kFragsM * 16 * (w / 4) .. and columns 80 * (w % 4) .. of the tile. The
// A fragments are loaded by hand from the swizzled rows: on SM70 lane l holds row l % 4 + l / 4 % 2 * 8 + l / 16 * 4
// of a row-major 16 x 16 A fragment, its 16 k values in order. Slice c of every tile goes before slice c + 1, so
// consecutive MMAs do not wait on one accumulator; each element still sums its k in order.
template<typename Source,int kFragsM>
__device__ __forceinline__ void glu_mma(WideAcc& acc,const uint8_t* stage,int ks,int warp) {
    const int lane=threadIdx.x%kWarp;
    const int lane_row=lane%4+lane/4%2*8+lane/16*4;
    const int swizzle=glu_swizzle(lane_row);
    const half* sa=reinterpret_cast<const half*>(stage)+((warp/kGluWarpsN)*kFragsM*kWmmaDim+lane_row)*kWideK;
    const half* sb=reinterpret_cast<const half*>(stage+kGluABytes);
    const int n=(warp%kGluWarpsN)*kWideWarpN;
#pragma unroll 2
    for(int kk=0;kk<ks;kk+=kWmmaDim) {
        wm::fragment<wm::matrix_a,kWmmaDim,kWmmaDim,kWmmaDim,half,wm::row_major> fa[kFragsM];
#pragma unroll
        for(int i=0;i<kFragsM;++i) {
            const half* row=sa+i*kWmmaDim*kWideK;
            const uint4 low=*reinterpret_cast<const uint4*>(row+(kk/kTileVecHalves^swizzle)*kTileVecHalves);
            const uint4 high=*reinterpret_cast<const uint4*>(row+((kk/kTileVecHalves+1)^swizzle)*kTileVecHalves);
            memcpy(fa[i].x,&low,sizeof(low));
            memcpy(fa[i].x+kTileVecHalves,&high,sizeof(high));
        }
        wm::fragment<wm::matrix_b,kWmmaDim,kWmmaDim,kWmmaDim,half,typename Source::Layout> fb[kWideFragsN];
#pragma unroll
        for(int j=0;j<kWideFragsN;++j) wm::load_matrix_sync(fb[j],Source::fragment(sb,kk,n+j*kWmmaDim),Source::kLdB);
#pragma unroll
        for(int c=0;c<kMmaSlices;++c)
#pragma unroll
            for(int j=0;j<kWideFragsN;++j)
#pragma unroll
                for(int i=0;i<kFragsM;++i) mma_slice(acc[i][j],fa[i],fb[j],c);
    }
}

// A consumer warp's K loop. All warps of a CTA sync a full barrier at one instruction (synccheck reports a barrier
// synced at two as divergent), so a half tile's warps all run the one-fragment loop, past its rows on zeros.
template<typename Source,int kFragsM>
__device__ __forceinline__ void glu_consume(WideAcc& acc,const uint8_t* stages,int k,int warp) {
    constexpr size_t kStageBytes=kGluABytes+Source::kBytes;
    int stage=0;
    for(int k0=0;k0<k;k0+=kWideK) {
        glu_sync(kGluFullBarrier+stage,kGluThreads);
        glu_mma<Source,kFragsM>(acc,stages+stage*kStageBytes,k-k0<kWideK ? k-k0 : kWideK,warp);
        glu_arrive(kGluEmptyBarrier+stage,kGluThreads);
        stage=stage+1<kGluStages ? stage+1 : 0;
    }
}

template<typename Source>
__global__ void __launch_bounds__(kGluThreads,1) expert_glu_gemm(GgufIqArgs a,Source source,int first,int last,
                                                                 const uint32_t* offsets,const uint32_t* order,
                                                                 const uint32_t* tile_starts,int slot_base) {
    extern __shared__ __align__(128) uint8_t glu_dynamic[];
    __shared__ uint32_t row_in[kTileM];
    __shared__ uint32_t row_out[kTileM];
    TileJob job;
    if(!f16_locate(a,offsets,tile_starts,first,last,int(blockIdx.y)+slot_base,int(blockIdx.x),kGluColumns,job)) return;
    const TileShared maps{nullptr,nullptr,nullptr,nullptr,row_in,row_out};
    const int tid=threadIdx.x;
    const int warp=tid/kWarp;
    const int rows=int(job.seg_rows)-job.m_base<kTileM ? int(job.seg_rows)-job.m_base : kTileM;
    const int frags=rows>kWideWarpM ? kWideFragsM : 1;
    WideAcc acc;
#pragma unroll
    for(int i=0;i<kWideFragsM;++i)
#pragma unroll
        for(int j=0;j<kWideFragsN;++j) wm::fill_fragment(acc[i][j],0.0f);
    tile_row_maps(a,order,job,tid,maps);
    __syncthreads();
    if(tid>=kGluConsumers) {
        const GluFeed<Source> producer{a,source,source.origin(a,int(job.expert-uint32_t(first))),row_in,glu_dynamic,
                                       job.n_base,tid-kGluConsumers,(a.k+kWideK-1)/kWideK};
        producer.run();
    } else if(frags==kWideFragsM) {
        glu_consume<Source,kWideFragsM>(acc,glu_dynamic,a.k,warp);
    } else {
        glu_consume<Source,1>(acc,glu_dynamic,a.k,warp);
    }
    __syncthreads();
    // The f32 tile leaves 32 rows at a time through the operand buffers.
    float* c=reinterpret_cast<float*>(glu_dynamic);
    for(int half_m=0;half_m*kWideWarpM<rows;++half_m) {
        if(warp<kGluConsumers/kWarp && (frags==1 || warp/kGluWarpsN==half_m)) {
            const int row0=frags==1 ? (warp/kGluWarpsN)*kWmmaDim : 0;
#pragma unroll
            for(int i=0;i<kWideFragsM;++i)
#pragma unroll
                for(int j=0;j<kWideFragsN;++j)
                    if(i<frags)
                        wm::store_matrix_sync(c+(row0+i*kWmmaDim)*kGluLdC+(warp%kGluWarpsN)*kWideWarpN+j*kWmmaDim,
                                              acc[i][j],kGluLdC,wm::mem_row_major);
        }
        __syncthreads();
        for(int i=tid;i<kWideWarpM*kGluColumnVectors;i+=kGluThreads) {
            const int row=i/kGluColumnVectors;
            const int col=(i%kGluColumnVectors)*kTileVecHalves;
            const uint32_t out_row=row_out[half_m*kWideWarpM+row];
            if(out_row==kNoRow || job.n_base+col>=a.n) continue;
            const float* g=c+row*kGluLdC+col;
            const float* u=g+kGluColumns;
            uint32_t words[kTileVecHalves/2];
#pragma unroll
            for(int e=0;e<kTileVecHalves/2;++e) {
                const half2 pair=__halves2half2(silu_mul_f16(__float2half_rn(g[2*e]),__float2half_rn(u[2*e])),
                                                silu_mul_f16(__float2half_rn(g[2*e+1]),__float2half_rn(u[2*e+1])));
                words[e]=*reinterpret_cast<const uint32_t*>(&pair);
            }
            *reinterpret_cast<uint4*>(static_cast<half*>(a.output)+uint64_t(out_row)*a.n+job.n_base+col)=
                make_uint4(words[0],words[1],words[2],words[3]);
        }
        __syncthreads();
    }
}

template<typename Source>
int launch_glu_gemm(const GgufIqArgs& a,const Source& source,int first,int last,const uint32_t* offsets,
                    const uint32_t* order,const uint32_t* tile_starts,cudaStream_t stream) {
    constexpr size_t kSmem=kGluStages*(kGluABytes+Source::kBytes);
    constexpr size_t kStatic=2*kTileM*sizeof(uint32_t);
    static_assert(kSmem+kStatic<=kOptInSharedBytes,"the GLU GEMM fits the SM70 shared memory");
    static_assert(size_t(kWideWarpM)*kGluLdC*sizeof(float)<=kSmem,"half the f32 output tile fits the operand buffers");
    static const cudaError_t allowed=allow_shared(expert_glu_gemm<Source>,kStatic);
    if(allowed!=cudaSuccess) return int(allowed);
    const uint64_t slots=(uint64_t(a.tokens)*a.topk+kTileM-1)/kTileM+uint64_t(last-first);
    if(slots>uint64_t(INT32_MAX)) return int(cudaErrorInvalidValue);
    const unsigned n_blocks=unsigned((a.n+kGluColumns-1)/kGluColumns);
    for(uint64_t base=0;base<slots;base+=kMaxGridY) {
        const unsigned chunk=unsigned(slots-base<kMaxGridY ? slots-base : kMaxGridY);
        expert_glu_gemm<Source><<<dim3(n_blocks,chunk),kGluThreads,kSmem,stream>>>(a,source,first,last,offsets,order,
                                                                                   tile_starts,int(base));
        const int status=int(cudaGetLastError());
        if(status) return status;
    }
    return int(cudaSuccess);
}

// Sorted offsets, route order and tile starts of a routed call, built in a.scratch (experts + 1 offsets, one index per
// route, experts + 1 tile starts).
int expert_tables(const GgufIqArgs& a,cudaStream_t stream,const uint32_t*& offsets,const uint32_t*& order,
                  const uint32_t*& tile_starts) {
    const uint64_t routes=uint64_t(a.tokens)*a.topk;
    if(!a.scratch || a.f32_output || a.topk<1 || a.experts<1 || a.experts>int(kMaxGridY) || routes>uint64_t(UINT32_MAX))
        return int(cudaErrorInvalidValue);
    uint32_t* sorted_offsets=reinterpret_cast<uint32_t*>(a.scratch);
    uint32_t* sorted_order=sorted_offsets+a.experts+1;
    uint32_t* starts=sorted_order+routes;
    iq_expert_sort<<<1,kSortThreads,a.experts*sizeof(uint32_t),stream>>>(a.ids,uint32_t(routes),a.experts,sorted_offsets,
                                                                          sorted_order);
    int status=int(cudaGetLastError());
    if(status) return status;
    iq_tile_starts<<<1,kWarp,0,stream>>>(sorted_offsets,starts,a.experts);
    status=int(cudaGetLastError());
    if(status) return status;
    offsets=sorted_offsets;
    order=sorted_order;
    tile_starts=starts;
    return int(cudaSuccess);
}
}
// tile-gemm end

// Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS or Q2_0 over whole blocks starting at column 0 (a Q2_0 window
// may start inside its first block), 32-row tiles.
extern "C" bool mistralrs_v100_gguf_tile_supported(int type,int n,int k,int column_offset) {
    return tile_type(type) && tile_window(type,k,column_offset) && n>0 && n%kWarp==0 && k>0 && k%kTileVecHalves==0
        && k%kWmmaDim==0;
}

// scratch holds, for routed weights, experts + 1 offsets, tokens * topk route indices and experts + 1 tile starts.
extern "C" int mistralrs_v100_gguf_iq_tile_gemm(const GgufIqArgs* args,cudaStream_t stream) {
    const GgufIqArgs& a=*args;
    if(!a.tiled || !a.input || a.tokens<1 || !mistralrs_v100_gguf_tile_supported(a.type,a.n,a.k,a.column_offset))
        return int(cudaErrorInvalidValue);
    const uint32_t* offsets=nullptr;
    const uint32_t* order=nullptr;
    const uint32_t* tile_starts=nullptr;
    if(a.ids) {
        const int status=expert_tables(a,stream,offsets,order,tile_starts);
        if(status) return status;
    }
    switch(a.type) {
    case 12: return launch_tile_gemm<KQuantGemv<12>>(a,offsets,order,tile_starts,stream);
    case 13: return launch_tile_gemm<KQuantGemv<13>>(a,offsets,order,tile_starts,stream);
    case 14: return launch_tile_gemm<Q6KGemv>(a,offsets,order,tile_starts,stream);
    case 16: return launch_tile_gemm<Iq2XxsGemv>(a,offsets,order,tile_starts,stream);
    case 17: return launch_tile_gemm<Iq2XsGemv>(a,offsets,order,tile_starts,stream);
    case 18: return launch_tile_gemm<Iq3XxsGemv>(a,offsets,order,tile_starts,stream);
    case 19: return launch_tile_gemm<Iq1SGemv>(a,offsets,order,tile_starts,stream);
    case 20: return launch_tile_gemm<Iq4NlGemv>(a,offsets,order,tile_starts,stream);
    case 21: return launch_tile_gemm<Iq3SGemv>(a,offsets,order,tile_starts,stream);
    case 22: return launch_tile_gemm<Iq2SGemv>(a,offsets,order,tile_starts,stream);
    case 29: return launch_tile_gemm<Iq1MGemv>(a,offsets,order,tile_starts,stream);
    case 42: return launch_tile_gemm<Q2_0Gemv>(a,offsets,order,tile_starts,stream);
    default: return launch_tile_gemm<Iq4XsGemv>(a,offsets,order,tile_starts,stream);
    }
}

// Whole blocks from column 0 of the row-tiled plane, in a format the tile GEMM decodes.
extern "C" bool mistralrs_v100_gguf_dequant_supported(int type,int k,int column_offset,int tiled) {
    return tiled && tile_type(type) && tile_window(type,k,column_offset) && k>0;
}

// rows weight rows from `start` (a multiple of 32) as F16 in `layout`, into a.output.
static int dequant_tiled(const GgufIqArgs& a,int start,int rows,F16Layout layout,cudaStream_t stream) {
    if(!mistralrs_v100_gguf_dequant_supported(a.type,a.k,a.column_offset,a.tiled) || a.f32_output || start<0
       || start%kWarp || rows<1 || start+rows>a.n || (a.k+kTileK-1)/kTileK>int(kMaxGridY))
        return int(cudaErrorInvalidValue);
    switch(a.type) {
    case 12: return launch_dequant_tiled<KQuantGemv<12>>(a,start,rows,layout,stream);
    case 13: return launch_dequant_tiled<KQuantGemv<13>>(a,start,rows,layout,stream);
    case 14: return launch_dequant_tiled<Q6KGemv>(a,start,rows,layout,stream);
    case 16: return launch_dequant_tiled<Iq2XxsGemv>(a,start,rows,layout,stream);
    case 17: return launch_dequant_tiled<Iq2XsGemv>(a,start,rows,layout,stream);
    case 18: return launch_dequant_tiled<Iq3XxsGemv>(a,start,rows,layout,stream);
    case 19: return launch_dequant_tiled<Iq1SGemv>(a,start,rows,layout,stream);
    case 20: return launch_dequant_tiled<Iq4NlGemv>(a,start,rows,layout,stream);
    case 21: return launch_dequant_tiled<Iq3SGemv>(a,start,rows,layout,stream);
    case 22: return launch_dequant_tiled<Iq2SGemv>(a,start,rows,layout,stream);
    case 29: return launch_dequant_tiled<Iq1MGemv>(a,start,rows,layout,stream);
    case 42: return launch_dequant_tiled<Q2_0Gemv>(a,start,rows,layout,stream);
    default: return launch_dequant_tiled<Iq4XsGemv>(a,start,rows,layout,stream);
    }
}

// rows weight rows from `start` (a multiple of 32) as F16, column-major with leading dimension `rows`, into a.output.
extern "C" int mistralrs_v100_gguf_iq_dequant_tiled(const GgufIqArgs* args,int start,int rows,cudaStream_t stream) {
    return dequant_tiled(*args,start,rows,column_major_layout(rows),stream);
}

// Formats with an I8 copy: their decodes are d * (L * k) with L * k exact in f16.
static bool i8_type(int type) {
    return type==16 || type==17 || type==18 || type==20 || type==21 || type==22 || type==29 || type==42;
}

static int i8_shift(int type) { return type==17 || type==22 || type==29 ? kI8NarrowShift : kI8Shift; }

// Bytes of one expert's I8 copy: n rows of k codes, and k >> shift records per row.
static uint64_t i8_expert_bytes(int type,int n,int k) {
    return uint64_t(n)*uint64_t(k)+uint64_t(n)*uint64_t(k>>i8_shift(type))*sizeof(uint32_t);
}

// The I8 copy of `rows` slab rows (experts of n rows) from `base`.
static I8Copy i8_copy(void* base,int type,int rows,int n,int k) {
    uint8_t* codes=static_cast<uint8_t*>(base);
    half* factors=reinterpret_cast<half*>(codes+uint64_t(rows)*uint64_t(k));
    const int shift=i8_shift(type);
    return {codes,factors,factors+uint64_t(rows)*uint64_t(k>>shift),rows,shift,n};
}

// The tile GEMM's formats with an I8 copy, over windows whose kI8Group-value groups lie in one block.
extern "C" bool mistralrs_v100_gguf_expert_i8_supported(int type,int n,int k,int column_offset) {
    return i8_type(type) && mistralrs_v100_gguf_tile_supported(type,n,k,column_offset) && k%kI8Group==0
        && column_offset%kI8Group==0;
}

// rows weight rows from `start` (a multiple of 32) as the I8 copy `copy`.
static int dequant_i8(const GgufIqArgs& a,int start,int rows,const I8Copy& copy,cudaStream_t stream) {
    if(!a.tiled || !mistralrs_v100_gguf_expert_i8_supported(a.type,a.n,a.k,a.column_offset) || start<0 || copy.n<1
       || start%copy.n || rows%copy.n || copy.n%kWarp || rows<1 || start+rows>a.n || rows>copy.rows
       || (a.k+kTileK-1)/kTileK>int(kMaxGridY))
        return int(cudaErrorInvalidValue);
    switch(a.type) {
    case 16: return launch_dequant_i8<Iq2XxsGemv>(a,start,rows,copy,stream);
    case 17: return launch_dequant_i8<Iq2XsGemv>(a,start,rows,copy,stream);
    case 18: return launch_dequant_i8<Iq3XxsGemv>(a,start,rows,copy,stream);
    case 20: return launch_dequant_i8<Iq4NlGemv>(a,start,rows,copy,stream);
    case 21: return launch_dequant_i8<Iq3SGemv>(a,start,rows,copy,stream);
    case 22: return launch_dequant_i8<Iq2SGemv>(a,start,rows,copy,stream);
    case 29: return launch_dequant_i8<Iq1MGemv>(a,start,rows,copy,stream);
    default: return launch_dequant_i8<Q2_0Gemv>(a,start,rows,copy,stream);
    }
}

// Experts per group when `fit` of them fit the slab: as few groups as that allows, of even size.
static int expert_group(int experts,uint64_t fit) {
    const uint64_t groups=(uint64_t(experts)+fit-1)/fit;
    return int((uint64_t(experts)+groups-1)/groups);
}

// Copy of the experts a routed prefill call goes through (ExpertCopy in mistralrs-quant's capability.rs).
constexpr int kExpertCopyF16 = 0;
constexpr int kExpertCopyI8 = 1;

// Schedules of a fused routed MoE call (MoeSchedule in mistralrs-quant's capability.rs).
constexpr int kMoeSerial = 0;
constexpr int kMoePipelined = 1;
// Byte boundary of the slab regions of a pipelined call.
constexpr uint64_t kSlabAlign = 256;
// Most GLU or down groups a pipelined plan is searched over.
constexpr int kMoeMaxJobs = 64;

// I8 when `copy` asks for it and the stack has one, else F16.
static bool expert_i8(const GgufIqArgs& a,int copy) {
    return copy==kExpertCopyI8 && mistralrs_v100_gguf_expert_i8_supported(a.type,a.n,a.k,a.column_offset);
}

static uint64_t expert_copy_bytes(const GgufIqArgs& a,bool i8) {
    return i8 ? i8_expert_bytes(a.type,a.n,a.k) : uint64_t(a.n)*uint64_t(a.k)*sizeof(half);
}

static int group_last(int first,int group,int experts) { return first+group<experts ? first+group : experts; }

// A stack a routed call through copies takes, with its routing and F16 activations.
static bool copied_stack(const GgufIqArgs& a,int copy) {
    return a.tiled && a.input && (a.ids || a.scratch) && a.tokens>0 && (copy==kExpertCopyF16 || copy==kExpertCopyI8)
        && uint64_t(a.n)*uint64_t(a.experts)<=uint64_t(INT32_MAX)
        && mistralrs_v100_gguf_tile_supported(a.type,a.n,a.k,a.column_offset);
}

// Gate and up stacks the GLU GEMM takes: up has gate's routing, input, format and shape.
static bool glu_pair(const GgufIqArgs& a,const GgufIqArgs* up,int copy) {
    return up && a.ids && copied_stack(a,copy) && !a.f32_output && a.n<=kWideN && up->tiled && up->type==a.type
        && up->n==a.n && up->k==a.k && up->experts==a.experts && up->row_bytes==a.row_bytes
        && up->column_offset==a.column_offset;
}

struct ExpertTables {
    const uint32_t* offsets;
    const uint32_t* order;
    const uint32_t* tile_starts;
};

static int sort_experts(const GgufIqArgs& a,cudaStream_t stream,ExpertTables& t) {
    return expert_tables(a,stream,t.offsets,t.order,t.tile_starts);
}

static int existing_tables(const GgufIqArgs& a,ExpertTables& t) {
    const uint64_t routes=uint64_t(a.tokens)*a.topk;
    if(!a.scratch || a.f32_output || a.topk<1 || a.experts<1 || a.experts>int(kMaxGridY) || routes>uint64_t(UINT32_MAX))
        return int(cudaErrorInvalidValue);
    const uint32_t* const offsets=reinterpret_cast<const uint32_t*>(a.scratch);
    const uint32_t* const order=offsets+a.experts+1;
    const uint32_t* const starts=order+routes;
    t={offsets,order,starts};
    return int(cudaSuccess);
}

// sort_experts with all of an SM's shared memory for each kernel, so that no decode CTA of a pipelined call lands
// next to the one-CTA sort and tile starts that the first GEMM waits for.
static int sort_experts_alone(const GgufIqArgs& a,cudaStream_t stream,ExpertTables& t) {
    const uint64_t routes=uint64_t(a.tokens)*a.topk;
    if(!a.scratch || a.experts>int(kMaxGridY) || routes>uint64_t(UINT32_MAX)) return int(cudaErrorInvalidValue);
    static const cudaError_t sort_allowed=allow_shared(iq_expert_sort,0);
    static const cudaError_t starts_allowed=allow_shared(iq_tile_starts,0);
    if(sort_allowed!=cudaSuccess) return int(sort_allowed);
    if(starts_allowed!=cudaSuccess) return int(starts_allowed);
    uint32_t* const offsets=reinterpret_cast<uint32_t*>(a.scratch);
    uint32_t* const order=offsets+a.experts+1;
    uint32_t* const starts=order+routes;
    iq_expert_sort<<<1,kSortThreads,kOptInSharedBytes,stream>>>(a.ids,uint32_t(routes),a.experts,offsets,order);
    int status=int(cudaGetLastError());
    if(status) return status;
    iq_tile_starts<<<1,kWarp,kOptInSharedBytes,stream>>>(offsets,starts,a.experts);
    status=int(cudaGetLastError());
    t={offsets,order,starts};
    return status;
}

// The copies of experts [first, last) of `a` into `slab`, slab row 0 = expert first.
static int decode_experts(const GgufIqArgs& a,bool i8,int first,int last,uint8_t* slab,cudaStream_t stream) {
    GgufIqArgs dequant=a;
    dequant.n=a.n*a.experts;
    const int rows=(last-first)*a.n;
    if(i8) return dequant_i8(dequant,first*a.n,rows,i8_copy(slab,a.type,rows,a.n,a.k),stream);
    dequant.output=slab;
    return dequant_tiled(dequant,first*a.n,rows,expert_layout(a.n,a.k),stream);
}

// expert_wide_gemm of the routes of experts [first, last) over decode_experts' copies in `slab`.
static int multiply_experts(const GgufIqArgs& a,bool i8,int first,int last,uint8_t* slab,const ExpertTables& t,
                            cudaStream_t stream,bool compact=false) {
    const int rows=(last-first)*a.n;
    if(i8) {
        return launch_i8_wide_gemm(a,i8_copy(slab,a.type,rows,a.n,a.k),first,last,t.offsets,t.order,t.tile_starts,
                                   stream,compact);
    }
    return launch_f16_wide_gemm(a,reinterpret_cast<const half*>(slab),expert_layout(a.n,a.k),first,last,t.offsets,
                                t.order,t.tile_starts,stream);
}

// Gate and up copies of experts [first, last) of a group of `group`: gate at `slab`, up `group` experts' copies on.
static int decode_glu(const GgufIqArgs& gate,const uint8_t* up_weight,bool i8,int group,int first,int last,
                      uint8_t* slab,cudaStream_t stream) {
    const int status=decode_experts(gate,i8,first,last,slab,stream);
    if(status) return status;
    GgufIqArgs up=gate;
    up.weight=up_weight;
    return decode_experts(up,i8,first,last,slab+uint64_t(group)*expert_copy_bytes(gate,i8),stream);
}

// The GLU GEMM of the routes of experts [first, last) over decode_glu's copies in `slab`.
static int multiply_glu(const GgufIqArgs& gate,bool i8,int group,int first,int last,uint8_t* slab,const ExpertTables& t,
                        cudaStream_t stream) {
    const int rows=(last-first)*gate.n;
    uint8_t* const up=slab+uint64_t(group)*expert_copy_bytes(gate,i8);
    if(i8) {
        const I8Glu source{i8_copy(slab,gate.type,rows,gate.n,gate.k),i8_copy(up,gate.type,rows,gate.n,gate.k)};
        return launch_glu_gemm(gate,source,first,last,t.offsets,t.order,t.tile_starts,stream);
    }
    return launch_glu_gemm(gate,F16Glu{reinterpret_cast<const half*>(slab),reinterpret_cast<const half*>(up),
                                       expert_layout(gate.n,gate.k)},first,last,t.offsets,t.order,t.tile_starts,stream);
}

// Routed experts through a copy, I8 when `copy` asks for it and the stack has one, else F16: `workspace` holds
// `workspace_bytes`, which the experts go through in even groups of as many as fit, each decoded by iq_dequant_i8 or
// iq_dequant_tiled and multiplied by expert_wide_gemm. Scratch as for the tile GEMM.
static int run_expert_f16(const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,
                          cudaStream_t stream,bool compact) {
    const GgufIqArgs& a=*args;
    const bool i8=expert_i8(a,copy);
    const uint64_t per_expert=expert_copy_bytes(a,i8);
    if(!copied_stack(a,copy) || !workspace || workspace_bytes<per_expert) return int(cudaErrorInvalidValue);
    ExpertTables tables;
    int status=a.ids ? sort_experts(a,stream,tables) : existing_tables(a,tables);
    const int group=expert_group(a.experts,workspace_bytes/per_expert);
    uint8_t* const slab=static_cast<uint8_t*>(workspace);
    for(int first=0;!status && first<a.experts;first+=group) {
        const int last=group_last(first,group,a.experts);
        status=decode_experts(a,i8,first,last,slab,stream);
        if(!status) status=multiply_experts(a,i8,first,last,slab,tables,stream,compact);
    }
    return status;
}

extern "C" int mistralrs_v100_gguf_iq_expert_f16(const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,
                                                 cudaStream_t stream) {
    return run_expert_f16(args,copy,workspace,workspace_bytes,stream,false);
}

// Gate and up stacks of n rows per expert fit one fused GLU CTA.
extern "C" bool mistralrs_v100_gguf_expert_glu_supported(int n) { return n>0 && n<=kWideN; }

// up * silu(gate) of a routed call through copies of both stacks (`copy` as for mistralrs_v100_gguf_iq_expert_f16),
// into gate->output [routes, n] f16; up has gate's routing, input, format and shape. `workspace` holds the gate and up
// copies of each group of experts that fits.
extern "C" int mistralrs_v100_gguf_iq_expert_glu_f16(const GgufIqArgs* gate,const GgufIqArgs* up,int copy,void* workspace,
                                                     uint64_t workspace_bytes,cudaStream_t stream) {
    const GgufIqArgs& a=*gate;
    const bool i8=expert_i8(a,copy);
    const uint64_t per_expert=2*expert_copy_bytes(a,i8);
    if(!glu_pair(a,up,copy) || !workspace || workspace_bytes<per_expert) return int(cudaErrorInvalidValue);
    ExpertTables tables;
    int status=sort_experts(a,stream,tables);
    const int group=expert_group(a.experts,workspace_bytes/per_expert);
    uint8_t* const slab=static_cast<uint8_t*>(workspace);
    for(int first=0;!status && first<a.experts;first+=group) {
        const int last=group_last(first,group,a.experts);
        status=decode_glu(a,up->weight,i8,group,first,last,slab,stream);
        if(!status) status=multiply_glu(a,i8,group,first,last,slab,tables,stream);
    }
    return status;
}

// Most slab regions a pipelined call cycles its jobs through. Each GLU launch spans every route, so a GLU group costs
// a launch's tail and its CTAs past the group: a third region is worth at most this many more GLU groups than two.
constexpr int kMoeRegions = 3;
constexpr int kMoeExtraGluGroups = 1;
constexpr int kExpertOverlapRegions = 2;

namespace resident_wide192 {
constexpr int kColumns = 192;
constexpr int kWarpColumns = 96;
constexpr int kFragments = kWarpColumns / kWmmaDim;
constexpr int kPitch = kColumns + 16;
constexpr int kOutputPitch = kColumns + 4;
constexpr int kVectors = kColumns / kTileVecHalves;
constexpr int kLoads = kWideK * kVectors / kWideThreads;
constexpr int kRows = 576;
constexpr int kHidden = 5120;
constexpr size_t kBBytes = size_t(kWideK) * kPitch * sizeof(half);
constexpr size_t kSideBytes = size_t(2 * (kWideK / 16)) * kColumns * sizeof(half);
constexpr size_t kStageBytes = kWideABytes + kBBytes;
constexpr size_t kDynamicBytes = 2 * (kStageBytes + kSideBytes);
constexpr size_t kStaticBytes = 2 * kTileM * sizeof(uint32_t);
constexpr size_t kSharedBytes = kDynamicBytes + kStaticBytes;
static_assert(kRows % kColumns == 0 && kLoads == 6, "whole 192-column tiles");
static_assert(kSharedBytes == 40448 && 2 * kSharedBytes <= kOptInSharedBytes, "two CTAs fit SM70 shared memory");
static_assert(size_t(kWideWarpM) * kOutputPitch * sizeof(float) <= 2 * kStageBytes, "epilogue fits operands");

using Acc = TileAcc[kWideFragsM][kFragments];

struct Source {
    struct Loads { uint2 codes[kLoads]; uint4 operands[kLoads]; };
    struct Origin { uint64_t codes, row; };
    I8Copy copy;

    __device__ __forceinline__ Origin origin(const GgufIqArgs& a, int expert, int n) const {
        return {uint64_t(expert) * a.k * a.n + n, uint64_t(expert) * a.n + n};
    }
    __device__ __forceinline__ void load(const GgufIqArgs& a, Origin o, int k0, int tid, Loads& p) const {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int v = tid + i * kWideThreads;
            p.codes[i] = *reinterpret_cast<const uint2*>(copy.codes + o.codes + uint64_t(k0 + v / kVectors) * a.n
                                                        + (v % kVectors) * kTileVecHalves);
        }
    }
    __device__ __forceinline__ uint4 load_side(Origin o, int k0, int tid) const {
        if (tid >= i8_side_vectors<kColumns>(copy.shift)) return make_uint4(0, 0, 0, 0);
        int plane, part, column;
        i8_side_place<kColumns>(tid, copy.shift, plane, part, column);
        return *reinterpret_cast<const uint4*>((plane ? copy.scales : copy.factors)
                                              + uint64_t((k0 >> copy.shift) + part) * copy.rows + o.row + column);
    }
    __device__ __forceinline__ void store_side(uint4 value, int tid, uint8_t* side) const {
        if (tid < i8_side_vectors<kColumns>(copy.shift)) reinterpret_cast<uint4*>(side)[tid] = value;
    }
    __device__ __forceinline__ void convert(Loads& p, const uint8_t* side, int tid) const {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int v = tid + i * kWideThreads;
            p.operands[i] = i8_rebuild<kColumns>(p.codes[i], side, copy.shift, v / kVectors,
                                               (v % kVectors) * kTileVecHalves);
        }
    }
    __device__ __forceinline__ void store(const Loads& p, int tid, uint8_t* stage) const {
        half* b = reinterpret_cast<half*>(stage + kWideABytes);
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int v = tid + i * kWideThreads;
            *reinterpret_cast<uint4*>(b + (v / kVectors) * kPitch + (v % kVectors) * kTileVecHalves) = p.operands[i];
        }
    }
};

__device__ __forceinline__ void mma(Acc& acc, const uint8_t* stage, int warp) {
    const half* a = reinterpret_cast<const half*>(stage) + (warp / 2) * kWideWarpM * kWideLdA;
    const half* b = reinterpret_cast<const half*>(stage + kWideABytes);
    const int n = (warp % 2) * kWarpColumns;
#pragma unroll 2
    for (int kk = 0; kk < kWideK; kk += kWmmaDim) {
        wm::fragment<wm::matrix_a, kWmmaDim, kWmmaDim, kWmmaDim, half, wm::row_major> fa[kWideFragsM];
#pragma unroll
        for (int i = 0; i < kWideFragsM; ++i) wm::load_matrix_sync(fa[i], a + i * kWmmaDim * kWideLdA + kk, kWideLdA);
#pragma unroll
        for (int j = 0; j < kFragments; ++j) {
            wm::fragment<wm::matrix_b, kWmmaDim, kWmmaDim, kWmmaDim, half, wm::row_major> fb;
            wm::load_matrix_sync(fb, b + kk * kPitch + n + j * kWmmaDim, kPitch);
#pragma unroll
            for (int i = 0; i < kWideFragsM; ++i) wm::mma_sync(acc[i][j], fa[i], fb, acc[i][j]);
        }
    }
}

struct Job {
    GgufIqArgs a;
    Source source;
    ExpertTables tables;
    int first, last;
    uint32_t* writes;
};

template<bool Probe>
__device__ __forceinline__ void body(const Job& call, int slot) {
    extern __shared__ __align__(128) uint8_t dynamic[];
    __shared__ uint32_t row_in[kTileM], row_out[kTileM];
    const GgufIqArgs& a = call.a;
    const Source& source = call.source;
    TileJob job;
    if (!f16_locate(a, call.tables.offsets, call.tables.tile_starts, call.first, call.last, slot,
                    int(blockIdx.x), kColumns, job)) return;
    const int tid = threadIdx.x, warp = tid / kWarp;
    const TileShared maps{nullptr, nullptr, nullptr, nullptr, row_in, row_out};
    const auto origin = source.origin(a, int(job.expert) - call.first, job.n_base);
    Acc acc;
#pragma unroll
    for (int i = 0; i < kWideFragsM; ++i)
#pragma unroll
        for (int j = 0; j < kFragments; ++j) wm::fill_fragment(acc[i][j], 0.0f);
    tile_row_maps(a, call.tables.order, job, tid, maps);
    __syncthreads();
    ALoads<kWideThreads> pa;
    Source::Loads pb;
    uint8_t* const side = dynamic + 2 * kStageBytes;
    prefetch_a(a, row_in, 0, kWideK, tid, pa);
    source.load(a, origin, 0, tid, pb);
    source.store_side(source.load_side(origin, 0, tid), tid, side);
    source.store_side(source.load_side(origin, kWideK, tid), tid, side + kSideBytes);
    __syncthreads();
    source.convert(pb, side, tid);
    store_a(pa, tid, dynamic);
    source.store(pb, tid, dynamic);
    __syncthreads();
    int stage = 0;
    for (int k0 = 0; k0 < a.k; k0 += kWideK) {
        const int next = k0 + kWideK, step = k0 / kWideK;
        uint4 ps = make_uint4(0, 0, 0, 0);
        if (next < a.k) {
            prefetch_a(a, row_in, next, kWideK, tid, pa);
            source.load(a, origin, next, tid, pb);
            if (next + kWideK < a.k) ps = source.load_side(origin, next + kWideK, tid);
        }
        mma(acc, dynamic + stage * kStageBytes, warp);
        if (next < a.k) {
            source.convert(pb, side + (step + 1) % 2 * kSideBytes, tid);
            store_a(pa, tid, dynamic + (stage ^ 1) * kStageBytes);
            source.store(pb, tid, dynamic + (stage ^ 1) * kStageBytes);
            if (next + kWideK < a.k) source.store_side(ps, tid, side + step % 2 * kSideBytes);
        }
        __syncthreads();
        stage ^= 1;
    }
    float* c = reinterpret_cast<float*>(dynamic);
    for (int half_m = 0; half_m < kTileM / kWideWarpM; ++half_m) {
        if (warp / 2 == half_m) {
#pragma unroll
            for (int i = 0; i < kWideFragsM; ++i)
#pragma unroll
                for (int j = 0; j < kFragments; ++j)
                    wm::store_matrix_sync(c + i * kWmmaDim * kOutputPitch + (warp % 2) * kWarpColumns + j * kWmmaDim,
                                          acc[i][j], kOutputPitch, wm::mem_row_major);
        }
        __syncthreads();
        if (a.f32_output) {
            for (int i = tid; i < kWideWarpM * kColumns; i += kWideThreads) {
                const uint32_t row = row_out[half_m * kWideWarpM + i / kColumns];
                if (row == kNoRow) continue;
                const uint64_t out = uint64_t(row) * a.n + job.n_base + i % kColumns;
                store_output(a, out, c[(i / kColumns) * kOutputPitch + i % kColumns]);
                if constexpr (Probe) atomicAdd(call.writes + out, 1u);
            }
        } else {
            for (int i = tid; i < kWideWarpM * kVectors; i += kWideThreads) {
                const uint32_t row = row_out[half_m * kWideWarpM + i / kVectors];
                if (row == kNoRow) continue;
                const int col = (i % kVectors) * kTileVecHalves;
                const uint64_t out = uint64_t(row) * a.n + job.n_base + col;
                const float* sum = c + (i / kVectors) * kOutputPitch + col;
                *reinterpret_cast<uint4*>(static_cast<half*>(a.output) + out) =
                    make_uint4(pack_half2(sum[0], sum[1]), pack_half2(sum[2], sum[3]),
                               pack_half2(sum[4], sum[5]), pack_half2(sum[6], sum[7]));
                if constexpr (Probe)
                    for (int j = 0; j < kTileVecHalves; ++j) atomicAdd(call.writes + out + j, 1u);
            }
        }
        __syncthreads();
    }
}

template<bool Compact, bool Probe>
__global__ void __launch_bounds__(kWideThreads, 2) kernel(Job call, int slot_base) {
    if constexpr (Compact) {
        const unsigned active = call.tables.tile_starts[call.last] - call.tables.tile_starts[call.first];
        for (unsigned slot = blockIdx.y; slot < active; slot += gridDim.y) body<Probe>(call, int(slot));
    } else {
        body<Probe>(call, int(blockIdx.y) + slot_base);
    }
}

constexpr int kMinTokens = 768;
constexpr int kTopk = 6;
constexpr int kIq2Xs = 17, kIq1M = 29;

bool supports(const GgufIqArgs& a) {
    return (a.type == kIq2Xs || a.type == kIq1M) && a.n == kRows && a.k == kHidden && a.column_offset == 0
        && a.tokens >= kMinTokens && a.topk == kTopk && a.f32_output == 0;
}

int multiply(const GgufIqArgs& a, int first, int last, uint8_t* slab, const ExpertTables& tables, cudaStream_t stream) {
    static const auto carved = cudaFuncSetAttribute(kernel<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    int(cudaSharedmemCarveoutMaxShared));
    if (carved != cudaSuccess) return int(carved);
    constexpr unsigned n_blocks = kRows / kColumns;
    constexpr unsigned cap = (kCompactWideCtas + n_blocks - 1) / n_blocks;
    const uint64_t slots = (uint64_t(a.tokens) * a.topk + kTileM - 1) / kTileM + last - first;
    const unsigned chunk = unsigned(slots < cap ? slots : cap);
    const Job call{a, {i8_copy(slab, a.type, (last - first) * a.n, a.n, a.k)}, tables, first, last, nullptr};
    kernel<true, false><<<dim3(n_blocks, chunk), kWideThreads, kDynamicBytes, stream>>>(call, 0);
    return int(cudaGetLastError());
}
}

namespace resident_packed_b64 {
constexpr int kPackedRows = 64;
constexpr int kMediumRows = 2 * kPackedRows;
constexpr int kExtendedRows = kMediumRows + kPackedRows;
constexpr int kQuantK = 256;
constexpr int kExperts = 384;
constexpr int kGateRows256 = 256, kGateRows512 = 512, kGateRows768 = 768;
constexpr int kGateRows = 576, kGateRowsTp8 = 288, kGateK = 5120;
constexpr int kDownRows = 1280, kDownRowsTp8 = 640, kDownK = 2304;
constexpr int kBlockDownRows = 5120, kBlockDownK256 = 256, kBlockDownK512 = 512, kBlockDownK768 = 768;
constexpr int kRawTiles = kWideN / kWarp;
constexpr int kGluHalfN = kWideWarpN;
constexpr int kGluHalfTiles = (kGluHalfN + kWarp - 1) / kWarp;
constexpr int kGluRawTiles = 2 * kGluHalfTiles;
constexpr int kGluHalfVectors = kGluHalfN / kTileVecHalves;
constexpr float kDsv41SwigluLimit = 10.0f;
constexpr size_t kStageBytes = kWideABytes + I8WideLongK::kBytes;
constexpr size_t kStaticBytes = 2 * kTileM * sizeof(uint32_t);
constexpr int kChunkRows = 4096, kTopk = 6;
constexpr int kTailMinRows = 9;
constexpr int kIq2Xxs = 16, kIq2Xs = 17, kIq1M = 29;

static_assert(kTileM == kPackedRows && kTileK == kQuantK && kWideN == 160 && kWideK == 32);
static_assert(kGluHalfN == 80 && kGluHalfTiles == 3 && kGluRawTiles == 6 && kGluHalfVectors == 10);
static_assert((kGluHalfN % kWarp) + kGluHalfN <= kGluHalfTiles * kWarp);
static_assert(kWideN % kWarp == 0 && kQuantK % kWideK == 0);
static_assert(kStageBytes == 16384 && kStaticBytes == 512);
static_assert(2 * kStageBytes + kWideN * Iq2XsGemv::kBytes + kStaticBytes == 45120);
static_assert(2 * 45120 <= kOptInSharedBytes && 45120 <= kDefaultSharedBytes);
static_assert(2 * kStageBytes + kGluRawTiles * kWarp * Iq2XsGemv::kBytes + kStaticBytes <= kDefaultSharedBytes);
static_assert(2 * (2 * kStageBytes + kGluRawTiles * kWarp * Iq2XsGemv::kBytes + kStaticBytes) <= kOptInSharedBytes);
static_assert(size_t(kWideWarpM) * kWideLdC * sizeof(float) <= 2 * kStageBytes);

template<int PackedRows>
__host__ __device__ constexpr unsigned heavy_tiles(unsigned count) {
    return count > PackedRows ? (count + kPackedRows - 1) / kPackedRows : 0;
}

template<int PackedRows>
__global__ void heavy_starts(const uint32_t* offsets, uint32_t* starts, int experts) {
    const int lane = threadIdx.x;
    const int count = (experts + kWarp - 1) / kWarp;
    const int first = lane * count, last = first + count < experts ? first + count : experts;
    uint32_t local = 0;
    for (int e = first; e < last; ++e) local += heavy_tiles<PackedRows>(offsets[e + 1] - offsets[e]);
    uint32_t prefix = local;
#pragma unroll
    for (int stride = 1; stride < kWarp; stride *= 2) {
        const uint32_t prior = __shfl_up_sync(0xffffffffu, prefix, stride);
        if (lane >= stride) prefix += prior;
    }
    uint32_t running = prefix - local;
    for (int e = first; e < last; ++e) {
        starts[e] = running;
        running += heavy_tiles<PackedRows>(offsets[e + 1] - offsets[e]);
    }
    if (lane == kWarp - 1) starts[experts] = prefix;
}

template<typename Format>
__device__ __forceinline__ void load_packed(const GgufIqArgs& a, int expert, int n, int k, int tid, uint8_t* raw) {
    constexpr int kTileBytes = Format::kBytes * kWarp;
    constexpr int kVectors = kTileBytes / sizeof(uint4);
    const int available = (a.n - n) / kWarp;
    const int tiles = available < kRawTiles ? available : kRawTiles;
    const uint64_t first = (uint64_t(expert) * a.n + n) / kWarp;
    for (int v = tid; v < tiles * kVectors; v += kWideThreads) {
        const auto* source = a.weight + (first + v / kVectors) * a.row_bytes * kWarp + k * kTileBytes;
        reinterpret_cast<uint4*>(raw)[v] = __ldcs(reinterpret_cast<const uint4*>(source) + v % kVectors);
    }
}

template<typename Format>
__device__ __forceinline__ void unpack_b(const uint8_t* raw, int cols, int group, int tid, uint8_t* stage) {
    constexpr int pitch = I8WideLongK::kLdB;
    half* b = reinterpret_cast<half*>(stage + kWideABytes);
    for (int col = tid; col < kWideN; col += kWideThreads) {
        if (col >= cols) {
#pragma unroll
            for (int kk = 0; kk < kWideK; ++kk) b[kk * pitch + col] = __ushort_as_half(0);
            continue;
        }
        const EncodedBlock block{raw + col / kWarp * Format::kBytes * kWarp + col % kWarp, kWarp};
        uint32_t words[kI8Words];
        half factor[2];
        I8Decode<Format>::values(block, group, words, factor);
        const half d = i8_scale<Format>(block);
        const half2 scale = __halves2half2(d, d);
        const uint32_t negated = kI8NegatedBias;
#pragma unroll
        for (int w = 0; w < kI8Words; ++w) {
            const half l = factor[(w * 4) >> I8Decode<Format>::kShift];
            const half2 local = __halves2half2(l, l);
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const uint32_t biased = __byte_perm(words[w], kI8Exponents, pair ? 0x4342 : 0x4140);
                const half2 signed_code = __hadd2(*reinterpret_cast<const half2*>(&biased),
                                                  *reinterpret_cast<const half2*>(&negated));
                const half2 value = __hmul2(__hmul2(signed_code, local), scale);
                const int kk = w * 4 + pair * 2;
                b[kk * pitch + col] = __low2half(value);
                b[(kk + 1) * pitch + col] = __high2half(value);
            }
        }
    }
}

template<typename Format, int kLoaderThreads = kWideThreads>
__device__ __forceinline__ void load_packed_glu(
    const GgufIqArgs& a, const uint8_t* up_weight, int expert, int n_base, int block, int tid, uint8_t* raw) {
    constexpr int kTileBytes = Format::kBytes * kWarp;
    constexpr int kVectors = kTileBytes / sizeof(uint4);
    const int first_tile = n_base / kWarp;
    const int available = a.n / kWarp - first_tile;
    const int tiles = available < kGluHalfTiles ? available : kGluHalfTiles;
    const int half_vectors = tiles * kVectors;
    const uint64_t base_tile = uint64_t(expert) * (a.n / kWarp) + first_tile;
    auto* raw_gate = reinterpret_cast<uint4*>(raw);
    auto* raw_up = reinterpret_cast<uint4*>(raw + kGluHalfTiles * kTileBytes);
    for (int v = tid; v < 2 * half_vectors; v += kLoaderThreads) {
        const bool is_up = v >= half_vectors;
        const int local_v = is_up ? v - half_vectors : v;
        const uint64_t offset = (base_tile + local_v / kVectors) * a.row_bytes * kWarp + uint64_t(block) * kTileBytes;
        const uint8_t* weight = is_up ? up_weight : a.weight;
        (is_up ? raw_up : raw_gate)[local_v] =
            __ldcs(reinterpret_cast<const uint4*>(weight + offset) + local_v % kVectors);
    }
}

template<typename Format, int kUnpackThreads = kWideThreads>
__device__ __forceinline__ void unpack_b_glu(
    const uint8_t* raw, int cols, int tile_offset, int group, int tid, uint8_t* stage) {
    constexpr int pitch = I8WideLongK::kLdB;
    constexpr int kTileBytes = Format::kBytes * kWarp;
    half* b = reinterpret_cast<half*>(stage + kWideABytes);
    for (int col = tid; col < kWideN; col += kUnpackThreads) {
        const int local_col = col < kGluHalfN ? col : col - kGluHalfN;
        if (local_col >= cols) {
#pragma unroll
            for (int kk = 0; kk < kWideK; ++kk) b[kk * pitch + col] = __ushort_as_half(0);
            continue;
        }
        const uint8_t* raw_plane = col < kGluHalfN ? raw : raw + kGluHalfTiles * kTileBytes;
        const int tiled_col = tile_offset + local_col;
        const EncodedBlock block{raw_plane + (tiled_col / kWarp) * kTileBytes + (tiled_col % kWarp), kWarp};
        uint32_t words[kI8Words];
        half factor[2];
        I8Decode<Format>::values(block, group, words, factor);
        const half d = i8_scale<Format>(block);
        const half2 scale = __halves2half2(d, d);
        const uint32_t negated = kI8NegatedBias;
#pragma unroll
        for (int w = 0; w < kI8Words; ++w) {
            const half l = factor[(w * 4) >> I8Decode<Format>::kShift];
            const half2 local = __halves2half2(l, l);
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const uint32_t biased = __byte_perm(words[w], kI8Exponents, pair ? 0x4342 : 0x4140);
                const half2 signed_code = __hadd2(*reinterpret_cast<const half2*>(&biased),
                                                  *reinterpret_cast<const half2*>(&negated));
                const half2 value = __hmul2(__hmul2(signed_code, local), scale);
                const int kk = w * 4 + pair * 2;
                b[kk * pitch + col] = __low2half(value);
                b[(kk + 1) * pitch + col] = __high2half(value);
            }
        }
    }
}

__device__ __forceinline__ float dsv41_clamp_gate(float g) {
    return g > kDsv41SwigluLimit ? kDsv41SwigluLimit : g;
}

__device__ __forceinline__ float dsv41_clamp_up(float u) {
    return u > kDsv41SwigluLimit ? kDsv41SwigluLimit : (u < -kDsv41SwigluLimit ? -kDsv41SwigluLimit : u);
}

__device__ __forceinline__ float dsv41_silu(float v) {
    return v / (1.0f + expf(-v));
}

__device__ __forceinline__ half dsv41_swiglu_act(float gate_sum, float up_sum, float weight) {
    const half gate = __float2half_rn(gate_sum);
    const half up = __float2half_rn(up_sum);
    const float g = dsv41_clamp_gate(__half2float(gate));
    const float u = dsv41_clamp_up(__half2float(up));
    return __float2half_rn((dsv41_silu(g) * u) * weight);
}

__device__ __forceinline__ uint32_t pack_swiglu_half2(float g0, float g1, float u0, float u1, float weight) {
    const half2 pair = __halves2half2(dsv41_swiglu_act(g0, u0, weight), dsv41_swiglu_act(g1, u1, weight));
    return *reinterpret_cast<const uint32_t*>(&pair);
}

template<typename Format>
__device__ __forceinline__ void packed_glu_tile(
    const GgufIqArgs& a, const uint8_t* up_weight, const float* route_weights, const uint32_t* order,
    const TileJob& job, uint8_t* dynamic, uint32_t* row_in, uint32_t* row_out) {
    const int tid = threadIdx.x, warp = tid / kWarp, n_base = job.n_base;
    const int cols = a.n - n_base < kGluHalfN ? a.n - n_base : kGluHalfN;
    const int tile_offset = n_base % kWarp;
    const TileShared maps{nullptr, nullptr, nullptr, nullptr, row_in, row_out};
    tile_row_maps(a, order, job, tid, maps);
    WideAcc acc;
#pragma unroll
    for (int i = 0; i < kWideFragsM; ++i)
#pragma unroll
        for (int j = 0; j < kWideFragsN; ++j) wm::fill_fragment(acc[i][j], 0.0f);
    uint8_t* raw = dynamic + 2 * kStageBytes;
    ALoads<kWideThreads> pa;
    for (int block = 0; block < a.k / kQuantK; ++block) {
        load_packed_glu<Format>(a, up_weight, int(job.expert), n_base, block, tid, raw);
        __syncthreads();
        prefetch_a(a, row_in, block * kQuantK, kWideK, tid, pa);
        store_a(pa, tid, dynamic);
        unpack_b_glu<Format>(raw, cols, tile_offset, 0, tid, dynamic);
        __syncthreads();
#pragma unroll 1
        for (int group = 0; group < kQuantK / kWideK; ++group) {
            const int stage = group % 2;
            uint8_t* const next = dynamic + (stage ^ 1) * kStageBytes;
            if (group + 1 < kQuantK / kWideK)
                prefetch_a(a, row_in, block * kQuantK + (group + 1) * kWideK, kWideK, tid, pa);
            expert_mma<I8WideLongK, 2>(acc, dynamic + stage * kStageBytes, kWideK, warp, [] {});
            if (group + 1 < kQuantK / kWideK) {
                store_a(pa, tid, next);
                unpack_b_glu<Format>(raw, cols, tile_offset, group + 1, tid, next);
            }
            __syncthreads();
        }
    }
    float* c = reinterpret_cast<float*>(dynamic);
    for (int m = 0; m < kTileM / kWideWarpM; ++m) {
        if (warp / 2 == m) {
#pragma unroll
            for (int i = 0; i < kWideFragsM; ++i)
#pragma unroll
                for (int j = 0; j < kWideFragsN; ++j)
                    wm::store_matrix_sync(c + i * kWmmaDim * kWideLdC + (warp % 2) * kWideWarpN + j * kWmmaDim,
                                          acc[i][j], kWideLdC, wm::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < kWideWarpM * kGluHalfVectors; i += kWideThreads) {
            const int row = i / kGluHalfVectors, col = (i % kGluHalfVectors) * kTileVecHalves;
            const uint32_t out_row = row_out[m * kWideWarpM + row];
            if (out_row == kNoRow || n_base + col >= a.n) continue;
            const uint64_t out = uint64_t(out_row) * a.n + n_base + col;
            const float w = route_weights[out_row];
            const float* g = c + row * kWideLdC + col;
            const float* u = g + kGluHalfN;
            *reinterpret_cast<uint4*>(static_cast<half*>(a.output) + out) =
                make_uint4(pack_swiglu_half2(g[0], g[1], u[0], u[1], w),
                           pack_swiglu_half2(g[2], g[3], u[2], u[3], w),
                           pack_swiglu_half2(g[4], g[5], u[4], u[5], w),
                           pack_swiglu_half2(g[6], g[7], u[6], u[7], w));
        }
        __syncthreads();
    }
}

template<typename Format, bool Extended = false>
__global__ void __launch_bounds__(kWideThreads, 2)
packed_glu(GgufIqArgs a, const uint8_t* up_weight, const float* route_weights,
           const uint32_t* offsets, const uint32_t* order) {
    extern __shared__ __align__(128) uint8_t dynamic[];
    __shared__ uint32_t row_in[kTileM], row_out[kTileM];
    const int expert = blockIdx.y;
    const unsigned first = offsets[expert], rows = offsets[expert + 1] - first;
    const bool tail = Extended && rows > kMediumRows && rows <= kExtendedRows;
    if (!tail && (rows == 0 || rows > kPackedRows)) return;
    TileJob job{};
    job.expert = expert;
    job.seg_begin = first;
    job.seg_rows = rows;
    job.n_base = int(blockIdx.x) * kGluHalfN;
    job.m_base = tail ? kMediumRows : 0;
    packed_glu_tile<Format>(a, up_weight, route_weights, order, job, dynamic, row_in, row_out);
}

template<typename Format>
__global__ void __launch_bounds__(kWideThreads, 2)
packed_glu_heavy(GgufIqArgs a, const uint8_t* up_weight, const float* route_weights,
                 const uint32_t* offsets, const uint32_t* order, const uint32_t* tile_starts) {
    extern __shared__ __align__(128) uint8_t dynamic[];
    __shared__ uint32_t row_in[kTileM], row_out[kTileM];
    const unsigned active = tile_starts[a.experts];
    const int n_block = int(blockIdx.x);
    for (unsigned slot = blockIdx.y; slot < active; slot += gridDim.y) {
        TileJob job{};
        if (!f16_locate(a, offsets, tile_starts, 0, a.experts, int(slot), n_block, kGluHalfN, job))
            return;
        packed_glu_tile<Format>(a, up_weight, route_weights, order, job, dynamic, row_in, row_out);
    }
}

template<typename Format>
__device__ __forceinline__ void packed_tile(
    const GgufIqArgs& a, const uint32_t* order, const TileJob& job,
    uint8_t* dynamic, uint32_t* row_in, uint32_t* row_out) {
    const int tid = threadIdx.x, warp = tid / kWarp, n_base = job.n_base;
    const int expert = int(job.expert);
    const TileShared maps{nullptr, nullptr, nullptr, nullptr, row_in, row_out};
    tile_row_maps(a, order, job, tid, maps);
    WideAcc acc;
#pragma unroll
    for (int i = 0; i < kWideFragsM; ++i)
#pragma unroll
        for (int j = 0; j < kWideFragsN; ++j) wm::fill_fragment(acc[i][j], 0.0f);
    uint8_t* raw = dynamic + 2 * kStageBytes;
    ALoads<kWideThreads> pa;
    for (int block = 0; block < a.k / kQuantK; ++block) {
        load_packed<Format>(a, expert, n_base, block, tid, raw);
        __syncthreads();
        prefetch_a(a, row_in, block * kQuantK, kWideK, tid, pa);
        store_a(pa, tid, dynamic);
        unpack_b<Format>(raw, a.n - n_base, 0, tid, dynamic);
        __syncthreads();
#pragma unroll 1
        for (int group = 0; group < kQuantK / kWideK; ++group) {
            const int stage = group % 2;
            uint8_t* const next = dynamic + (stage ^ 1) * kStageBytes;
            if (group + 1 < kQuantK / kWideK)
                prefetch_a(a, row_in, block * kQuantK + (group + 1) * kWideK, kWideK, tid, pa);
            expert_mma<I8WideLongK, 2>(acc, dynamic + stage * kStageBytes, kWideK, warp, [] {});
            if (group + 1 < kQuantK / kWideK) {
                store_a(pa, tid, next);
                unpack_b<Format>(raw, a.n - n_base, group + 1, tid, next);
            }
            __syncthreads();
        }
    }
    float* c = reinterpret_cast<float*>(dynamic);
    for (int m = 0; m < kTileM / kWideWarpM; ++m) {
        if (warp / 2 == m) {
#pragma unroll
            for (int i = 0; i < kWideFragsM; ++i)
#pragma unroll
                for (int j = 0; j < kWideFragsN; ++j)
                    wm::store_matrix_sync(c + i * kWmmaDim * kWideLdC + (warp % 2) * kWideWarpN + j * kWmmaDim,
                                          acc[i][j], kWideLdC, wm::mem_row_major);
        }
        __syncthreads();
        if (a.f32_output) {
            for (int i = tid; i < kWideWarpM * kWideN; i += kWideThreads) {
                const int row = i / kWideN, col = i % kWideN;
                const uint32_t out_row = row_out[m * kWideWarpM + row];
                if (out_row == kNoRow || n_base + col >= a.n) continue;
                const uint64_t out = uint64_t(out_row) * a.n + n_base + col;
                store_output(a, out, c[row * kWideLdC + col]);
            }
        } else {
            for (int i = tid; i < kWideWarpM * kWideBRowVectors; i += kWideThreads) {
                const int row = i / kWideBRowVectors, col = (i % kWideBRowVectors) * kTileVecHalves;
                const uint32_t out_row = row_out[m * kWideWarpM + row];
                if (out_row == kNoRow || n_base + col >= a.n) continue;
                const uint64_t out = uint64_t(out_row) * a.n + n_base + col;
                const float* sum = c + row * kWideLdC + col;
                *reinterpret_cast<uint4*>(static_cast<half*>(a.output) + out) =
                    make_uint4(pack_half2(sum[0], sum[1]), pack_half2(sum[2], sum[3]),
                               pack_half2(sum[4], sum[5]), pack_half2(sum[6], sum[7]));
            }
        }
        __syncthreads();
    }
}

template<typename Format, bool Extended = false>
__global__ void __launch_bounds__(kWideThreads, 2)
packed(GgufIqArgs a, const uint32_t* offsets, const uint32_t* order) {
    extern __shared__ __align__(128) uint8_t dynamic[];
    __shared__ uint32_t row_in[kTileM], row_out[kTileM];
    const int expert = blockIdx.y;
    const unsigned first = offsets[expert], rows = offsets[expert + 1] - first;
    const bool tail = Extended && rows > kMediumRows && rows <= kExtendedRows;
    if (!tail && (rows == 0 || rows > kPackedRows)) return;
    TileJob job{};
    job.expert = expert;
    job.seg_begin = first;
    job.seg_rows = rows;
    job.n_base = int(blockIdx.x) * kWideN;
    job.m_base = tail ? kMediumRows : 0;
    packed_tile<Format>(a, order, job, dynamic, row_in, row_out);
}

template<typename Format>
__global__ void __launch_bounds__(kWideThreads, 2)
packed_heavy(GgufIqArgs a, const uint32_t* offsets, const uint32_t* order, const uint32_t* tile_starts) {
    extern __shared__ __align__(128) uint8_t dynamic[];
    __shared__ uint32_t row_in[kTileM], row_out[kTileM];
    const unsigned active = tile_starts[a.experts];
    const int n_block = int(blockIdx.x);
    for (unsigned slot = blockIdx.y; slot < active; slot += gridDim.y) {
        TileJob job{};
        if (!f16_locate(a, offsets, tile_starts, 0, a.experts, int(slot), n_block, kWideN, job))
            return;
        packed_tile<Format>(a, order, job, dynamic, row_in, row_out);
    }
}

namespace medium {
constexpr int kThreads = 2 * kWideThreads;
constexpr int kWarpsN = kWideN / kWideWarpN;
constexpr size_t kStageBytes = 2 * kWideABytes + I8WideLongK::kBytes;
constexpr size_t kStaticBytes = 2 * kMediumRows * sizeof(uint32_t);
constexpr size_t kEpilogueBytes = size_t(kTileM) * kWideLdC * sizeof(float);
template<typename Format>
constexpr size_t kDynamicBytes = 2 * kStageBytes + kWideN * Format::kBytes;
template<typename Format>
constexpr size_t kGluDynamicBytes = 2 * kStageBytes + kGluRawTiles * kWarp * Format::kBytes;

static_assert(kMediumRows == 128 && kThreads == 256 && kWarpsN == 2);
static_assert(kStageBytes == 21504 && kStaticBytes == 1024 && kEpilogueBytes == 41984);
static_assert(kEpilogueBytes <= 2 * kStageBytes && kStageBytes % 128 == 0);
static_assert(kDynamicBytes<Iq2XsGemv> + kStaticBytes == 55872);
static_assert(kGluDynamicBytes<Iq2XsGemv> + kStaticBytes <= kOptInSharedBytes);
static_assert(2 * 55872 > kOptInSharedBytes && 55872 <= kOptInSharedBytes);

__device__ __forceinline__ void mma(WideAcc& acc, const uint8_t* stage, int warp) {
    const half* a = reinterpret_cast<const half*>(stage) + (warp / kWarpsN) * kWideWarpM * kWideLdA;
    const half* b = reinterpret_cast<const half*>(stage + 2 * kWideABytes);
    const int n = (warp % kWarpsN) * kWideWarpN;
#pragma unroll
    for (int kk = 0; kk < kWideK; kk += kWmmaDim) {
        wm::fragment<wm::matrix_a, kWmmaDim, kWmmaDim, kWmmaDim, half, wm::row_major> fa[kWideFragsM];
#pragma unroll
        for (int i = 0; i < kWideFragsM; ++i) wm::load_matrix_sync(fa[i], a + i * kWmmaDim * kWideLdA + kk, kWideLdA);
#pragma unroll
        for (int j = 0; j < kWideFragsN; ++j) {
            wm::fragment<wm::matrix_b, kWmmaDim, kWmmaDim, kWmmaDim, half, I8WideLongK::Layout> fb;
            wm::load_matrix_sync(fb, I8WideLongK::fragment(b, kk, n + j * kWmmaDim), I8WideLongK::kLdB);
#pragma unroll
            for (int i = 0; i < kWideFragsM; ++i) wm::mma_sync(acc[i][j], fa[i], fb, acc[i][j]);
        }
    }
}

template<typename Format, bool Extended = false>
__global__ void __launch_bounds__(kThreads, 1)
packed(GgufIqArgs a, const uint32_t* offsets, const uint32_t* order) {
#if defined(__CUDA_ARCH__)
    static_assert(__CUDA_ARCH__ == 700, "packed B128 requires an SM70 build");
#endif
    extern __shared__ __align__(128) uint8_t dynamic[];
    __shared__ uint32_t row_in[kMediumRows], row_out[kMediumRows];
    const int expert = blockIdx.y;
    const unsigned first = offsets[expert], rows = offsets[expert + 1] - first;
    if (rows <= kPackedRows || rows > (Extended ? kExtendedRows : kMediumRows)) return;
    const int tid = threadIdx.x, warp = tid / kWarp, n_base = int(blockIdx.x) * kWideN;
    const int half_cta = tid / kWideThreads, local_tid = tid % kWideThreads;
    const int m_base = half_cta * kTileM;
    TileJob job{};
    job.expert = expert;
    job.seg_begin = first;
    job.seg_rows = rows;
    job.n_base = n_base;
    job.m_base = m_base;
    const TileShared maps{nullptr, nullptr, nullptr, nullptr, row_in + m_base, row_out + m_base};
    tile_row_maps(a, order, job, local_tid, maps);
    WideAcc acc;
#pragma unroll
    for (int i = 0; i < kWideFragsM; ++i)
#pragma unroll
        for (int j = 0; j < kWideFragsN; ++j) wm::fill_fragment(acc[i][j], 0.0f);
    uint8_t* raw = dynamic + 2 * kStageBytes;
    ALoads<kWideThreads> pa;
    for (int block = 0; block < a.k / kQuantK; ++block) {
        if (half_cta == 0) load_packed<Format>(a, expert, n_base, block, local_tid, raw);
        __syncthreads();
        prefetch_a(a, row_in + m_base, block * kQuantK, kWideK, local_tid, pa);
        store_a(pa, local_tid, dynamic + half_cta * kWideABytes);
        if (half_cta == 0) unpack_b<Format>(raw, a.n - n_base, 0, local_tid, dynamic + kWideABytes);
        __syncthreads();
#pragma unroll 1
        for (int group = 0; group < kQuantK / kWideK; ++group) {
            const int stage = group % 2;
            uint8_t* const next = dynamic + (stage ^ 1) * kStageBytes;
            if (group + 1 < kQuantK / kWideK)
                prefetch_a(a, row_in + m_base, block * kQuantK + (group + 1) * kWideK, kWideK, local_tid, pa);
            mma(acc, dynamic + stage * kStageBytes, warp);
            if (group + 1 < kQuantK / kWideK) {
                store_a(pa, local_tid, next + half_cta * kWideABytes);
                if (half_cta == 0) unpack_b<Format>(raw, a.n - n_base, group + 1, local_tid, next + kWideABytes);
            }
            __syncthreads();
        }
    }
    float* c = reinterpret_cast<float*>(dynamic);
    const int warp_m = warp / kWarpsN * kWideWarpM;
    for (int wave = 0; wave < kMediumRows / kTileM; ++wave) {
        if (warp_m / kTileM == wave) {
#pragma unroll
            for (int i = 0; i < kWideFragsM; ++i)
#pragma unroll
                for (int j = 0; j < kWideFragsN; ++j)
                    wm::store_matrix_sync(c + (warp_m % kTileM + i * kWmmaDim) * kWideLdC
                                          + (warp % kWarpsN) * kWideWarpN + j * kWmmaDim,
                                          acc[i][j], kWideLdC, wm::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < kTileM * kWideBRowVectors; i += kThreads) {
            const int row = i / kWideBRowVectors, col = (i % kWideBRowVectors) * kTileVecHalves;
            const uint32_t out_row = row_out[wave * kTileM + row];
            if (out_row == kNoRow || n_base + col >= a.n) continue;
            const uint64_t out = uint64_t(out_row) * a.n + n_base + col;
            const float* sum = c + row * kWideLdC + col;
            *reinterpret_cast<uint4*>(static_cast<half*>(a.output) + out) =
                make_uint4(pack_half2(sum[0], sum[1]), pack_half2(sum[2], sum[3]),
                           pack_half2(sum[4], sum[5]), pack_half2(sum[6], sum[7]));
        }
        __syncthreads();
    }
}

template<typename Format, bool Extended = false>
int multiply(const GgufIqArgs& a, const ExpertTables& tables, cudaStream_t stream) {
    static const auto dynamic = cudaFuncSetAttribute(packed<Format, Extended>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     int(kDynamicBytes<Format>));
    if (dynamic != cudaSuccess) return int(dynamic);
    static const auto carve = cudaFuncSetAttribute(packed<Format, Extended>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                   int(cudaSharedmemCarveoutMaxShared));
    if (carve != cudaSuccess) return int(carve);
    packed<Format, Extended><<<dim3((a.n + kWideN - 1) / kWideN, a.experts), kThreads, kDynamicBytes<Format>, stream>>>(
        a, tables.offsets, tables.order);
    return int(cudaGetLastError());
}

template<typename Format, bool Extended = false>
__global__ void __launch_bounds__(kThreads, 1)
packed_glu(GgufIqArgs a, const uint8_t* up_weight, const float* route_weights,
           const uint32_t* offsets, const uint32_t* order) {
#if defined(__CUDA_ARCH__)
    static_assert(__CUDA_ARCH__ == 700, "packed GLU B128 requires an SM70 build");
#endif
    extern __shared__ __align__(128) uint8_t dynamic[];
    __shared__ uint32_t row_in[kMediumRows], row_out[kMediumRows];
    const int expert = blockIdx.y;
    const unsigned first = offsets[expert], rows = offsets[expert + 1] - first;
    if (rows <= kPackedRows || rows > (Extended ? kExtendedRows : kMediumRows)) return;
    const int tid = threadIdx.x, warp = tid / kWarp, n_base = int(blockIdx.x) * kGluHalfN;
    const int cols = a.n - n_base < kGluHalfN ? a.n - n_base : kGluHalfN;
    const int tile_offset = n_base % kWarp;
    const int half_cta = tid / kWideThreads, local_tid = tid % kWideThreads;
    const int m_base = half_cta * kTileM;
    TileJob job{};
    job.expert = expert;
    job.seg_begin = first;
    job.seg_rows = rows;
    job.n_base = n_base;
    job.m_base = m_base;
    const TileShared maps{nullptr, nullptr, nullptr, nullptr, row_in + m_base, row_out + m_base};
    tile_row_maps(a, order, job, local_tid, maps);
    WideAcc acc;
#pragma unroll
    for (int i = 0; i < kWideFragsM; ++i)
#pragma unroll
        for (int j = 0; j < kWideFragsN; ++j) wm::fill_fragment(acc[i][j], 0.0f);
    uint8_t* raw = dynamic + 2 * kStageBytes;
    ALoads<kWideThreads> pa;
    for (int block = 0; block < a.k / kQuantK; ++block) {
        load_packed_glu<Format, kThreads>(a, up_weight, expert, n_base, block, tid, raw);
        __syncthreads();
        prefetch_a(a, row_in + m_base, block * kQuantK, kWideK, local_tid, pa);
        store_a(pa, local_tid, dynamic + half_cta * kWideABytes);
        unpack_b_glu<Format, kThreads>(raw, cols, tile_offset, 0, tid, dynamic + kWideABytes);
        __syncthreads();
#pragma unroll 1
        for (int group = 0; group < kQuantK / kWideK; ++group) {
            const int stage = group % 2;
            uint8_t* const next = dynamic + (stage ^ 1) * kStageBytes;
            if (group + 1 < kQuantK / kWideK)
                prefetch_a(a, row_in + m_base, block * kQuantK + (group + 1) * kWideK, kWideK, local_tid, pa);
            mma(acc, dynamic + stage * kStageBytes, warp);
            if (group + 1 < kQuantK / kWideK) {
                store_a(pa, local_tid, next + half_cta * kWideABytes);
                unpack_b_glu<Format, kThreads>(raw, cols, tile_offset, group + 1, tid, next + kWideABytes);
            }
            __syncthreads();
        }
    }
    float* c = reinterpret_cast<float*>(dynamic);
    const int warp_m = warp / kWarpsN * kWideWarpM;
    for (int wave = 0; wave < kMediumRows / kTileM; ++wave) {
        if (warp_m / kTileM == wave) {
#pragma unroll
            for (int i = 0; i < kWideFragsM; ++i)
#pragma unroll
                for (int j = 0; j < kWideFragsN; ++j)
                    wm::store_matrix_sync(c + (warp_m % kTileM + i * kWmmaDim) * kWideLdC
                                          + (warp % kWarpsN) * kWideWarpN + j * kWmmaDim,
                                          acc[i][j], kWideLdC, wm::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < kTileM * kGluHalfVectors; i += kThreads) {
            const int row = i / kGluHalfVectors, col = (i % kGluHalfVectors) * kTileVecHalves;
            const uint32_t out_row = row_out[wave * kTileM + row];
            if (out_row == kNoRow || n_base + col >= a.n) continue;
            const uint64_t out = uint64_t(out_row) * a.n + n_base + col;
            const float w = route_weights[out_row];
            const float* g = c + row * kWideLdC + col;
            const float* u = g + kGluHalfN;
            *reinterpret_cast<uint4*>(static_cast<half*>(a.output) + out) =
                make_uint4(pack_swiglu_half2(g[0], g[1], u[0], u[1], w),
                           pack_swiglu_half2(g[2], g[3], u[2], u[3], w),
                           pack_swiglu_half2(g[4], g[5], u[4], u[5], w),
                           pack_swiglu_half2(g[6], g[7], u[6], u[7], w));
        }
        __syncthreads();
    }
}

template<typename Format, bool Extended = false>
int multiply_glu(const GgufIqArgs& a, const uint8_t* up_weight, const float* route_weights,
                 const ExpertTables& tables, cudaStream_t stream) {
    static const auto dynamic = cudaFuncSetAttribute(packed_glu<Format, Extended>,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     int(kGluDynamicBytes<Format>));
    if (dynamic != cudaSuccess) return int(dynamic);
    static const auto carve = cudaFuncSetAttribute(packed_glu<Format, Extended>,
                                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                                   int(cudaSharedmemCarveoutMaxShared));
    if (carve != cudaSuccess) return int(carve);
    packed_glu<Format, Extended><<<dim3((a.n + kGluHalfN - 1) / kGluHalfN, a.experts), kThreads,
                                   kGluDynamicBytes<Format>, stream>>>(
        a, up_weight, route_weights, tables.offsets, tables.order);
    return int(cudaGetLastError());
}
}

// A masked copy of the frozen I8 dequantizer preserves the original slab stride for heavy experts.
template<typename Format, int PackedRows>
__global__ void __launch_bounds__(kDequantThreads)
dequant_heavy(GgufIqArgs a, int first, I8Copy copy, const uint32_t* offsets) {
    extern __shared__ __align__(16) uint8_t raw[];
    __shared__ uint32_t staged[kWarp * kI8StageWords];
    const int tid = threadIdx.x, warp = tid / kWarp, lane = tid % kWarp;
    const int row0 = int(blockIdx.x) * kWarp;
    const int expert = row0 / a.n;
    if (heavy_tiles<PackedRows>(offsets[first + expert + 1] - offsets[first + expert]) == 0) return;
    const int k0 = int(blockIdx.y) * kQuantK;
    const auto* source = reinterpret_cast<const uint4*>(
        a.weight + (uint64_t(first) * a.n / kWarp + blockIdx.x) * a.row_bytes * kWarp
        + uint64_t(blockIdx.y) * Format::kBytes * kWarp);
    auto* target = reinterpret_cast<uint4*>(raw);
    for (int i = tid; i < Format::kBytes * kWarp / int(sizeof(uint4)); i += kDequantThreads)
        target[i] = __ldcs(source + i);
    __syncthreads();
    const int row = row0 + lane;
    const EncodedBlock block{raw + lane, kWarp};
    for (int group = warp; group * kI8Group < kQuantK; group += kDequantThreads / kWarp) {
        uint32_t words[kI8Words];
        half factor[2];
        I8Decode<Format>::values(block, group, words, factor);
#pragma unroll
        for (int w = 0; w < kI8Words; ++w) staged[lane * kI8StageWords + group * kI8Words + w] = words[w];
        const half d = i8_scale<Format>(block);
        const int k = k0 + group * kI8Group;
#pragma unroll
        for (int part = 0; part < kI8Group >> I8Decode<Format>::kShift; ++part) {
            const uint64_t record = uint64_t((k >> I8Decode<Format>::kShift) + part) * copy.rows + row;
            copy.factors[record] = factor[part];
            copy.scales[record] = d;
        }
    }
    __syncthreads();
    uint8_t* codes = copy.codes + uint64_t(expert) * a.k * a.n + (row0 - expert * a.n);
    for (int task = tid; task < kQuantK / 4 * (kWarp / kI8TransposeRows); task += kDequantThreads) {
        const int quad = task / (kWarp / kI8TransposeRows);
        const int col = task % (kWarp / kI8TransposeRows) * kI8TransposeRows;
        uint32_t columns[kI8TransposeRows / 4][4];
#pragma unroll
        for (int b = 0; b < kI8TransposeRows / 4; ++b) {
            uint32_t words[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) words[i] = staged[(col + b * 4 + i) * kI8StageWords + quad];
            i8_transpose(words, columns[b]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            *reinterpret_cast<uint4*>(codes + uint64_t(k0 + quad * 4 + j) * a.n + col) =
                make_uint4(columns[0][j], columns[1][j], columns[2][j], columns[3][j]);
    }
}

template<int PackedRows>
int sort_heavy(const GgufIqArgs& a, cudaStream_t stream, ExpertTables& tables) {
    const uint32_t routes = uint32_t(a.tokens) * uint32_t(a.topk);
    auto* offsets = reinterpret_cast<uint32_t*>(a.scratch);
    auto* order = offsets + a.experts + 1;
    auto* starts = order + routes;
    iq_expert_sort<<<1, kSortThreads, a.experts * sizeof(uint32_t), stream>>>(
        a.ids, routes, a.experts, offsets, order);
    int status = int(cudaGetLastError());
    if (!status) {
        heavy_starts<PackedRows><<<1, kWarp, 0, stream>>>(offsets, starts, a.experts);
        status = int(cudaGetLastError());
    }
    tables = {offsets, order, starts};
    return status;
}

template<typename Format, int PackedRows>
int decode(const GgufIqArgs& a, int first, int last, uint8_t* slab, const ExpertTables& tables, cudaStream_t stream) {
    const int rows = (last - first) * a.n;
    const auto copy = i8_copy(slab, a.type, rows, a.n, a.k);
    dequant_heavy<Format, PackedRows><<<dim3(rows / kWarp, a.k / kQuantK), kDequantThreads, Format::kBytes * kWarp, stream>>>(
        a, first, copy, tables.offsets);
    return int(cudaGetLastError());
}

template<typename Format, bool Extended = false>
int multiply_light(const GgufIqArgs& a, const ExpertTables& tables, cudaStream_t stream) {
    constexpr size_t bytes = 2 * kStageBytes + kWideN * Format::kBytes;
    static const auto carved = cudaFuncSetAttribute(packed<Format, Extended>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    int(cudaSharedmemCarveoutMaxShared));
    if (carved != cudaSuccess) return int(carved);
    packed<Format, Extended><<<dim3((a.n + kWideN - 1) / kWideN, a.experts), kWideThreads, bytes, stream>>>(
        a, tables.offsets, tables.order);
    return int(cudaGetLastError());
}

template<typename Format>
int multiply_heavy(const GgufIqArgs& a, const ExpertTables& tables, cudaStream_t stream) {
    constexpr size_t bytes = 2 * kStageBytes + kWideN * Format::kBytes;
    static const auto carved = cudaFuncSetAttribute(packed_heavy<Format>,
                                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    int(cudaSharedmemCarveoutMaxShared));
    if (carved != cudaSuccess) return int(carved);
    const unsigned n_blocks = unsigned((a.n + kWideN - 1) / kWideN);
    const unsigned cap = (kCompactWideCtas + n_blocks - 1) / n_blocks;
    const uint64_t slots = (uint64_t(a.tokens) * a.topk + kTileM - 1) / kTileM + a.experts;
    const unsigned chunk = unsigned(slots < cap ? slots : cap);
    packed_heavy<Format><<<dim3(n_blocks, chunk), kWideThreads, bytes, stream>>>(
        a, tables.offsets, tables.order, tables.tile_starts);
    return int(cudaGetLastError());
}

struct FormatOps {
    int block_bytes;
    int (*sort)(const GgufIqArgs&, cudaStream_t, ExpertTables&);
    int (*decode)(const GgufIqArgs&, int, int, uint8_t*, const ExpertTables&, cudaStream_t);
    int (*multiply_direct)(const GgufIqArgs&, const ExpertTables&, cudaStream_t);
};

template<typename Format, int PackedRows>
int multiply_direct(const GgufIqArgs& a, const ExpertTables& tables, cudaStream_t stream) {
    constexpr bool extended = PackedRows == kExtendedRows;
    int status = multiply_light<Format, extended>(a, tables, stream);
    if constexpr (PackedRows >= kMediumRows) {
        if (!status && uint64_t(a.tokens) * uint64_t(a.topk) > uint64_t(kPackedRows))
            status = medium::multiply<Format, extended>(a, tables, stream);
    }
    if (!status && uint64_t(a.tokens) * uint64_t(a.topk) > uint64_t(PackedRows))
        status = multiply_heavy<Format>(a, tables, stream);
    return status;
}

template<typename Format, int PackedRows>
constexpr FormatOps kFormatOps{Format::kBytes, sort_heavy<PackedRows>, decode<Format, PackedRows>,
                               multiply_direct<Format, PackedRows>};

constexpr bool supported_gate_up_shape(const GgufIqArgs& a) {
    return (a.n == kGateRows256 || a.n == kGateRowsTp8 || a.n == kGateRows512 || a.n == kGateRows || a.n == kGateRows768)
        && a.k == kGateK && a.input_slots == 1;
}

constexpr bool supported_down_shape(const GgufIqArgs& a) {
    return (((a.n == kDownRows || a.n == kDownRowsTp8) && a.k == kDownK)
            || (a.n == kBlockDownRows && (a.k == kBlockDownK256 || a.k == kBlockDownK512 || a.k == kBlockDownK768)))
        && a.input_slots == kTopk;
}

template<int PackedRows, bool Tail = false>
const FormatOps* operations(const GgufIqArgs& a) {
    const bool gate_up = supported_gate_up_shape(a);
    const bool down = supported_down_shape(a);
    const bool supported_rows = Tail ? a.tokens >= kTailMinRows && a.tokens < kChunkRows : a.tokens == kChunkRows;
    if (!(gate_up || down) || a.column_offset != 0 || a.experts != kExperts || !supported_rows
        || a.topk != kTopk || !a.tiled || a.f32_output || !a.weight || !a.output || !a.scratch)
        return nullptr;
    const FormatOps* format;
    switch (a.type) {
        case kIq2Xxs: format = &kFormatOps<Iq2XxsGemv, PackedRows>; break;
        case kIq2Xs: format = &kFormatOps<Iq2XsGemv, PackedRows>; break;
        case kIq1M: format = &kFormatOps<Iq1MGemv, PackedRows>; break;
        default: return nullptr;
    }
    return a.row_bytes == uint64_t(a.k / kQuantK) * format->block_bytes ? format : nullptr;
}

template<typename Format, bool Extended = false>
int multiply_glu_light(const GgufIqArgs& a, const uint8_t* up_weight, const float* route_weights,
                       const ExpertTables& tables, cudaStream_t stream) {
    constexpr size_t bytes = 2 * kStageBytes + kGluRawTiles * kWarp * Format::kBytes;
    static const auto carved = cudaFuncSetAttribute(packed_glu<Format, Extended>,
                                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    int(cudaSharedmemCarveoutMaxShared));
    if (carved != cudaSuccess) return int(carved);
    packed_glu<Format, Extended><<<dim3((a.n + kGluHalfN - 1) / kGluHalfN, a.experts), kWideThreads, bytes, stream>>>(
        a, up_weight, route_weights, tables.offsets, tables.order);
    return int(cudaGetLastError());
}

template<typename Format>
int multiply_glu_heavy(const GgufIqArgs& a, const uint8_t* up_weight, const float* route_weights,
                       const ExpertTables& tables, cudaStream_t stream) {
    constexpr size_t bytes = 2 * kStageBytes + kGluRawTiles * kWarp * Format::kBytes;
    static const auto carved = cudaFuncSetAttribute(packed_glu_heavy<Format>,
                                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    int(cudaSharedmemCarveoutMaxShared));
    if (carved != cudaSuccess) return int(carved);
    const unsigned n_blocks = unsigned((a.n + kGluHalfN - 1) / kGluHalfN);
    const unsigned cap = (kCompactWideCtas + n_blocks - 1) / n_blocks;
    const uint64_t slots = (uint64_t(a.tokens) * a.topk + kTileM - 1) / kTileM + a.experts;
    const unsigned chunk = unsigned(slots < cap ? slots : cap);
    packed_glu_heavy<Format><<<dim3(n_blocks, chunk), kWideThreads, bytes, stream>>>(
        a, up_weight, route_weights, tables.offsets, tables.order, tables.tile_starts);
    return int(cudaGetLastError());
}

struct GluFormatOps {
    int block_bytes;
    int (*sort)(const GgufIqArgs&, cudaStream_t, ExpertTables&);
    int (*multiply_glu)(const GgufIqArgs&, const uint8_t*, const float*, const ExpertTables&, cudaStream_t);
};

template<typename Format, int PackedRows>
int multiply_glu_direct(const GgufIqArgs& a, const uint8_t* up_weight, const float* route_weights,
                        const ExpertTables& tables, cudaStream_t stream) {
    constexpr bool extended = PackedRows == kExtendedRows;
    int status = multiply_glu_light<Format, extended>(a, up_weight, route_weights, tables, stream);
    if constexpr (PackedRows >= kMediumRows) {
        if (!status && uint64_t(a.tokens) * uint64_t(a.topk) > uint64_t(kPackedRows))
            status = medium::multiply_glu<Format, extended>(a, up_weight, route_weights, tables, stream);
    }
    if (!status && uint64_t(a.tokens) * uint64_t(a.topk) > uint64_t(PackedRows))
        status = multiply_glu_heavy<Format>(a, up_weight, route_weights, tables, stream);
    return status;
}

template<typename Format, int PackedRows>
constexpr GluFormatOps kGluFormatOps{Format::kBytes, sort_heavy<PackedRows>, multiply_glu_direct<Format, PackedRows>};

template<int PackedRows>
const GluFormatOps* select_glu_format(int type) {
    switch (type) {
        case kIq2Xxs: return &kGluFormatOps<Iq2XxsGemv, PackedRows>;
        case kIq2Xs: return &kGluFormatOps<Iq2XsGemv, PackedRows>;
        case kIq1M: return &kGluFormatOps<Iq1MGemv, PackedRows>;
        default: return nullptr;
    }
}

const GluFormatOps* glu_operations(const GgufIqArgs& a, int packed_rows, bool tail) {
    const bool gate_up = supported_gate_up_shape(a);
    const bool supported_rows = tail ? a.tokens >= kTailMinRows && a.tokens < kChunkRows : a.tokens == kChunkRows;
    if (!gate_up || a.column_offset != 0 || a.experts != kExperts || !supported_rows
        || a.topk != kTopk || !a.tiled || a.f32_output || !a.weight || !a.output || !a.scratch)
        return nullptr;
    const GluFormatOps* format = nullptr;
    switch (packed_rows) {
        case kPackedRows: format = select_glu_format<kPackedRows>(a.type); break;
        case kMediumRows: format = select_glu_format<kMediumRows>(a.type); break;
        case kExtendedRows:
            if (!tail) format = select_glu_format<kExtendedRows>(a.type);
            break;
        default: return nullptr;
    }
    if (!format) return nullptr;
    return a.row_bytes == uint64_t(a.k / kQuantK) * format->block_bytes ? format : nullptr;
}
}

extern "C" int mistralrs_v100_gguf_iq_expert_packed_glu_f16(
    const GgufIqArgs* gate, const uint8_t* up_weight, const float* route_weights, int copy,
    int packed_rows, int tail, cudaStream_t stream) {
    if (!gate || !gate->input || !gate->weight || !up_weight || !route_weights
        || !gate->output || !gate->scratch || !(gate->ids || gate->scratch))
        return int(cudaErrorInvalidValue);
    const GgufIqArgs& a = *gate;
    if (!expert_i8(a, copy) || !copied_stack(a, copy)) return int(cudaErrorInvalidValue);
    const resident_packed_b64::GluFormatOps* ops =
        resident_packed_b64::glu_operations(a, packed_rows, tail != 0);
    if (!ops) return int(cudaErrorInvalidValue);
    cudaStreamCaptureStatus capture;
    const auto capture_status = cudaStreamIsCapturing(stream, &capture);
    if (capture_status != cudaSuccess) return int(capture_status);
    if (capture != cudaStreamCaptureStatusNone) return int(cudaErrorStreamCaptureUnsupported);
    ExpertTables tables;
    int status = !a.ids ? existing_tables(a, tables) : ops->sort(a, stream, tables);
    if (!status) status = ops->multiply_glu(a, up_weight, route_weights, tables, stream);
    return status;
}

extern "C" int mistralrs_v100_gguf_iq_expert_compact_f16(
    const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,cudaStream_t stream) {
    return run_expert_f16(args,copy,workspace,workspace_bytes,stream,true);
}

// The streams and events of a lane's pipelined MoE calls, made once per lane: the GEMMs run on `gemm` at the greatest
// priority, so that their CTAs go first and the decodes on the call's stream fill what is left.
struct GgufMoeStreams {
    cudaStream_t gemm;
    cudaEvent_t fork;
    cudaEvent_t decoded[kMoeRegions];
    cudaEvent_t multiplied[kMoeRegions];
};

struct GgufExpertOverlap {
    void* workspace;
    uint64_t bytes;
    const GgufMoeStreams* streams;
    int compact_grid;
    int groups;
};

enum class ResidentExpertPath { Slab, Wide192, PackedB64, PackedB128, PackedB192, PackedTailB64, PackedTailB128 };

static int run_expert_whole_overlap(
    const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,GgufExpertOverlap* overlap,
    cudaStream_t stream,ResidentExpertPath path) {
    if(!overlap) return int(cudaErrorInvalidValue);
    overlap->groups=0;
    const GgufIqArgs& a=*args;
    const bool i8=expert_i8(a,copy);
    const bool compact=overlap->compact_grid!=0;
    const bool use_wide192=path==ResidentExpertPath::Wide192;
    const bool use_packed_b64=path==ResidentExpertPath::PackedB64;
    const bool use_packed_b128=path==ResidentExpertPath::PackedB128;
    const bool use_packed_b192=path==ResidentExpertPath::PackedB192;
    const bool tail_b64=path==ResidentExpertPath::PackedTailB64;
    const bool tail_b128=path==ResidentExpertPath::PackedTailB128;
    const bool require_overlap=use_packed_b128 || use_packed_b192 || tail_b64 || tail_b128;
    const resident_packed_b64::FormatOps* packed=nullptr;
    if(use_packed_b64) packed=resident_packed_b64::operations<resident_packed_b64::kPackedRows>(a);
    if(use_packed_b128) packed=resident_packed_b64::operations<resident_packed_b64::kMediumRows>(a);
    if(use_packed_b192) packed=resident_packed_b64::operations<resident_packed_b64::kExtendedRows>(a);
    if(tail_b64) packed=resident_packed_b64::operations<resident_packed_b64::kPackedRows, true>(a);
    if(tail_b128) packed=resident_packed_b64::operations<resident_packed_b64::kMediumRows, true>(a);
    if(use_wide192 && (!compact || !i8 || !resident_wide192::supports(a))) return int(cudaErrorInvalidValue);
    if((use_packed_b64 || require_overlap) && (!packed || !compact || !i8)) return int(cudaErrorInvalidValue);
    const uint64_t per_expert=expert_copy_bytes(a,i8);
    if(!copied_stack(a,copy) || !workspace || workspace_bytes<per_expert) return int(cudaErrorInvalidValue);
    const int group=expert_group(a.experts,workspace_bytes/per_expert);
    if(group==a.experts || uint64_t(group)*per_expert>overlap->bytes) {
        if(require_overlap) return int(cudaErrorNotSupported);
        return run_expert_f16(args,copy,workspace,workspace_bytes,stream,compact);
    }
    if(!overlap->workspace || !overlap->streams) return int(cudaErrorInvalidValue);

    uint8_t* const slabs[kExpertOverlapRegions]={static_cast<uint8_t*>(workspace),
                                                 static_cast<uint8_t*>(overlap->workspace)};
    const GgufMoeStreams& s=*overlap->streams;
    if(require_overlap) {
        cudaStreamCaptureStatus capture;
        const cudaStream_t streams[]={stream,s.gemm};
        for(cudaStream_t candidate_stream : streams) {
            const auto status=cudaStreamIsCapturing(candidate_stream,&capture);
            if(status!=cudaSuccess) return int(status);
            if(capture!=cudaStreamCaptureStatusNone) return int(cudaErrorStreamCaptureUnsupported);
        }
    }
    ExpertTables tables;
    int status=!a.ids ? existing_tables(a,tables)
                      : (packed ? packed->sort(a,stream,tables) : sort_experts(a,stream,tables));
    if(packed) {
        if(!status) status=packed->multiply_direct(a,tables,stream);
        if(status) {
            cudaStreamSynchronize(stream);
        } else {
            overlap->groups=(a.experts+group-1)/group;
        }
        return status;
    }
    if(!status) status=int(cudaEventRecord(s.fork,stream));
    if(!status) status=int(cudaStreamWaitEvent(s.gemm,s.fork,0));
    if(!status && packed) status=packed->multiply_direct(a,tables,s.gemm);
    int job=0;
    for(int first=0;!status && first<a.experts;first+=group,++job) {
        const int region=job%kExpertOverlapRegions;
        const int last=group_last(first,group,a.experts);
        if(job>=kExpertOverlapRegions) status=int(cudaStreamWaitEvent(stream,s.multiplied[region],0));
        if(!status) status=packed ? packed->decode(a,first,last,slabs[region],tables,stream)
                                 : decode_experts(a,i8,first,last,slabs[region],stream);
        if(!status) status=int(cudaEventRecord(s.decoded[region],stream));
        if(!status) status=int(cudaStreamWaitEvent(s.gemm,s.decoded[region],0));
        if(!status) status=use_wide192
            ? resident_wide192::multiply(a,first,last,slabs[region],tables,s.gemm)
            : multiply_experts(a,i8,first,last,slabs[region],tables,s.gemm,compact);
        if(!status) status=int(cudaEventRecord(s.multiplied[region],s.gemm));
    }
    if(!status) status=int(cudaStreamWaitEvent(stream,s.multiplied[(job-1)%kExpertOverlapRegions],0));
    if(status) {
        cudaStreamSynchronize(stream);
        cudaStreamSynchronize(s.gemm);
    } else {
        overlap->groups=job;
    }
    return status;
}

extern "C" int mistralrs_v100_gguf_iq_expert_whole_overlap_f16(
    const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,GgufExpertOverlap* overlap,
    cudaStream_t stream) {
    return run_expert_whole_overlap(args,copy,workspace,workspace_bytes,overlap,stream,ResidentExpertPath::Slab);
}

extern "C" int mistralrs_v100_gguf_iq_expert_whole_overlap_wide192_f16(
    const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,GgufExpertOverlap* overlap,
    cudaStream_t stream) {
    return run_expert_whole_overlap(args,copy,workspace,workspace_bytes,overlap,stream,ResidentExpertPath::Wide192);
}

extern "C" int mistralrs_v100_gguf_iq_expert_whole_overlap_packed_b64_f16(
    const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,GgufExpertOverlap* overlap,
    cudaStream_t stream) {
    return run_expert_whole_overlap(args,copy,workspace,workspace_bytes,overlap,stream,ResidentExpertPath::PackedB64);
}

extern "C" int mistralrs_v100_gguf_iq_expert_whole_overlap_packed_b128_f16(
    const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,GgufExpertOverlap* overlap,
    cudaStream_t stream) {
    if(!args || !args->input || !(args->ids || args->scratch)) return int(cudaErrorInvalidValue);
    return run_expert_whole_overlap(args,copy,workspace,workspace_bytes,overlap,stream,ResidentExpertPath::PackedB128);
}

extern "C" int mistralrs_v100_gguf_iq_expert_whole_overlap_packed_tail_b64_f16(
    const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,GgufExpertOverlap* overlap,
    cudaStream_t stream) {
    return run_expert_whole_overlap(args,copy,workspace,workspace_bytes,overlap,stream,ResidentExpertPath::PackedTailB64);
}

extern "C" int mistralrs_v100_gguf_iq_expert_whole_overlap_packed_tail_b128_f16(
    const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,GgufExpertOverlap* overlap,
    cudaStream_t stream) {
    return run_expert_whole_overlap(args,copy,workspace,workspace_bytes,overlap,stream,ResidentExpertPath::PackedTailB128);
}

extern "C" int mistralrs_v100_gguf_iq_expert_whole_overlap_packed_b192_f16(
    const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,GgufExpertOverlap* overlap,
    cudaStream_t stream) {
    if(!args || !args->input || !(args->ids || args->scratch)) return int(cudaErrorInvalidValue);
    return run_expert_whole_overlap(args,copy,workspace,workspace_bytes,overlap,stream,ResidentExpertPath::PackedB192);
}

extern "C" int mistralrs_v100_gguf_iq_expert_overlap_f16(
    const GgufIqArgs* args,int copy,void* workspace,uint64_t workspace_bytes,void* overlap,uint64_t overlap_bytes,
    const GgufMoeStreams* streams,cudaStream_t stream) {
    GgufExpertOverlap plan{overlap,overlap_bytes,streams,0,0};
    return mistralrs_v100_gguf_iq_expert_whole_overlap_f16(args,copy,workspace,workspace_bytes,&plan,stream);
}

// The jobs of a fused routed MoE call: glu_jobs groups of glu_group experts through the GLU GEMM, then down_jobs groups
// of down_group through down's; job j's copies sit at offset[j % regions] of the slab.
struct MoePlan {
    int glu_group;
    int glu_jobs;
    int down_group;
    int down_jobs;
    int regions;
    uint64_t offset[kMoeRegions];
};

static int group_count(int experts,int group) { return (experts+group-1)/group; }

// The separate calls' grouping: as many experts per job as fit the whole slab, one job after another.
static MoePlan serial_plan(int experts,uint64_t glu_bytes,uint64_t down_bytes,uint64_t slab) {
    const int glu_group=expert_group(experts,slab/glu_bytes);
    const int down_group=expert_group(experts,slab/down_bytes);
    return {glu_group,group_count(experts,glu_group),down_group,group_count(experts,down_group),1,{0,0,0}};
}

// `regions` regions side by side, job j in region j % regions, so that the next regions - 1 jobs decode while job j
// multiplies: the fewest jobs with at least two GLU groups (one leaves the whole gate/up decode exposed), then the
// fewest down groups. false when no such plan fits the slab.
static bool region_plan(int experts,uint64_t glu_bytes,uint64_t down_bytes,uint64_t slab,int regions,MoePlan& plan) {
    const int most=experts<kMoeMaxJobs ? experts : kMoeMaxJobs;
    const int fewest_glu=experts<2 ? 1 : 2;
    for(int jobs=fewest_glu+1;jobs<=2*most;++jobs) {
        for(int down_jobs=1;down_jobs<=most && jobs-down_jobs>=fewest_glu;++down_jobs) {
            const int glu_jobs=jobs-down_jobs;
            const int glu_group=(experts+glu_jobs-1)/glu_jobs;
            const int down_group=(experts+down_jobs-1)/down_jobs;
            if(glu_jobs>most || group_count(experts,glu_group)!=glu_jobs || group_count(experts,down_group)!=down_jobs)
                continue;
            uint64_t region[kMoeRegions]={0,0,0};
            for(int job=0;job<jobs;++job) {
                const uint64_t bytes=job<glu_jobs ? uint64_t(glu_group)*glu_bytes : uint64_t(down_group)*down_bytes;
                if(bytes>region[job%regions]) region[job%regions]=bytes;
            }
            MoePlan candidate{glu_group,glu_jobs,down_group,down_jobs,regions,{0,0,0}};
            uint64_t end=0;
            for(int r=0;r<regions;++r) {
                candidate.offset[r]=(end+kSlabAlign-1)/kSlabAlign*kSlabAlign;
                end=candidate.offset[r]+region[r];
            }
            if(end<=slab) {
                plan=candidate;
                return true;
            }
        }
    }
    return false;
}

// Three regions when they cost at most kMoeExtraGluGroups more GLU groups than two, else two; false, with `plan` left
// as it was (the caller's serial plan), when neither fits.
static bool pipelined_plan(int experts,uint64_t glu_bytes,uint64_t down_bytes,uint64_t slab,MoePlan& plan) {
    MoePlan two;
    const bool fits_two=region_plan(experts,glu_bytes,down_bytes,slab,2,two);
    if(region_plan(experts,glu_bytes,down_bytes,slab,kMoeRegions,plan)
       && (!fits_two || plan.glu_jobs<=two.glu_jobs+kMoeExtraGluGroups))
        return true;
    if(fits_two) plan=two;
    return fits_two;
}

struct MoeCall {
    const GgufIqArgs& gate;
    const uint8_t* up_weight;
    const GgufIqArgs& down;
    bool glu_i8;
    bool down_i8;
    MoePlan plan;
    uint8_t* slab;
};

static int moe_jobs(const MoeCall& c) { return c.plan.glu_jobs+c.plan.down_jobs; }

static uint8_t* job_region(const MoeCall& c,int job) { return c.slab+c.plan.offset[job%c.plan.regions]; }

// The experts [first, last) of job j.
static void job_experts(const MoeCall& c,int job,int& first,int& last) {
    const MoePlan& p=c.plan;
    const bool glu=job<p.glu_jobs;
    const int group=glu ? p.glu_group : p.down_group;
    first=(glu ? job : job-p.glu_jobs)*group;
    last=group_last(first,group,c.gate.experts);
}

static int decode_job(const MoeCall& c,int job,cudaStream_t stream) {
    int first,last;
    job_experts(c,job,first,last);
    if(job<c.plan.glu_jobs)
        return decode_glu(c.gate,c.up_weight,c.glu_i8,c.plan.glu_group,first,last,job_region(c,job),stream);
    return decode_experts(c.down,c.down_i8,first,last,job_region(c,job),stream);
}

static int multiply_job(const MoeCall& c,int job,const ExpertTables& t,cudaStream_t stream) {
    int first,last;
    job_experts(c,job,first,last);
    if(job<c.plan.glu_jobs) return multiply_glu(c.gate,c.glu_i8,c.plan.glu_group,first,last,job_region(c,job),t,stream);
    return multiply_experts(c.down,c.down_i8,first,last,job_region(c,job),t,stream);
}

static int run_serial(const MoeCall& c,cudaStream_t stream) {
    ExpertTables tables;
    int status=sort_experts(c.gate,stream,tables);
    for(int job=0;!status && job<moe_jobs(c);++job) {
        status=decode_job(c,job,stream);
        if(!status) status=multiply_job(c,job,tables,stream);
    }
    return status;
}

// Job j + regions decodes into job j's region once job j's GEMM is done; the decodes (they read only weights) start
// with the call on `stream`, the sort and the GEMMs run on the GEMM stream. The GEMM stream forks from `stream` and
// joins it through the events, which keeps the calls capturable.
static int run_pipelined(const MoeCall& c,const GgufMoeStreams& s,cudaStream_t stream) {
    const int regions=c.plan.regions;
    const int jobs=moe_jobs(c);
    int status=int(cudaEventRecord(s.fork,stream));
    if(!status) status=int(cudaStreamWaitEvent(s.gemm,s.fork,0));
    ExpertTables tables;
    if(!status) status=sort_experts_alone(c.gate,s.gemm,tables);
    const auto decode=[&](int job) {
        const int result=decode_job(c,job,stream);
        return result ? result : int(cudaEventRecord(s.decoded[job%regions],stream));
    };
    for(int job=0;!status && job<regions && job<jobs;++job) status=decode(job);
    for(int job=0;!status && job<jobs;++job) {
        const int r=job%regions;
        status=int(cudaStreamWaitEvent(s.gemm,s.decoded[r],0));
        if(!status) status=multiply_job(c,job,tables,s.gemm);
        if(!status) status=int(cudaEventRecord(s.multiplied[r],s.gemm));
        if(!status && job+regions<jobs) {
            status=int(cudaStreamWaitEvent(stream,s.multiplied[r],0));
            if(!status) status=decode(job+regions);
        }
    }
    if(!status) status=int(cudaStreamWaitEvent(stream,s.multiplied[(jobs-1)%regions],0));
    return status;
}

// down(up * silu(gate)) of a routed call under one expert sort: the GLU into gate->output [routes, n] f16 as
// mistralrs_v100_gguf_iq_expert_glu_f16 does, then down over it into down->output [routes, gate->k] f16 as
// mistralrs_v100_gguf_iq_expert_f16 does (down reads gate->output, routed as gate). `copy` and `down_copy` as for those
// calls; serial runs every job on `stream`, pipelined spreads them over `streams` when a plan fits `workspace`.
extern "C" int mistralrs_v100_gguf_iq_expert_moe_f16(const GgufIqArgs* gate,const GgufIqArgs* up,const GgufIqArgs* down,
                                                    int copy,int down_copy,int schedule,void* workspace,
                                                    uint64_t workspace_bytes,const GgufMoeStreams* streams,
                                                    cudaStream_t stream) {
    const GgufIqArgs& a=*gate;
    const bool glu_i8=expert_i8(a,copy);
    const uint64_t glu_bytes=2*expert_copy_bytes(a,glu_i8);
    if(!glu_pair(a,up,copy) || !down || !copied_stack(*down,down_copy) || down->f32_output || down->input!=a.output
       || down->ids!=a.ids || down->experts!=a.experts || down->tokens!=a.tokens || down->topk!=a.topk
       || down->input_slots!=a.topk || down->k!=a.n || !workspace || (schedule!=kMoeSerial && schedule!=kMoePipelined)
       || (schedule==kMoePipelined && !streams))
        return int(cudaErrorInvalidValue);
    const bool down_i8=expert_i8(*down,down_copy);
    const uint64_t down_bytes=expert_copy_bytes(*down,down_i8);
    if(workspace_bytes<glu_bytes || workspace_bytes<down_bytes) return int(cudaErrorInvalidValue);
    MoeCall call{a,up->weight,*down,glu_i8,down_i8,serial_plan(a.experts,glu_bytes,down_bytes,workspace_bytes),
                 static_cast<uint8_t*>(workspace)};
    if(schedule==kMoePipelined && pipelined_plan(a.experts,glu_bytes,down_bytes,workspace_bytes,call.plan))
        return run_pipelined(call,*streams,stream);
    return run_serial(call,stream);
}

namespace {
constexpr int kSiluMulThreads = 256;
constexpr unsigned kSiluMulMaxBlocks = 4096;

__global__ void __launch_bounds__(kSiluMulThreads) silu_mul_kernel(const half2* gate,const half2* up,half2* out,
                                                                  uint64_t pairs) {
    for(uint64_t i=uint64_t(blockIdx.x)*kSiluMulThreads+threadIdx.x;i<pairs;i+=uint64_t(gridDim.x)*kSiluMulThreads) {
        const half2 g=gate[i];
        const half2 u=up[i];
        out[i]=__halves2half2(silu_mul_f16(__low2half(g),__low2half(u)),silu_mul_f16(__high2half(g),__high2half(u)));
    }
}
}

// out = up * silu(gate) over `values` (even) f16 values, bit for bit candle's silu and mul; one pass instead of two.
extern "C" int mistralrs_v100_silu_mul(const void* gate,const void* up,void* out,uint64_t values,cudaStream_t stream) {
    if(values%2) return int(cudaErrorInvalidValue);
    const uint64_t pairs=values/2;
    if(pairs==0) return int(cudaSuccess);
    const uint64_t blocks=(pairs+kSiluMulThreads-1)/kSiluMulThreads;
    silu_mul_kernel<<<unsigned(blocks<kSiluMulMaxBlocks ? blocks : kSiluMulMaxBlocks),kSiluMulThreads,0,stream>>>(
        static_cast<const half2*>(gate),static_cast<const half2*>(up),static_cast<half2*>(out),pairs);
    return int(cudaGetLastError());
}

namespace {
constexpr int kCollectiveThreads = 256;
constexpr unsigned kCollectiveMaxBlocksY = 4096;

__global__ void __launch_bounds__(kCollectiveThreads)
transpose_wrc_16b_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                         uint32_t world, uint32_t rows, uint32_t col_vecs) {
    const uint32_t out_row_vecs = world * col_vecs;
    const uint32_t vec_col = blockIdx.x * kCollectiveThreads + threadIdx.x;
    if (vec_col >= out_row_vecs) return;
    const uint32_t w = vec_col / col_vecs;
    const uint32_t c = vec_col - w * col_vecs;
    const uint64_t in_rank_vecs = uint64_t(rows) * col_vecs;
    const uint4* __restrict__ rank_src = src + uint64_t(w) * in_rank_vecs + c;
    for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
        dst[uint64_t(r) * out_row_vecs + vec_col] = rank_src[uint64_t(r) * col_vecs];
    }
}

struct V100RankPtrs {
    uint64_t ptrs[8];
};

__global__ void __launch_bounds__(kCollectiveThreads)
gather_peers_wrc_16b_kernel(V100RankPtrs ranks, uint4* __restrict__ dst, uint32_t world,
                            uint32_t local_rows, uint32_t packet_offset, uint32_t col_vecs) {
    const uint32_t out_row_vecs = world * col_vecs;
    const uint32_t vec_col = blockIdx.x * kCollectiveThreads + threadIdx.x;
    if (vec_col >= out_row_vecs) return;
    const uint32_t w = vec_col / col_vecs;
    const uint32_t c = vec_col - w * col_vecs;
    const uint4* __restrict__ base =
        reinterpret_cast<const uint4*>(ranks.ptrs[w]) + uint64_t(packet_offset) * col_vecs + c;
    for (uint32_t r = blockIdx.y; r < local_rows; r += gridDim.y) {
        dst[uint64_t(r) * out_row_vecs + vec_col] = base[uint64_t(r) * col_vecs];
    }
}

__global__ void __launch_bounds__(kCollectiveThreads)
ordered_sum_f32_kernel(V100RankPtrs ranks, float4* __restrict__ dst, uint32_t world,
                       uint32_t local_rows, uint32_t packet_offset, uint32_t width_vecs) {
    const uint64_t total_vecs = uint64_t(local_rows) * width_vecs;
    for (uint64_t idx = uint64_t(blockIdx.x) * kCollectiveThreads + threadIdx.x; idx < total_vecs;
         idx += uint64_t(gridDim.x) * kCollectiveThreads) {
        const uint32_t r = uint32_t(idx / width_vecs);
        const uint32_t c = uint32_t(idx - uint64_t(r) * width_vecs);
        const uint64_t row_offset = uint64_t(packet_offset + r) * width_vecs + c;
        float4 acc = reinterpret_cast<const float4*>(ranks.ptrs[0])[row_offset];
        for (uint32_t w = 1; w < world; ++w) {
            const float4 v = reinterpret_cast<const float4*>(ranks.ptrs[w])[row_offset];
            acc.x = __fadd_rn(acc.x, v.x);
            acc.y = __fadd_rn(acc.y, v.y);
            acc.z = __fadd_rn(acc.z, v.z);
            acc.w = __fadd_rn(acc.w, v.w);
        }
        dst[idx] = acc;
    }
}
}

extern "C" int mistralrs_v100_transpose_wrc_16b(
    const void* src, void* dst, uint32_t world, uint32_t rows, uint32_t cols_bytes, cudaStream_t stream) {
    if (cols_bytes % sizeof(uint4) != 0) return int(cudaErrorInvalidValue);
    const uint32_t col_vecs = cols_bytes / sizeof(uint4);
    if (world == 0 || rows == 0 || col_vecs == 0) return int(cudaSuccess);
    const uint32_t out_row_vecs = world * col_vecs;
    const unsigned blocks_x = (out_row_vecs + kCollectiveThreads - 1) / kCollectiveThreads;
    const unsigned blocks_y = rows < kCollectiveMaxBlocksY ? rows : kCollectiveMaxBlocksY;
    transpose_wrc_16b_kernel<<<dim3(blocks_x, blocks_y), kCollectiveThreads, 0, stream>>>(
        static_cast<const uint4*>(src), static_cast<uint4*>(dst), world, rows, col_vecs);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_gather_peers_wrc_16b(
    const uint64_t* rank_ptrs, void* dst, uint32_t world, uint32_t local_rows,
    uint32_t packet_offset, uint32_t cols_bytes, cudaStream_t stream) {
    if (cols_bytes % sizeof(uint4) != 0 || world > 8) return int(cudaErrorInvalidValue);
    const uint32_t col_vecs = cols_bytes / sizeof(uint4);
    if (world == 0 || local_rows == 0 || col_vecs == 0) return int(cudaSuccess);
    V100RankPtrs ranks = {};
    for (uint32_t w = 0; w < world; ++w) ranks.ptrs[w] = rank_ptrs[w];
    const uint32_t out_row_vecs = world * col_vecs;
    const unsigned blocks_x = (out_row_vecs + kCollectiveThreads - 1) / kCollectiveThreads;
    const unsigned blocks_y = local_rows < kCollectiveMaxBlocksY ? local_rows : kCollectiveMaxBlocksY;
    gather_peers_wrc_16b_kernel<<<dim3(blocks_x, blocks_y), kCollectiveThreads, 0, stream>>>(
        ranks, static_cast<uint4*>(dst), world, local_rows, packet_offset, col_vecs);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_ordered_sum_f32(
    const uint64_t* rank_ptrs, float* dst, uint32_t world, uint32_t local_rows,
    uint32_t packet_offset, uint32_t width, cudaStream_t stream) {
    if (width % 4 != 0 || world > 8) return int(cudaErrorInvalidValue);
    const uint32_t width_vecs = width / 4;
    const uint64_t total_vecs = uint64_t(local_rows) * width_vecs;
    if (world == 0 || total_vecs == 0) return int(cudaSuccess);
    V100RankPtrs ranks = {};
    for (uint32_t w = 0; w < world; ++w) ranks.ptrs[w] = rank_ptrs[w];
    const uint64_t blocks = (total_vecs + kCollectiveThreads - 1) / kCollectiveThreads;
    ordered_sum_f32_kernel<<<unsigned(blocks < kSiluMulMaxBlocks ? blocks : kSiluMulMaxBlocks),
                             kCollectiveThreads, 0, stream>>>(
        ranks, reinterpret_cast<float4*>(dst), world, local_rows, packet_offset, width_vecs);
    return int(cudaGetLastError());
}
