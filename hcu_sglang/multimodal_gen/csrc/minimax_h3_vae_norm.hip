// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {
using H4 = _Float16 __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));

__device__ inline float squares(F4 x, float acc) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf(x[i], x[i], acc);
    return acc;
}

__global__ void qk_kernel(const H4* qkv, const H4* cache, const int64_t* positions,
                          H4* q, H4* k, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = idx % 16;
    int head = idx / 32;
    int key = idx / 16 % 2;
    F4 x = __builtin_convertvector(qkv[head * 48 + key * 16 + lane], F4);
    float sum = squares(x, 0.f);
    #pragma unroll
    for (int s = 8; s; s >>= 1) sum += __shfl_xor(sum, s);
    H4 y = __builtin_convertvector(x * rsqrtf(sum / 64.f + eps), H4);
    int partner = lane < 6 ? lane + 6 : lane - 6;
    int2 bits = __builtin_bit_cast(int2, y);
    bits.x = __shfl(bits.x, partner, 16);
    bits.y = __shfl(bits.y, partner, 16);
    if (lane < 12) {
        int64_t pos = positions[head / 32];
        auto ptr = cache + pos * 12 + lane % 6;
        F4 c = __builtin_convertvector(ptr[0], F4);
        F4 s = __builtin_convertvector(ptr[6], F4);
        F4 a = __builtin_convertvector(y, F4);
        F4 b = __builtin_convertvector(__builtin_bit_cast(H4, bits), F4);
        if (lane < 6) {
            y = __builtin_convertvector(a * c - b * s, H4);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned out; _Float16 yi = y[i], ci = ptr[0][i];
                asm("v_fma_mixlo_f16 %0, %1, %2, %3 op_sel_hi:[1,1,0]"
                    : "=v"(out) : "v"((unsigned)__builtin_bit_cast(unsigned short, yi)),
                      "v"((unsigned)__builtin_bit_cast(unsigned short, ci)), "v"(b[i] * s[i]));
                y[i] = __builtin_bit_cast(_Float16, (unsigned short)out);
            }
        }
    }
    (key ? k : q)[head * 16 + lane] = y;
}

__global__ void block_kernel(const F4* x, const F4* w, H4* y, float eps) {
    int i = threadIdx.x;
    int base = blockIdx.x * 512 + i;
    F4 a = x[base], b = x[base + 256];
    float sum = squares(b, squares(a, 0.f));
    #pragma unroll
    for (int s = 32; s; s >>= 1) sum += __shfl_xor(sum, s);
    __shared__ float partial[4];
    if (i % 64 == 0) partial[i / 64] = sum;
    __syncthreads();
    float total = (partial[0] + partial[2]) + (partial[1] + partial[3]);
    float inv = rsqrtf(total / 2048.f + eps);
    y[base] = __builtin_convertvector((a * inv) * w[i], H4);
    y[base + 256] = __builtin_convertvector((b * inv) * w[i + 256], H4);
}
}

extern "C" int launch_qk(const H4* x, const H4* cache, const int64_t* pos,
                         H4* q, H4* k, float eps, hipStream_t stream) {
    constexpr int threads = 256;
    qk_kernel<<<1797 * 1024 / threads, threads, 0, stream>>>(x, cache, pos, q, k, eps);
    return hipGetLastError();
}

extern "C" int launch_block(const F4* x, const F4* w, H4* y, float eps, hipStream_t stream) {
    block_kernel<<<1797, 256, 0, stream>>>(x, w, y, eps);
    return hipGetLastError();
}
