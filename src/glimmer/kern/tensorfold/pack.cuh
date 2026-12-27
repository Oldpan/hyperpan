// Copyright 2026 TensorFold contributors. SPDX-License-Identifier: Apache-2.0
// Hyperpan excerpt of modelopt_pack.cu for the two NVFP4 packing passes.
// NVFP4 codes [n, k/2] (low nibble first) into words [npad/64][k/64][8][32][2], rows past n zero (nvfp4.packWords).
extern "C" __global__ void __launch_bounds__(256) tf_pack_fp4_words(const uint8_t* __restrict__ codes, uint32_t* __restrict__ out,
                                                                    int n, int k, long long total) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int v = i & 1, lane = (i >> 1) & 31, j = (i >> 6) & 7;
  const long long tg = i >> 9;
  const int kg = k / 64, g = tg % kg;
  const long long row = (tg / kg) * 64 + j * 8 + (lane >> 2);
  uint32_t word = 0;
  if (row < n) {
    const int offs[8] = {0, 8, 16, 24, 1, 9, 17, 25};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int input = g * 64 + 32 * v + 2 * (lane & 3) + offs[p];
      const uint8_t byte = codes[row * (k / 2) + input / 2];
      word |= static_cast<uint32_t>((input & 1) ? byte >> 4 : byte & 0xF) << (4 * p);
    }
  }
  out[i] = word;
}

// e4m3 scales [n, k/16] into [npad/64][k/64][64][4] bytes, rows past n zero (nvfp4.packScales).
extern "C" __global__ void __launch_bounds__(256) tf_pack_fp4_scales(const uint8_t* __restrict__ scales, uint8_t* __restrict__ out,
                                                                     int n, int k, long long total) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int q = i % 4, c = (i / 4) % 64;
  const long long tg = i / 256;
  const int kg = k / 64, g = tg % kg;
  const long long row = (tg / kg) * 64 + c;
  out[i] = row < n ? scales[row * (k / 16) + g * 4 + q] : 0;
}
