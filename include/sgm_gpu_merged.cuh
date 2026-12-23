#pragma once

#include "sgm_gpu_common.cuh"

namespace sgm_gpu_detail {

struct MaterializedCost {
    const std::uint8_t* volume;

    __device__ __forceinline__ std::uint8_t operator()(std::size_t, int, int, std::size_t offset) const {
        return volume[offset];
    }
};

// 【優化重點：現場重算省記憶體（以算力換頻寬）】刪除整張匹配成本表 C（VRAM 累計省 73%），
// 聚合時直接用 __ldg 讀唯讀快取，並以單一硬體指令 __popcll 現場算出 62-bit 漢明距離
struct CensusCost {
    const std::uint64_t* left;
    const std::uint64_t* right;

    __device__ __forceinline__ std::uint8_t operator()(std::size_t row, int gx, int d, std::size_t) const {
        // Disparity lanes share the left descriptor and read contiguous right descriptors.
        return static_cast<std::uint8_t>(
            gx < d ? MAX_CENSUS_COST : __popcll(__ldg(&left[row + gx]) ^ __ldg(&right[row + gx - d])));
    }
};

template <int D_VAL>
static __global__ void aggregate_v3_horiz_kernel(const std::uint64_t* __restrict__ censusL,
                                                 const std::uint64_t* __restrict__ censusR,
                                                 std::uint16_t* __restrict__ S,
                                                 int W, int H, int dx, int P1, int P2) {
    constexpr int NUM_WARPS = D_VAL / 32;
    __shared__ int sh_L[2][D_VAL + 2];
    __shared__ int warp_mins[2][NUM_WARPS];

    const int y = static_cast<int>(blockIdx.x);
    if (y >= H) {
        return;
    }
    const int d = static_cast<int>(threadIdx.x);
    const int wid = d / 32;
    const int lane = d % 32;
    const auto row = static_cast<std::size_t>(y) * W;
    const CensusCost cost_at{censusL, censusR};
    int x = dx > 0 ? 0 : W - 1;

    if (d == 0) {
        sh_L[0][0] = sh_L[1][0] = INF_PEN;
        sh_L[0][D_VAL + 1] = sh_L[1][D_VAL + 1] = INF_PEN;
    }

    auto offset = (row + x) * D_VAL + d;
    int curL = cost_at(row, x, d, offset);
    S[offset] += static_cast<std::uint16_t>(curL);
    sh_L[0][d + 1] = curL;
    int reduced = warp_min(curL);
    if (lane == 0) {
        warp_mins[0][wid] = reduced;
    }
    __syncthreads();

    int prev_b = 0;
    for (x += dx; x >= 0 && x < W; x += dx) {
        const int cur_b = prev_b ^ 1;
        int m = warp_mins[prev_b][0];
        #pragma unroll
        for (int w = 1; w < NUM_WARPS; ++w) {
            m = min(m, warp_mins[prev_b][w]);
        }
        const int p_same = sh_L[prev_b][d + 1];
        const int p_m1 = sh_L[prev_b][d] + P1;
        const int p_p1 = sh_L[prev_b][d + 2] + P1;
        const int best = min(min(p_same, m + P2), min(p_m1, p_p1));
        offset = (row + x) * D_VAL + d;
        const auto cur_cost = cost_at(row, x, d, offset);
        // Narrow before reusing the path value, as in V0 and V1b.
        curL = static_cast<std::uint8_t>(cur_cost + (best - m));
        S[offset] += static_cast<std::uint16_t>(curL);
        sh_L[cur_b][d + 1] = curL;
        reduced = warp_min(curL);
        if (lane == 0) {
            warp_mins[cur_b][wid] = reduced;
        }
        __syncthreads();
        prev_b = cur_b;
    }
}

template <int D>
void launch_v3_horiz(const std::uint64_t* censusL, const std::uint64_t* censusR, std::uint16_t* S,
                    int W, int H, int P1, int P2) {
    aggregate_v3_horiz_kernel<D><<<H, D>>>(censusL, censusR, S, W, H, 1, P1, P2);
    CUDA_CHECK(cudaGetLastError());
    aggregate_v3_horiz_kernel<D><<<H, D>>>(censusL, censusR, S, W, H, -1, P1, P2);
    CUDA_CHECK(cudaGetLastError());
}

template <int D>
__device__ __forceinline__ void store_merged_path(std::uint8_t* sh_L, std::uint8_t* sh_wmin,
                                                 std::size_t slot, int d, std::uint8_t value) {
    constexpr int NUM_WARPS = D / 32;
    sh_L[slot * D + d] = value;
    const int wmin = warp_min(value);
    if ((d & 31) == 0) {
        sh_wmin[slot * NUM_WARPS + (d >> 5)] = static_cast<std::uint8_t>(wmin);
    }
}

template <int D>
__device__ __forceinline__ std::uint8_t merged_path_step(const std::uint8_t* sh_L,
                                                        const std::uint8_t* sh_wmin,
                                                        std::size_t slot, int d, int cost,
                                                        int P1, int P2) {
    constexpr int NUM_WARPS = D / 32;
    const auto* mins = sh_wmin + slot * NUM_WARPS;
    int m = mins[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w) {
        m = min(m, static_cast<int>(mins[w]));
    }
    const auto* prev = sh_L + slot * D;
    const int p_same = prev[d];
    const int p_m1 = d > 0 ? prev[d - 1] + P1 : INF_PEN;
    const int p_p1 = d + 1 < D ? prev[d + 1] + P1 : INF_PEN;
    const int best = min(min(p_same, m + P2), min(p_m1, p_p1));
    // CPU V0 narrows each path value before aggregation and reuse.
    return static_cast<std::uint8_t>(cost + (best - m));
}

// 【優化嘗試：四趟合併・梯形分塊重算】一次處理 K 列，額外重算兩側梯形 Halo 邊界來換取 block 間獨立執行
template <int DIR_Y, int D_VAL, int COLS_PAR, typename CostAt>
__device__ __forceinline__ void sweep_merged(
    CostAt cost_at, std::uint16_t* __restrict__ S, const std::uint8_t* __restrict__ Lold,
    std::uint8_t* __restrict__ Lnew, int W, int H, int y0, int K_actual, int Wb, int P1, int P2,
    std::uint8_t* smem) {
    static_assert(DIR_Y == 1 || DIR_Y == -1);
    static_assert(D_VAL % 32 == 0 && D_VAL * COLS_PAR == 512);
    const int d = static_cast<int>(threadIdx.x);
    const int c = static_cast<int>(threadIdx.y);
    const int a = static_cast<int>(blockIdx.x) * Wb;
    const int b = a + min(W - a, Wb);
    const int span = Wb + 2 * K_actual;
    const int origin = a - K_actual;

    // Both arrays use the same [buffer][local column][direction] slot.
    auto* sh_L = smem;
    auto* sh_wmin = sh_L + static_cast<std::size_t>(2) * span * 3 * D_VAL;

    if (y0 > 0) {
        const int lx_lo = max(0, origin) - origin;
        const int lx_hi = a + min(W - a, Wb + K_actual) - origin;
        for (int lx = lx_lo + c; lx < lx_hi; lx += COLS_PAR) {
            const int gx = origin + lx;
            #pragma unroll
            for (int dir = 0; dir < 3; ++dir) {
                const auto global_slot = static_cast<std::size_t>(gx) * 3 + dir;
                const auto shared_slot = static_cast<std::size_t>(lx) * 3 + dir;
                store_merged_path<D_VAL>(sh_L, sh_wmin, shared_slot, d, Lold[global_slot * D_VAL + d]);
            }
        }
        __syncthreads();
    }

    for (int k = 0; k < K_actual; ++k) {
        const int prev_b = k & 1;
        const int cur_b = prev_b ^ 1;
        const int y_cur = DIR_Y > 0 ? y0 + k : (H - 1 - y0) - k;
        const auto row = static_cast<std::size_t>(y_cur) * W;
        const bool first_row = y0 == 0 && k == 0;
        const bool last_in_batch = k + 1 == K_actual;
        // 【實作難度：梯形邊界幾何】每往上一列斜角依賴就往左右各多擴展 1 欄（半徑 r = K_actual - 1 - k）
        const int r = K_actual - 1 - k;
        const int lx_lo = max(0, a - r) - origin;
        const int lx_hi = b + min(W - b, r) - origin;
        const auto prev_row = static_cast<std::size_t>(prev_b) * span;
        const auto cur_row = static_cast<std::size_t>(cur_b) * span;
        for (int lx = lx_lo + c; lx < lx_hi; lx += COLS_PAR) {
            const int gx = origin + lx;
            const auto offset = (row + gx) * D_VAL + d;
            const auto cost = cost_at(row, gx, d, offset);
            std::uint8_t curL[3] = {cost, cost, cost};
            if (!first_row) {
                curL[0] = merged_path_step<D_VAL>(sh_L, sh_wmin, (prev_row + lx) * 3, d, cost, P1, P2);
                if (gx > 0) {
                    curL[1] = merged_path_step<D_VAL>(sh_L, sh_wmin, (prev_row + (lx - 1)) * 3 + 1,
                                                      d, cost, P1, P2);
                }
                if (gx < W - 1) {
                    curL[2] = merged_path_step<D_VAL>(sh_L, sh_wmin, (prev_row + (lx + 1)) * 3 + 2,
                                                      d, cost, P1, P2);
                }
            }
            // 只有真正負責該有效欄位 [a, b) 的 block 才寫入總分表 S，兩側重算區絕不重複累加
            if (gx >= a && gx < b) {
                S[offset] += static_cast<std::uint16_t>(curL[0] + curL[1] + curL[2]);
            }

            if (!last_in_batch) {
                const auto cur_slot = (cur_row + lx) * 3;
                #pragma unroll
                for (int dir = 0; dir < 3; ++dir) {
                    store_merged_path<D_VAL>(sh_L, sh_wmin, cur_slot + dir, d, curL[dir]);
                }
            } else if (y0 + K_actual < H) {
                // The last row has no halo, so each column has exactly one writer.
                const auto global_slot = static_cast<std::size_t>(gx) * 3;
                #pragma unroll
                for (int dir = 0; dir < 3; ++dir) {
                    Lnew[(global_slot + dir) * D_VAL + d] = curL[dir];
                }
            }
        }
        if (!last_in_batch) {
            __syncthreads();
        }
    }
}

template <int D>
constexpr std::size_t merged_smem_bytes(int Wb, int K_actual) {
    const auto span = static_cast<std::size_t>(Wb) + static_cast<std::size_t>(2) * K_actual;
    return 2 * span * 3 * (D + D / 32);
}

template <int D, typename Kernel>
void configure_merged_sweep(int K, int Wb, int H, Kernel downward, Kernel upward,
                            const char* version) {
    const auto smem_bytes = merged_smem_bytes<D>(Wb, std::min(K, H));
    int dev = 0;
    int max_optin = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    if (smem_bytes > static_cast<std::size_t>(max_optin)) {
        throw std::runtime_error(std::string(version) + " merged sweep requests " +
                                 std::to_string(smem_bytes) +
                                 " bytes of shared memory per block, device maximum is " +
                                 std::to_string(max_optin) + " bytes");
    }
    if (smem_bytes > 48 * 1024) {
        const int bytes = static_cast<int>(smem_bytes);
        CUDA_CHECK(cudaFuncSetAttribute(downward, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        CUDA_CHECK(cudaFuncSetAttribute(upward, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    }
}

}  // namespace sgm_gpu_detail
