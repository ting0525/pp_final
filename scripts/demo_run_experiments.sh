#!/usr/bin/env bash
# ==============================================================================
# 第 35 組 SGM 立體視覺 GPU 平行化期末專題 — 全實驗程式逐項驗證腳本
#
# 用途：
#   依序實際執行專題報告中所有實驗程式，確認每個執行檔都能正常運作，
#   並直接在終端機印出：
#     1. 這一段跑的是哪個執行檔與對應的原始碼檔案
#     2. 實際執行的完整指令
#     3. 該程式實際算出的關鍵效能／記憶體／正確性數值
#   完整原始輸出也會同步存成 logs：results/demo_experiments.log
#
# 執行方式（乖乖排隊拿 1 張 RTX 5090，時間上限 5 分鐘）：
#   cd ~/sgm-pp
#   srun -p nvidia --gres=gpu:nvidia:1 --mem=16G -t 00:05:00 bash scripts/demo_run_experiments.sh
# ==============================================================================

set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/usr/local/cuda/bin:${PATH}"

# 測試資料集：Middlebury Motorcycle Half (1482 x 1000, D=128, 約 1.9 億格, 8 方向)
LEFT="data/motorcycle_half/im0.png"
RIGHT="data/motorcycle_half/im1.png"
GT="data/motorcycle_half/disp0.pfm"
W_DIR="data/w_moto_half"

mkdir -p results
LOG_FILE="results/demo_experiments.log"
: > "${LOG_FILE}"

START_TS=$(date +%s)

# 顏色設定（若輸出到終端機才啟用）
if [ -t 1 ]; then
    BOLD='\033[1m'
    CYAN='\033[96m'
    GREEN='\033[92m'
    YELLOW='\033[93m'
    DIM='\033[90m'
    RESET='\033[0m'
else
    BOLD=''; CYAN=''; GREEN=''; YELLOW=''; DIM=''; RESET=''
fi

# 印出大段標題
section() {
    echo ""
    echo -e "${CYAN}${BOLD}========================================================================================${RESET}"
    echo -e "${CYAN}${BOLD}  $1${RESET}"
    echo -e "${CYAN}${BOLD}========================================================================================${RESET}"
}

# 執行單一實驗程式：印出「項目說明 + 對應原始碼 + 指令 + 關鍵數值」，並把完整輸出寫入 log
run_exp() {
    local title="$1"
    local files="$2"
    local desc="$3"
    local filter="$4"
    shift 4

    echo ""
    echo -e "${YELLOW}${BOLD}▶ ${title}${RESET}"
    echo -e "  ${BOLD}對應程式檔案${RESET}：${files}"
    echo -e "  ${BOLD}實驗內容說明${RESET}：${desc}"
    echo -e "  ${DIM}執行指令：$*${RESET}"

    {
        echo ""
        echo "===== ${title} | ${files} ====="
        echo "CMD: $*"
    } >> "${LOG_FILE}"

    local out
    out=$("$@" 2>&1)
    echo "${out}" >> "${LOG_FILE}"

    # 只挑關鍵數值印在終端機，避免畫面洗版（完整 raw output 已寫入 LOG_FILE）
    echo "${out}" | grep -E "${filter}" | sed 's/^/    /' || true
    echo -e "  ${GREEN}[OK] 執行成功${RESET}"
}

# ==============================================================================
# 前置確認：硬體資訊與執行檔檢查
# ==============================================================================
section "第 35 組 SGM 期末專題 — 全實驗程式逐項驗證（含原始碼對照與實測數值）"
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)
echo -e "  使用 GPU  ：${BOLD}${GPU_INFO}${RESET}"
echo -e "  測試資料  ：Motorcycle Half (1482 x 1000, D=128, 189.7M cells, 8 paths)"
echo -e "  完整紀錄  ：${LOG_FILE}"

# 確認所有實驗執行檔已編譯完成；若尚未轉檔 W 系列輸入，則自動轉換
make all gpu w_gpu -j8 >> "${LOG_FILE}" 2>&1
if [ ! -f "${W_DIR}/meta.txt" ]; then
    ./build/png_to_u8 "${LEFT}" "${RIGHT}" 128 "${W_DIR}" >> "${LOG_FILE}" 2>&1
fi

# ==============================================================================
# 第一部分：CPU 基準程式（./build/sgm_cpu）
# 對應原始碼：src/main_cpu.cpp, src/sgm_v0_cpu.cpp, src/sgm_v4_cpu_simd.cpp
# ==============================================================================
section "第一部分：CPU 基準對照程式（執行檔：./build/sgm_cpu）"

# 1-1. 單執行緒純量參考版（V0）— 所有 GPU 版本的黃金標準答案與速度基準
run_exp \
    "1-1. CPU 單執行緒參考版 (V0)" \
    "src/sgm_v0_cpu.cpp + src/main_cpu.cpp" \
    "單核純量執行 9x7 Census + 8 方向 SGM + WTA 與左右檢查，作為正確性與加速比基準" \
    "^(version=|simd=|threads=|total_ms=|agg_total_ms=|bad2_wta=|bad2_lr=|lr_kept=)" \
    ./build/sgm_cpu --version v0 --left "${LEFT}" --right "${RIGHT}" --D 128 --iters 1 --gt "${GT}" --gt-scale 1

# 1-2. 多核心 OpenMP + AVX-512 向量化 CPU 版（V4）— 內建 --verify 與 V0 逐位元比對
run_exp \
    "1-2. CPU 8 核 OpenMP + AVX-512 向量版 (V4)" \
    "src/sgm_v4_cpu_simd.cpp + src/main_cpu.cpp" \
    "8 執行緒動態分配路徑 + 64-way AVX-512 一次算 64 個視差，並驗證與 V0 diff=0" \
    "^(version=|simd=|threads=|total_ms=|agg_total_ms=|diff_S=|diff_dispLR=)" \
    ./build/sgm_cpu --version v4 --threads 8 --left "${LEFT}" --right "${RIGHT}" --D 128 --iters 1 --verify

# ==============================================================================
# 第二部分：GPU 路線一「共用同一張總分表 S」（./build/sgm_gpu）
# 包含：8 趟資料壓縮／現場重算（v1a, v1b, v1c）與 4 趟合併掃描（v2a, v2b, v2c, v3, v3c）
# ==============================================================================
section "第二部分：GPU 路線一「共用總分表 S」（執行檔：./build/sgm_gpu）"

GPU_FILTER="^(version=|gpu_mem_bytes=|full_pipeline_median_ms=|agg_total_median_ms=|agg_vert_diag_median_ms=|launch_count=|K=|Wb=|bad2_lr_pct=)"

# 2-1. V1a：基本 GPU 8 趟版（32-bit int 存 C 與 S）
run_exp \
    "2-1. 基本 GPU 八趟版 (v1a / 8Pass-4B4B)" \
    "src/sgm_v1_gpu.cu + include/sgm_gpu_common.cuh" \
    "每條路徑一個 CUDA block、shared memory 雙緩衝 + warp shuffle 歸約，C/S 皆為 int32" \
    "${GPU_FILTER}" \
    ./build/sgm_gpu --version v1a --left "${LEFT}" --right "${RIGHT}" --D 128 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

# 2-2. V1b：無損資料壓縮版（uint8 C / uint16 S，記憶體省 61%）
run_exp \
    "2-2. 無損資料壓縮版 (v1b / 8Pass-1B2B)" \
    "src/sgm_v1_gpu.cu + include/sgm_gpu_common.cuh" \
    "利用上限 L<=182、S<=1456，將 C 壓成 uint8、S 壓成 uint16，VRAM 省 61% 且時間砍半" \
    "${GPU_FILTER}" \
    ./build/sgm_gpu --version v1b --left "${LEFT}" --right "${RIGHT}" --D 128 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

# 2-3. V1c：不存成本表、現場重算 Census 版（記憶體省 73%，共用總分表最快版）
run_exp \
    "2-3. 現場重算省記憶體版 (v1c / 8Pass-NoCost)" \
    "src/sgm_v3_gpu.cu + include/sgm_gpu_merged.cuh (CensusCost::__popcll)" \
    "完全刪除大表 C，聚合時以 __ldg + __popcll 現場算漢明距離，VRAM 省 73%" \
    "${GPU_FILTER}" \
    ./build/sgm_gpu --version v1c --left "${LEFT}" --right "${RIGHT}" --D 128 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

# 2-4. V2a：四趟合併・逐列啟動 kernel 版（對照實驗：2000 次 kernel launch）
run_exp \
    "2-4. 四趟合併・逐列啟動版 (v2a / 4Pass-PerRow)" \
    "src/sgm_v2_gpu.cu + include/sgm_gpu_merged.cuh" \
    "合併垂直與雙斜角為一趟，每掃一列啟動一次 kernel（共 2000 次 launch）" \
    "${GPU_FILTER}" \
    ./build/sgm_gpu --version v2a --left "${LEFT}" --right "${RIGHT}" --D 128 --K 1 --Wb 4 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

# 2-5. V2b：四趟合併・梯形 Halo 分塊重算版（K=8, Wb=32）
run_exp \
    "2-5. 四趟合併・梯形分塊重算版 (v2b / 4Pass-Halo)" \
    "src/sgm_v2_gpu.cu + include/sgm_gpu_merged.cuh (sweep_merged)" \
    "每次處理 K=8 列，額外重算兩側梯形 halo 邊界來換取 block 間獨立執行" \
    "${GPU_FILTER}" \
    ./build/sgm_gpu --version v2b --left "${LEFT}" --right "${RIGHT}" --D 128 --K 8 --Wb 32 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

# 2-6. V2c：四趟合併・Cooperative 全域同步版（grid.sync() + __ldcg）
run_exp \
    "2-6. 四趟合併・全域同步版 (v2c / 4Pass-Coop)" \
    "src/sgm_v2c_gpu.cu (sweep_coop_kernel)" \
    "上下各 1 次 cudaLaunchCooperativeKernel，每列用 __ldcg 讀 L2 並呼叫 grid.sync() 全卡同步" \
    "${GPU_FILTER}" \
    ./build/sgm_gpu --version v2c --left "${LEFT}" --right "${RIGHT}" --D 128 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

# 2-7. V3：梯形分塊重算 + 現場重算 Census 版
run_exp \
    "2-7. 梯形分塊 + 現場重算版 (v3 / 4Pass-HaloNC)" \
    "src/sgm_v3_gpu.cu + include/sgm_gpu_merged.cuh" \
    "在 v2b 梯形分塊架構下移除成本表 C，改用 Census 現場重算" \
    "${GPU_FILTER}" \
    ./build/sgm_gpu --version v3 --left "${LEFT}" --right "${RIGHT}" --D 128 --K 8 --Wb 32 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

# 2-8. V3c：全域同步 + 現場重算 Census 版（DRAM 流量省 52%，但 Barrier Stall 44%）
run_exp \
    "2-8. 全域同步 + 現場重算版 (v3c / 4Pass-CoopNC)" \
    "src/sgm_v2c_gpu.cu + include/sgm_gpu_merged.cuh" \
    "不存 C 表的全域同步版；DRAM 流量比 v1c 少 52%，但 1998 次 grid.sync() 使 stall 達 44%" \
    "${GPU_FILTER}" \
    ./build/sgm_gpu --version v3c --left "${LEFT}" --right "${RIGHT}" --D 128 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

# ==============================================================================
# 第三部分：GPU 路線二「1-Warp 全暫存器 + 八方向並行 + 原子折衷」（./build/sgm_w）
# 對應原始碼：src/sgm.cu（單一檔案實作全部 W 系列 kernel 與 WTA）
# ==============================================================================
section "第三部分：GPU 路線二「八方向並行與暫存器優化」（執行檔：./build/sgm_w）"

W_FILTER="^(gpu W|  memory:|  e2e W)"

# 3-1. W0：1-Warp 全暫存器基準版（預存成本表 C + 2B S）
run_exp \
    "3-1. 1-Warp 全暫存器基準版 (W0 / 1Warp-Base)" \
    "src/sgm.cu (agg_kernel: 1 warp = 1 path, __reduce_min_sync)" \
    "每條路徑只用 1 個 warp（32 threads）、不用 shared memory，跨 lane 用 shuffle 傳鄰值" \
    "${W_FILTER}" \
    ./build/sgm_w "${W_DIR}" W0 10 --noref

# 3-2. W1：1-Warp + 現場重算 Census（對照半尺寸與原尺寸規模效應）
run_exp \
    "3-2. 1-Warp + 現場重算版 (W1 / 1Warp-NoCost)" \
    "src/sgm.cu (agg_kernel, ONFLY=true)" \
    "在 1-warp 架構下拿掉成本表 C，展現同一優化在不同架構與規模下的反轉效應" \
    "${W_FILTER}" \
    ./build/sgm_w "${W_DIR}" W1 10 --noref

# 3-3. W2：八方向各寫一張 1-byte Lr 表（依序執行，只寫不讀 S）
run_exp \
    "3-3. 八方向獨立寫出 1B 表・依序版 (W2 / 8Dir-1BL-Seq)" \
    "src/sgm.cu (agg_kernel, OUT=1 + wta_kernel)" \
    "每個方向各自寫出 1-byte Lr 表，消除聚合期讀改寫 S 的流量，由 WTA 最後加總" \
    "${W_FILTER}" \
    ./build/sgm_w "${W_DIR}" W2 10 --noref

# 3-4. W3：單一 kernel 讓八方向同時並行
run_exp \
    "3-4. 八方向同時並行版 (W3 / 8Dir-1BL-Par)" \
    "src/sgm.cu (agg_kernel, blk_off 多方向並行排程)" \
    "利用各方向寫入獨立 Lr 互不衝突的特性，單一 kernel 讓 8 方向同時執行，速度近翻倍" \
    "${W_FILTER}" \
    ./build/sgm_w "${W_DIR}" W3 10 --noref

# 3-5. W5：八方向並行 + half2 成對計算（一次算兩個視差，零誤差整數編碼）
run_exp \
    "3-5. 八方向並行 + half2 成對運算版 (W5 / 8Dir-half2)" \
    "src/sgm.cu (agg_h2_kernel: __hmin2 / __hadd2 / __hsub2 / __byte_perm)" \
    "將相鄰 2 個視差打包進 __half2（1024+v 精確整數編碼）一次完成 DP 更新" \
    "${W_FILTER}" \
    ./build/sgm_w "${W_DIR}" W5 10 --noref

# 3-6. W5v2：八方向並行 + half2 + 16-byte ulonglong2 向量讀取（極速最佳版）
run_exp \
    "3-6. 極速最佳版：half2 + 16B 向量讀取 (W5v2 / 8Dir-VecBest)" \
    "src/sgm.cu (agg_h2_kernel, VEC=2: ulonglong2 16-byte load)" \
    "在 W5 上加入大視差（D>128）16B 向量讀取；純核心 ~2.52ms 追平開源 libSGM" \
    "${W_FILTER}" \
    ./build/sgm_w "${W_DIR}" W5v2 10 --noref

# 3-7. W9w：2-byte S + 64-bit 打包 atomicAdd 並行（記憶體折衷版）
run_exp \
    "3-7. 省記憶體並行折衷版：64-bit 打包 atomicAdd (W9w / Atomic-2BS)" \
    "src/sgm.cu (agg_kernel, OUT=3: 64-bit atomicAdd)" \
    "只留一張 2-byte S 表（1/4 VRAM），4 個 16-bit 視差打包成 64-bit 做無進位原子累加" \
    "${W_FILTER}" \
    ./build/sgm_w "${W_DIR}" W9w 10 --noref

# ==============================================================================
# 第四部分：業界開源標竿對照（./build/bench_libsgm）
# 對應原始碼：src/bench_libsgm.cu + third_party_build/libSGM
# ==============================================================================
section "第四部分：業界開源標竿對照 libSGM（執行檔：./build/bench_libsgm）"

run_exp \
    "4-1. Fixstars libSGM 開源標竿" \
    "src/bench_libsgm.cu + third_party_build/libSGM (8 streams + 1B L)" \
    "同圖、同 8 方向設定下量測業界開源 CUDA SGM 核心時間，驗證 W5v2 已達同級水準" \
    "^(version=|full_pipeline_median_ms=|pipeline_g_updates_per_s=|gpu_mem_bytes=)" \
    ./build/bench_libsgm --left "${LEFT}" --right "${RIGHT}" --D 128 --paths 8 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

# ==============================================================================
# 第五部分：進階硬體與精準度驗證實驗（./build/sgm_gpu）
# 1. 170-SM 波次量化（Wave Quantization）：v2b K=16, Wb=8 vs Wb=9
# 2. 4 方向 vs 8 方向速度與錯誤率權衡：v1c --paths 4 vs --paths 8
# ==============================================================================
section "第五部分：進階硬體與精準度實驗（執行檔：./build/sgm_gpu）"

# 5-1. Wave Quantization：Wb=8（186 blocks = 2 waves）vs Wb=9（165 blocks = 1 wave）
run_exp \
    "5-1a. 170-SM 波次量化實驗：Wb=8（186 blocks = 2 波）" \
    "src/sgm_v2_gpu.cu (v2b, K=16, Wb=8)" \
    "186 個 block 超過 RTX 5090 的 170 顆 SM，被迫分成 2 波執行" \
    "^(version=|K=|Wb=|agg_vert_diag_median_ms=|full_pipeline_median_ms=)" \
    ./build/sgm_gpu --version v2b --left "${LEFT}" --right "${RIGHT}" --D 128 --K 16 --Wb 8 --warmup 3 --iters 10

run_exp \
    "5-1b. 170-SM 波次量化實驗：Wb=9（165 blocks = 1 波，快 ~20%）" \
    "src/sgm_v2_gpu.cu (v2b, K=16, Wb=9)" \
    "寬度僅 +1，block 數降至 165 <= 170，剛好 1 波跑完，agg_vert_diag 顯著加快" \
    "^(version=|K=|Wb=|agg_vert_diag_median_ms=|full_pipeline_median_ms=)" \
    ./build/sgm_gpu --version v2b --left "${LEFT}" --right "${RIGHT}" --D 128 --K 16 --Wb 9 --warmup 3 --iters 10

# 5-2. 4 方向 vs 8 方向權衡（v1c）
run_exp \
    "5-2a. 速度與精準度權衡：只跑 4 方向（水平 + 垂直）" \
    "src/sgm_v3_gpu.cu (v1c, --paths 4)" \
    "省略四條斜角路徑，量測加速比與 bad-2px 錯誤率變化" \
    "^(version=|paths=|full_pipeline_median_ms=|bad2_lr_pct=|lr_kept_pct=)" \
    ./build/sgm_gpu --version v1c --left "${LEFT}" --right "${RIGHT}" --D 128 --paths 4 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

run_exp \
    "5-2b. 速度與精準度權衡：完整 8 方向（含四條斜角）" \
    "src/sgm_v3_gpu.cu (v1c, --paths 8)" \
    "加入四條斜角路徑，對比 4 方向的速度與錯誤率改善幅度" \
    "^(version=|paths=|full_pipeline_median_ms=|bad2_lr_pct=|lr_kept_pct=)" \
    ./build/sgm_gpu --version v1c --left "${LEFT}" --right "${RIGHT}" --D 128 --paths 8 --warmup 3 --iters 10 --gt "${GT}" --gt-scale 1

END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))
section "全部實驗程式驗證完成！（總耗時 ${ELAPSED} 秒，完整原始輸出已存至 ${LOG_FILE}）"
