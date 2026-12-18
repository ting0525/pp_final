# NTHU Parallel Programming Final Project — SGM Stereo Matching on GPU

國立清華大學平行程式設計（周志遠教授）期末專題：零外部相依（C++17 / CUDA，無 OpenCV）之 **Semi-Global Matching (SGM)** 雙眼立體視覺平行化實作與微架構瓶頸剖析。

## 快速瀏覽
- **完整報告（PDF，9 頁）**：[`latex_report/main.pdf`](latex_report/main.pdf)（零基礎故事式編排，含 6 張 TikZ 示意圖與 9 張實驗圖表）
- **LaTeX 原始碼**：[`latex_report/main.tex`](latex_report/main.tex)（可直接壓縮 `latex_report/` 上傳 Overleaf，選 **XeLaTeX** 編譯）
- **實驗數據表（CSV）**：[`results_tables/`](results_tables/)（消融實驗、`V2b` 掃參、`ncu` 硬體計數器、4 vs. 8 方向權衡）

## 專案結構

```text
pp_final/
├── README.md
├── Makefile                 # 編譯 CPU / GPU / libSGM 基準與單元測試
├── include/                 # 共用標頭檔與 CUDA helper
├── src/
│   ├── sgm_v0_cpu.cpp       # V0: 單核 C++17 黃金參考版（0-diff 基準）
│   ├── sgm_v1_gpu.cu        # V1a (4B/4B) & V1b (1B/2B 壓縮) GPU 8-pass
│   ├── sgm_v2_gpu.cu        # V2a (逐列) & V2b (梯形 Halo 分塊) GPU 4-pass 合併
│   ├── sgm_v2c_gpu.cu       # V2c & V3c Cooperative Launch (grid.sync + __ldcg)
│   ├── sgm_v3_gpu.cu        # V1c (8-pass) & V3 (4-pass) on-the-fly Census（不存 C 表）
│   ├── sgm_v4_cpu_simd.cpp  # V4: CPU OpenMP + 64-way uint8 AVX-512
│   └── bench_libsgm.cu      # Fixstars libSGM 對照基準
├── tests/                   # 單元測試與 0-diff 驗證
├── scripts/                 # 基準分析與圖表產生腳本
├── slurm/                   # Slurm 執行與 Nsight Compute (ncu) 剖析腳本
├── third_party/             # stb_image / stb_image_write（零外部相依）
├── results_tables/          # 實測數據 CSV
└── latex_report/            # 獨立打包之 LaTeX 報告（main.tex / main.pdf / figures/）
```

## 核心成果摘要（RTX 5090 + AMD EPYC 9654）

- **100% 逐位元一致（0 誤差）**：所有自寫版本（`V0`, `V1a/b/c`, `V2a/b/c`, `V3/V3c`, `V4`）在 4 組 Middlebury 資料集上與 CPU `V0` 逐位元完全一致。
- **最佳自寫 GPU 版本 `V1c`（1B/2B 壓縮 + on-the-fly Census）**：
  - `Motorcycle Half` ($1482\times 1000, D=128$)：**`6.62 ms`**（約 150 FPS）、VRAM **`396 MB`**（較 `V1a` 省 **73%**）；較單核 CPU `V0`（3,647.7 ms）快 **551×**，較 8 核 AVX-512 `V4`（552.2 ms）快 **83×**。
  - `Motorcycle Full` ($2964\times 2000, D=256$)：**`46.44 ms`**、VRAM **`2.96 GB`**（較 `V1a` 省 **74%**，快 **2.64×**）。
- **Nsight Compute (`ncu`) 關鍵發現**：
  - `V3c`（4-pass 合併 + `grid.sync()`）雖將 DRAM 流量大砍 **62%**（`7.30 → 2.77 GB`）、L2 命中率推升至 **89.2%**，但 170-SM 上的全局同步使 **Barrier Stall 暴增至 43.8%**，反而慢於無跨 block 同步的 `V1c`。
  - 開源標竿 `libSGM`（Half `2.61 ms` / Full `18.83 ms`）同樣不做 4-pass 合併，而是利用 **8 條並行 CUDA streams + 唯寫 1-byte `L_r`** 將每格總流量從 32 B 砍半至 16 B。

## 編譯與執行（Linux + CUDA）

```bash
make all gpu -j8
make test
```

> 註：原始 Middlebury 影像資料集（`data/`）與編譯產物（`build/`）已透過 `.gitignore` 排除。如需與 `libSGM` 對照，請先編譯 [fixstars/libSGM](https://github.com/fixstars/libSGM) 並使用 `make libsgm`。

## 編譯 LaTeX 報告

```bash
cd latex_report
xelatex main.tex
xelatex main.tex
```
（或直接將整個 `latex_report/` 壓縮為 `.zip` 上傳至 Overleaf，並於 **Menu → Compiler** 切換為 **XeLaTeX**。）
