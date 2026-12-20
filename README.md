# NTHU Parallel Programming Final Project — SGM Stereo Matching on GPU (Unified V + W Series)

國立清華大學平行程式設計（周志遠教授）期末專題：零外部相依之 **Semi-Global Matching (SGM)** 雙眼立體視覺平行化實作、微架構瓶頸剖析與跨廠牌移植（**NVIDIA RTX 5090 CUDA + AMD Radeon AI PRO R9700 HIP + EPYC 9654 AVX-512**）。

本倉庫已將組員兩條互補研究分支（**V 系列** 與 **W 系列**）完整整合至 `main` 分支，並提供**一鍵實機 Demo 腳本**與**離線互動視覺化 Demo 網頁**。

---

## 快速瀏覽
- **互動式視覺化 Demo（本機瀏覽器直接打開）**：[`demo/index.html`](demo/index.html)（含原圖 ↔ 3D 深度圖拉桿對比、V+W 演進圖、ncu 瓶頸圖與 Live Demo 速查）
- **V 分支報告（Tim，9 頁故事式 LaTeX PDF）**：[`latex_report/main.pdf`](latex_report/main.pdf)（原始碼：[`latex_report/main.tex`](latex_report/main.tex)）
- **W 分支報告（Chiu，12 頁完整實驗報告 PDF）**：[`reports/W_branch_report.pdf`](reports/W_branch_report.pdf)
- **原始數據與剖析紀錄**：V 系列 CSV 在 [`results_tables/`](results_tables/)；W 系列與 AMD HIP 原始 log 在 [`logs/`](logs/)

---

## 兩條分支如何完美互補？

| 研究分支 | 核心設計方向 | 最高速度 (`Motorcycle Half` / `Full`) | 記憶體 (`Full`) | 核心發現 |
| :--- | :--- | :---: | :---: | :--- |
| **V 系列（Tim）**<br>`V0, V1a–c, V2a–c, V3/c, V4` | 2B `S` 累加（壓縮 + on-the-fly Census）、4-pass 合併走訪（Halo / `grid.sync()`）、CPU AVX-512 | `V1c`: **6.62 ms** / **46.44 ms**<br>*(vs. 單核 CPU `V0` 3,648 ms 快 **551×**)* | **2.96 GB** *(省 74%)* | 證明 4-pass 合併雖省 62% DRAM，但 170 SM 上 **Barrier Stall 43.8%** 得不償失；剖析出 `libSGM` 勝因在於 8 方向並行 + 唯寫 1B `L`。 |
| **W 系列（Chiu）**<br>`W0–W5v2, W9w` + **AMD HIP** | 1-warp 純暫存器（不用 shared memory）、8 方向各寫 1B `L`、單次啟動並行、`half2` + 16B 向量讀取、64-bit 原子 `S`、自動轉譯 AMD HIP | `W5v2`: **2.52 ms** / **18.65 ms**<br>*(追平 `libSGM` **0.99×**；小圖 `cones` 快 **2.44×**)* | **12.28 GB** *(8B/格)*<br>`W9w`: **3.18 GB** | 證實「拉高 Occupancy 反慢（W8）」、「減少讀取請求才有效（W5v2）」；換到 AMD R9700 上個別步驟效果甚至會反轉。 |
| **業界開源標竿**<br>`Fixstars libSGM` | 8 條 CUDA Streams + 唯寫 1B `L` | **2.57–2.61 ms** / **18.83 ms** | — | 作為同平台效能與品質對照基準。 |

> **100% 逐位元驗證（0 誤差）**：V 系列與 W 系列所有版本（含 NVIDIA 759 項與 AMD 736 項測試）皆與 CPU 黃金基準逐位元完全一致。

---

## 一鍵統合 Demo（在 `gpu4` 實機一次跑完 V + W + libSGM）

```bash
# 1. 取得最新整合版並申請互動式 RTX 5090 節點
cd ~/sgm-pp && git pull origin main
srun -p nvidia --gres=gpu:nvidia:1 --mem=16G -t 00:05:00 --pty bash
cd ~/sgm-pp

# 2. 一行跑完：自動編譯 + 0-diff 驗證 + CPU V0/V4 + GPU V1a~V3c + GPU W0~W5v2/W9w + libSGM
bash scripts/demo_all.sh
```

### 手動編譯指令
```bash
make all gpu w_gpu -j8   # 同時編譯 sgm_cpu, sgm_gpu (V), sgm_w (W), test_unit, png_to_u8
make test                # 執行單元測試
./build/sgm_w selftest   # 執行 W 系列內建自檢
```

---

## 專案結構

```text
pp_final/
├── README.md
├── Makefile                 # 統一編譯 V 系列 (sgm_cpu/sgm_gpu) 與 W 系列 (sgm_w)
├── demo/                    # 離線互動視覺化 Demo 網頁（瀏覽器開 demo/index.html）
├── scripts/demo_all.sh      # 一鍵統合實機 Live Demo 腳本
├── src/
│   ├── sgm_v0_cpu.cpp       # V0: CPU 單核黃金基準
│   ├── sgm_v1_gpu.cu        # V1a/V1b: GPU 8-pass + 1B/2B 壓縮
│   ├── sgm_v2_gpu.cu        # V2a/V2b: GPU 4-pass 合併 + 梯形 Halo 分塊
│   ├── sgm_v2c_gpu.cu       # V2c/V3c: Cooperative Launch (grid.sync + __ldcg)
│   ├── sgm_v3_gpu.cu        # V1c/V3: On-the-fly Census（不存 C 表）
│   ├── sgm_v4_cpu_simd.cpp  # V4: CPU OpenMP + AVX-512
│   ├── sgm.cu               # W0–W5v2, W9w: 1-warp 暫存器 + 唯寫 1B L + half2 + 向量讀取
│   └── bench_libsgm.cu      # Fixstars libSGM 對照基準
├── amd/                     # CUDA -> AMD HIP 自動轉譯工具 (port.py) 與 sgm_hip.cpp
├── tools/                   # png_to_u8 轉換工具、W 系列驗證/剖析腳本
├── latex_report/            # Tim 的 9 頁 LaTeX 報告 (main.pdf / main.tex / figures/)
├── reports/                 # Chiu 的 12 頁 W 分支報告 (W_branch_report.pdf)
├── results_tables/          # V 系列實測數據 CSV
└── logs/                    # W 系列與 AMD HIP 完整凍結測試與 ncu/nsys 紀錄
```
