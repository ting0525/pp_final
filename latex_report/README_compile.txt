# LaTeX 報告編譯說明

本資料夾為完全獨立（self-contained）的 LaTeX 報告專案，包含：
- `main.tex`：報告主檔（含 5 張 TikZ 向量示意圖、6 張數據表、9 張實驗圖表）
- `main.pdf`：已編譯完成之 PDF 成品
- `figures/`：所有引用的 9 張高解析度 PNG 圖表

## 方法一：本機編譯（Windows / MiKTeX / TeX Live）
請務必使用 **XeLaTeX**（因使用 `xeCJK` 處理繁體中文），連跑兩次以正確產生目錄與交叉引用：

```powershell
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

## 方法二：上傳至 Overleaf 線上編輯
1. 將整個 `latex_report/` 資料夾壓縮為 `.zip`。
2. 在 Overleaf 點選 **New Project -> Upload Project** 上傳壓縮檔。
3. 點選左上角 **Menu -> Compiler**，切換為 **XeLaTeX** 即可編譯（`main.tex` 已內建自動字型切換：Windows 使用微軟正黑體，Overleaf 自動使用 `Noto Sans CJK TC`）。
