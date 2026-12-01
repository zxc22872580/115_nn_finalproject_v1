# 能登半島地震人流分析：利用類神經網路對人流狀況進行分類判別

資料：HuMob 2026 OD 資料集（`humob2026-dataset.tsv`，預設路徑寫在 `noto_analysis.py` 的 `DEFAULT_SRC`）

報告：`人流分類_視覺化觀察與特徵選擇.docx`（第一階段特徵選擇、第二階段第一輪模型、第三階段第二輪模型）

> **本儲存庫不包含資料**：原始資料集與 `data/`（由資料集衍生的快取與特徵表）都沒有上傳。
> 取得 `humob2026-dataset.tsv` 後，執行 ① 和 ② 時用 `--data 檔案路徑` 指定位置
> （或修改 `noto_analysis.py` 的 `DEFAULT_SRC`），程式會自動在 `data/` 重新產生所需檔案。
> `results/` 與 `figures/` 已附上本次執行的結果，不重跑也能直接查看。

## 資料夾結構

```
noto_analysis.py        ① 人流分析：資料彙總與地震前後的人流變化（圖 fig0–fig7）
noto_features.py        ② 第一階段：萃取候選特徵、視覺化比較（圖 feat1–feat10）
noto_model_round1.py    ③ 第二階段：第一輪 DNN 模型與缺點探討（圖 r1–r9）
noto_model_round2.py    ④ 第三階段：第二輪模型（多天輸入）與參數實驗（圖 s1–s9）
README.md               本說明

data/                   快取與特徵表（程式自動產生）
    aggregates.npz        ① 的每日彙總
    features.npz          ② 從原始 OD 萃取的每格每日數值
    features_table.csv    ② 的特徵表（每列一個「網格 × 日」樣本），③④ 的輸入
results/                各階段的數值結果
    summary_periods.csv   ① 各時期的分區指數
    round1_metrics.csv    ③ 成績摘要
    round1_predictions.csv③ 每筆樣本的預測（交叉驗證）
    round2_experiments.csv④ 所有參數實驗的逐折成績
    round2_curves.csv     ④ 學習曲線
    round2_lag_importance.csv ④ 各天的重要度
    round2_predictions.csv④ 最終模型每筆樣本的預測
figures/                圖檔（執行時加 --save 才會存）
    analysis/  features/  round1/  round2/
```

## 執行方式

**在 VS Code**：開啟任一支程式，按右上角 ▶「Run Python File」。圖表會以互動視窗顯示（可縮放、平移），關閉所有視窗後程式結束。

**在終端機**：

```powershell
python noto_analysis.py --save
python noto_features.py --save
python noto_model_round1.py --save
python noto_model_round2.py --save
```

| 選項 | 適用 | 作用 |
|---|---|---|
| `--save` | 全部 | 同時把圖存到 `figures/` |
| `--rebuild` | ①② | 忽略快取，重新解析原始資料 |
| `--rerun` | ④ | 重新訓練所有實驗（否則沿用 `results/` 的結果，數秒出圖） |
| `--data 路徑` | ①② | 指定原始資料檔 |

**執行順序**：① → ② → ③ → ④。後面的程式會用到前面的結果：
- ③ 找不到 `data/features_table.csv` 時會自動先產生。
- ④ 需要 ③ 產生的 `results/round1_predictions.csv`，用來和第一輪比較。

四支程式要放在同一個資料夾；檔案的讀寫位置都以程式所在的資料夾為準，所以從哪裡執行都可以。

## 所需套件

```powershell
pip install numpy pandas matplotlib scikit-learn torch
```

`torch`（PyTorch）只有 ④ 需要。

## 執行時間（參考）

| 程式 | 第一次 | 之後 |
|---|---|---|
| ① | 約 4 分鐘（解析原始資料） | 數秒 |
| ② | 約 4 分鐘（萃取特徵）＋ 約 1 分鐘（MLP 測試） | 約 1.5 分鐘 |
| ③ | 約 2 分鐘 | 約 2 分鐘 |
| ④ | 約 7 分鐘（`--rerun`） | 數秒（讀取已存結果） |

## 各程式的重點

- **①** 把每天的 OD 矩陣彙總成各網格、各分區的活動量，比較地震前後的變化。網格 `69_99`（海上、占全部紀錄約 15%）視為異常格排除。
- **②** 每個「網格 × 日」計算 17 個候選特徵，比較它們區分各時期的能力；`region_share`（分區比重指數）會洩漏日期，不放入模型。
- **③** scikit-learn 的 DNN（MLPClassifier），輸入為當天 14 個特徵。兩個任務：A 震前／震後、B 五個時期。以網格為單位做 5 折交叉驗證。
- **④** 只修正輸入：改為過去 N 天的 10 個人流特徵、移除日曆特徵；缺資料日以「較近一天」補值（不加缺值旗標，避免洩漏日期）。PyTorch DNN，架構與訓練方式與 ③ 相同。實驗輸入天數、層數、神經元數量、激活函數。
