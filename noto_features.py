"""利用類神經網路對人流狀況進行分類判別 —— 視覺化觀察階段：候選特徵的萃取與比較。

在 VS Code 執行：開啟本檔，按右上角 ▶「Run Python File」，圖會以互動視窗顯示。
    python noto_features.py --save      # 同時存成 PNG
    python noto_features.py --rebuild   # 重新從原始資料萃取特徵（否則沿用 features.npz 快取）

分類單位：「網格 × 日」（cell-day），範圍為能登半島（奧能登＋中能登）震前日均量 > 5 的網格。
分類標籤（時期）：
    0 平常        2023-11-01 ~ 12-28
    1 年末返鄉    2023-12-29 ~ 2024-01-01
    2 震後急性期  2024-01-02 ~ 01-14
    3 震後避難期  2024-01-15 ~ 01-31
    4 恢復期      2024-04-01 ~ 10-31
輸出：特徵表 features_table.csv（每列一個 cell-day，可直接拿去訓練類神經網路）＋ 6 張圖。
"""
import argparse
import ast
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 與 noto_analysis.py 放在同一資料夾
from noto_analysis import HERE, DATA_DIR, folders, DEFAULT_SRC, NY, NX, ANOM, EPI, region, C, TXT2

warnings.simplefilter("ignore", RuntimeWarning)

PHASES = [("平常", "2023-11-01", "2023-12-28"), ("年末返鄉", "2023-12-29", "2024-01-01"),
          ("震後急性期", "2024-01-02", "2024-01-14"), ("震後避難期", "2024-01-15", "2024-01-31"),
          ("恢復期", "2024-04-01", "2024-10-31")]
PC = ["#2a78d6", "#eda100", "#e34948", "#6250d6", "#1baf7a"]   # 每個時期固定顏色
HOLIDAYS = pd.to_datetime([
    "2023-11-03", "2023-11-23", "2023-12-29", "2023-12-30", "2023-12-31", "2024-01-01", "2024-01-02",
    "2024-01-03", "2024-01-08", "2024-04-29", "2024-05-03", "2024-05-04", "2024-05-05", "2024-05-06",
    "2024-07-15", "2024-08-11", "2024-08-12", "2024-08-13", "2024-08-14", "2024-08-15", "2024-08-16",
    "2024-09-16", "2024-09-22", "2024-09-23", "2024-10-14"])

# 特徵定義：(欄位名, 中文說明)
FEATS = [
    ("log_out",     "活動量 log(1+出發量)"),
    ("ratio_base",  "相對震前同星期 log2 比值"),
    ("ratio_7d",    "比值的 7 日平均（時間平滑）"),
    ("vanished",    "網格消失（當日 0 紀錄）"),
    ("has_move",    "有跨格移動紀錄"),
    ("stay_ratio",  "原地停留比例"),
    ("out_deg",     "出發目的地網格數"),
    ("in_deg",      "抵達來源網格數"),
    ("net_flow",    "淨流入率（非停留）"),
    ("trip_km",     "平均移動距離 km"),
    ("dest_entropy","目的地分布熵"),
    ("nbr_ratio",   "鄰近 3×3 平均比值"),
    ("d7_change",   "與 7 天前的變化（log）"),
    ("roll_std7",   "7 日波動度（std）"),
    ("region_share","分區比重指數（日層級）"),
]


# ====================== 1. 從原始 OD 萃取每格每日的量 ======================
def extract(src, cache):
    raw = {k: [] for k in ["out", "inn", "stay", "outdeg", "indeg", "km", "ent", "out_ns", "in_ns"]}
    dates, valid = [], []
    with open(src) as f:
        for line in f:
            d, payload = line.rstrip("\n").split("\t", 1)
            dates.append(d)
            a = {k: np.zeros((NY, NX), np.float32) for k in raw}
            if payload.strip() == "NA":
                valid.append(False)
                for k in a: a[k][:] = np.nan
            else:
                valid.append(True)
                for org, dests in ast.literal_eval(payload).items():
                    oy, ox = map(int, org.split("_")); oy -= 1; ox -= 1
                    tot = sum(dests.values())
                    a["out"][oy, ox] = tot
                    ns = []  # 非停留的 (量, 距離)
                    for dst, v in dests.items():
                        dy, dx = map(int, dst.split("_")); dy -= 1; dx -= 1
                        a["inn"][dy, dx] += v
                        if (dy, dx) == (oy, ox):
                            a["stay"][oy, ox] = v
                        else:
                            a["indeg"][dy, dx] += 1
                            a["in_ns"][dy, dx] += v
                            ns.append((v, 2.0 * np.hypot(oy - dy, ox - dx)))
                    if ns:
                        w = np.array([x[0] for x in ns]); dk = np.array([x[1] for x in ns])
                        a["outdeg"][oy, ox] = len(ns)
                        a["out_ns"][oy, ox] = w.sum()
                        a["km"][oy, ox] = (w * dk).sum() / w.sum()
                        p = w / w.sum()
                        a["ent"][oy, ox] = -(p * np.log2(p)).sum()
                    else:
                        a["km"][oy, ox] = np.nan
            for k in raw: raw[k].append(a[k])
            print(d, end=" ", flush=True)
    np.savez_compressed(cache, dates=np.array(dates), valid=np.array(valid),
                        **{k: np.array(v) for k, v in raw.items()})
    print(f"\n已儲存 {cache}")


# ====================== 2. 組成 cell-day 特徵表 ======================
def build_table(cache):
    z = np.load(cache)
    raw_dates = pd.to_datetime(z["dates"])
    dates = pd.date_range(raw_dates.min(), raw_dates.max(), freq="D")
    pos = dates.get_indexer(raw_dates)
    valid = np.zeros(len(dates), bool); valid[pos] = z["valid"]

    def full(k):
        f = np.full((len(dates), NY, NX), np.nan, np.float32); f[pos] = z[k]; return f

    out, inn, stay = full("out"), full("inn"), full("stay")
    outdeg, indeg, km, ent = full("outdeg"), full("indeg"), full("km"), full("ent")
    out_ns, in_ns = full("out_ns"), full("in_ns")
    out[:, ANOM[0], ANOM[1]] = np.nan

    reg = np.array([[region(y, x) for x in range(1, NX + 1)] for y in range(1, NY + 1)])
    reg[ANOM] = 5
    yy, xx = np.mgrid[1:NY + 1, 1:NX + 1]
    dist_epi = 2 * np.hypot(yy - EPI[0], xx - EPI[1])
    dow = dates.dayofweek.values

    # 震前基準：2023 年 11 月「同星期幾」的平均
    nov = (dates < "2023-12-01") & valid
    base_dow = np.stack([np.nanmean(out[nov & (dow == d)], axis=0) for d in range(7)])
    base_mean = np.nanmean(out[nov], axis=0)
    cells = ((reg == 0) | (reg == 1)) & (base_mean > 5)

    log_out = np.log1p(out)
    ratio = np.log2((out + 1) / (base_dow[dow] + 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        stay_ratio = stay / out
        net = (in_ns - out_ns) / (in_ns + out_ns)
    # 鄰近 3×3 平均比值（空間脈絡）
    pad = np.pad(ratio, ((0, 0), (1, 1), (1, 1)), constant_values=np.nan)
    nbr = np.nanmean(np.stack([pad[:, 1 + dy:NY + 1 + dy, 1 + dx:NX + 1 + dx]
                               for dy in (-1, 0, 1) for dx in (-1, 0, 1)]), axis=0)
    ratio7 = pd.DataFrame(ratio.reshape(len(dates), -1)).rolling(7, min_periods=4).mean().values.reshape(ratio.shape)
    d7 = np.full_like(log_out, np.nan); d7[7:] = log_out[7:] - log_out[:-7]
    flat = pd.DataFrame(log_out.reshape(len(dates), -1))
    rstd = flat.rolling(7, min_periods=4).std().values.reshape(log_out.shape)
    # 所屬分區占全區比重指數
    regsum = np.stack([np.nansum(out[:, reg == r], axis=1) for r in range(5)], 1)
    share = regsum / regsum.sum(1, keepdims=True)
    share_idx = share / np.nanmean(share[nov], 0) * 100
    reg_share = share_idx[:, np.clip(reg, 0, 4)]

    phase = np.full(len(dates), -1)
    for k, (_, a, b) in enumerate(PHASES):
        phase[(dates >= a) & (dates <= b)] = k

    ti, = np.nonzero(valid & (phase >= 0))
    cy, cx = np.nonzero(cells)
    T, N = len(ti), len(cy)
    g = lambda arr: arr[ti][:, cy, cx].ravel()
    df = pd.DataFrame({
        "date": np.repeat(dates[ti], N), "cell": np.tile([f"{y + 1}_{x + 1}" for y, x in zip(cy, cx)], T),
        "region": np.tile(reg[cy, cx], T), "dist_epi_km": np.tile(dist_epi[cy, cx], T),
        "dow": np.repeat(dow[ti], N), "holiday": np.repeat(dates[ti].isin(HOLIDAYS), N).astype(int),
        "log_out": g(log_out), "ratio_base": g(ratio), "ratio_7d": g(ratio7),
        "vanished": g((out == 0).astype(np.float32)), "has_move": g((outdeg > 0).astype(np.float32)), "stay_ratio": g(stay_ratio),
        "out_deg": g(outdeg), "in_deg": g(indeg), "net_flow": g(net), "trip_km": g(km),
        "dest_entropy": g(ent), "nbr_ratio": g(nbr), "d7_change": g(d7), "roll_std7": g(rstd),
        "region_share": g(reg_share), "phase": np.repeat(phase[ti], N),
    })
    return df, dates


# ====================== 3. 視覺化 ======================
def shade(ax):
    for k, (_, a, b) in enumerate(PHASES[1:4], start=1):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1), color=PC[k], alpha=0.12, lw=0)
    ax.axvspan(pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-31"), color="#f0efec", lw=0)


def make_plots(df, dates, outdir, save_figs):
    def done(fig, name, **kw):
        fig.canvas.manager.set_window_title(name.removesuffix(".png"))
        if save_figs:
            fig.savefig(os.path.join(outdir, name), dpi=150, **kw)

    oku = df[df.region == 0]
    names = dict(FEATS)
    cols = [k for k, _ in FEATS]

    # ---- F1：各特徵的時間序列（奧能登 vs 中能登，網格中位數） ----
    fig, axes = plt.subplots(5, 3, figsize=(15, 13.5), sharex=True)
    med = df.groupby(["date", "region"])[cols].mean().unstack("region")
    full_idx = pd.date_range(dates.min(), dates.max(), freq="D")
    for ax, c in zip(axes.ravel(), cols):
        shade(ax)
        for r, lab in [(0, "奧能登"), (1, "中能登")]:
            s = med[(c, r)].reindex(full_idx)
            ax.plot(s.index, s.rolling(3, center=True, min_periods=1).mean(), color=C[r], lw=1.5, label=lab)
        ax.set_title(names[c], loc="left", fontweight="bold", fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("候選特徵的時間變化（網格平均，3 日平均；色帶：黃＝年末返鄉、紅＝急性期、紫＝避難期）",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "feat1_timeseries.png")

    # ---- F2：各時期的分布（奧能登網格）：連續特徵用箱型圖，稀疏特徵用平均值長條 ----
    box_cols = ["ratio_base", "ratio_7d", "nbr_ratio", "roll_std7"]
    bar_cols = ["has_move", "vanished", "out_deg", "stay_ratio"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    plabels = [p[0] for p in PHASES]
    for ax, c in zip(axes[0], box_cols):
        data = [oku.loc[oku.phase == k, c].dropna().values for k in range(5)]
        lo, hi = np.nanpercentile(np.concatenate(data), [1, 99])
        bp = ax.boxplot([np.clip(d, lo, hi) for d in data], widths=0.6, showfliers=False, patch_artist=True,
                        medianprops=dict(color="#0b0b0b", lw=1.5))
        for patch, col in zip(bp["boxes"], PC):
            patch.set_facecolor(col); patch.set_alpha(0.75); patch.set_edgecolor("white")
        ax.set_xticks(range(1, 6), plabels, rotation=30, fontsize=8)
        ax.set_title(names[c], loc="left", fontweight="bold", fontsize=10)
    for ax, c in zip(axes[1], bar_cols):
        m = oku.groupby("phase")[c].mean()
        scale = 100 if c in ("has_move", "vanished") else 1
        ax.bar(range(5), m.values * scale, color=PC, width=0.65)
        for i, v in enumerate(m.values * scale):
            ax.text(i, v, f"{v:.1f}" if scale == 100 else f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=TXT2)
        if c == "stay_ratio":
            ax.set_ylim(m.min() - 0.01, 1.0)
        ax.set_xticks(range(5), plabels, rotation=30, fontsize=8); ax.grid(axis="x", visible=False)
        ax.set_title(names[c] + ("（%）" if scale == 100 else "（平均）"), loc="left", fontweight="bold", fontsize=10)
    fig.suptitle("奧能登網格：各時期的特徵分布（上：箱型圖；下：稀疏特徵的平均值）", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "feat2_phase_boxplots.png")

    # ---- F3：單一特徵的分辨力（AUC） ----
    pairs = [(2, "平常 vs 急性期"), (3, "平常 vs 避難期"), (4, "平常 vs 恢復期")]
    rows = []
    for c in cols:
        r = {"feature": c}
        for k, lab in pairs:
            sub = oku[oku.phase.isin([0, k])][[c, "phase"]].dropna()
            auc = roc_auc_score(sub.phase == k, sub[c])
            r[lab] = abs(auc - 0.5) * 2   # 0 = 無分辨力，1 = 完全分開（方向不拘）
        rows.append(r)
    sep = pd.DataFrame(rows).set_index("feature")
    sep = sep.sort_values("平常 vs 避難期")
    fig, ax = plt.subplots(figsize=(10, 8))
    yv = np.arange(len(sep)); h = 0.26
    for i, (k, lab) in enumerate(pairs):
        ax.barh(yv + (i - 1) * h, sep[lab], height=h - 0.03, color=PC[k], label=lab)
    ax.set_yticks(yv, [names[c] for c in sep.index])
    ax.set_xlabel("分辨力 = |AUC − 0.5| × 2（0 無法分辨，1 完全分開）")
    ax.set_title("單一特徵區分「平常」與震後各時期的能力（奧能登網格）", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); done(fig, "feat3_separability.png")

    # ---- F4：特徵相關矩陣（找出重複資訊） ----
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    div = LinearSegmentedColormap.from_list("d", ["#b8322f", "#f0efec", "#1c5cab"])
    im = ax.imshow(corr.values, cmap=div, vmin=-1, vmax=1)
    lbl = [names[c] for c in cols]
    ax.set_xticks(range(len(cols)), lbl, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), lbl, fontsize=8); ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.values[i, j]) > 0.6 else "#0b0b0b")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman 相關係數")
    ax.set_title("特徵之間的相關（|r| 高 ＝ 資訊重複，可擇一）", loc="left", fontweight="bold")
    fig.tight_layout(); done(fig, "feat4_correlation.png")

    # ---- F5：PCA 投影（特徵組合後是否可分） ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    X = oku[cols].fillna(oku[cols].median())
    Z = StandardScaler().fit_transform(X)
    pca = PCA(2).fit(Z); P = pca.transform(Z)
    rng = np.random.default_rng(0)
    for k, lab in [(0, "平常"), (3, "震後避難期"), (4, "恢復期")]:
        m = np.nonzero(oku.phase.values == k)[0]
        m = rng.choice(m, min(2500, len(m)), replace=False)
        axes[0].scatter(P[m, 0], P[m, 1], s=8, alpha=0.35, color=PC[k], label=lab, edgecolors="none")
    axes[0].set_title(f"網格×日 樣本的 PCA（解釋變異 {pca.explained_variance_ratio_.sum():.0%}）",
                      loc="left", fontweight="bold")
    axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2"); axes[0].legend(frameon=False, markerscale=3)
    # 右：奧能登「每日」彙總（取網格中位數），看整體狀態的軌跡
    day = oku.groupby("date")[cols + ["phase"]].median()
    Zd = StandardScaler().fit_transform(day[cols].fillna(day[cols].median()))
    pd2 = PCA(2).fit(Zd); Pd = pd2.transform(Zd)
    markers = ["o", "s", "^", "D", "v"]
    for k, (lab, _, _) in enumerate(PHASES):
        m = day.phase.values == k
        axes[1].scatter(Pd[m, 0], Pd[m, 1], s=40, color=PC[k], marker=markers[k], label=lab,
                        edgecolors="white", linewidths=0.8)
    j = (day.index >= "2023-12-25") & (day.index <= "2024-01-31")
    axes[1].plot(Pd[j, 0], Pd[j, 1], color="#8a8984", lw=0.8, zorder=0)
    axes[1].set_title(f"奧能登每日狀態的 PCA（解釋變異 {pd2.explained_variance_ratio_.sum():.0%}；灰線為 12/25→1/31 軌跡）",
                      loc="left", fontweight="bold", fontsize=10)
    axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2"); axes[1].legend(frameon=False)
    fig.tight_layout(); done(fig, "feat5_pca.png")

    # ---- F6：特徵在空間上的樣子（以 ratio_base 為例，震前 vs 避難期） ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    grid = lambda sub, c: sub.groupby("cell")[c].mean()
    for ax, (k, lab) in zip(axes, [(0, "平常"), (3, "震後避難期"), (4, "恢復期")]):
        g = grid(df[df.phase == k], "ratio_base")
        img = np.full((NY, NX), np.nan)
        for cell, v in g.items():
            y, x = map(int, cell.split("_")); img[y - 1, x - 1] = v
        im = ax.imshow(np.clip(img, -1.5, 1.5), origin="lower", cmap=div, vmin=-1.5, vmax=1.5,
                       extent=(0.5, NX + 0.5, 0.5, NY + 0.5))
        ax.plot(EPI[1], EPI[0], "*", color="#0b0b0b", ms=12, mec="white")
        ax.set_xlim(28, 76); ax.set_ylim(33, 70); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(f"{lab}：相對震前同星期 log2 比值", loc="left", fontweight="bold", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8, label="log2 比值（−1 ＝ 減半）")
    done(fig, "feat6_ratio_maps.png", bbox_inches="tight")

    return sep


# 建議特徵分組（第三節）
CORE = ["nbr_ratio", "ratio_7d", "ratio_base", "roll_std7", "log_out"]
SUPPORT = ["vanished", "has_move", "stay_ratio", "d7_change", "trip_km"]
CONTEXT = ["dist_epi_km", "dow", "holiday"]
EXCLUDE = ["net_flow", "dest_entropy", "region_share", "out_deg", "in_deg"]


def make_model_plots(df, sep, outdir, save_figs):
    """樣本數、特徵分組、MLP 初步測試（資料洩漏與驗證方式）的圖。"""
    def done(fig, name, **kw):
        fig.canvas.manager.set_window_title(name.removesuffix(".png"))
        if save_figs:
            fig.savefig(os.path.join(outdir, name), dpi=150, **kw)

    names = dict(FEATS)
    plabels = [p[0] for p in PHASES]

    # ---- F7：各類別樣本數（類別不平衡） ----
    cnt = df.groupby(["phase", "region"]).size().unstack("region").reindex(range(5))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(5); w = 0.38
    for i, (r, lab) in enumerate([(0, "奧能登"), (1, "中能登")]):
        ax.bar(x + (i - 0.5) * w, cnt[r], width=w - 0.03, color=C[r], label=lab)
    for k in range(5):
        tot = cnt.loc[k].sum()
        ax.text(k, cnt.loc[k].max() + cnt.values.max() * 0.03, f"合計 {tot:,}", ha="center", fontsize=9, color=TXT2)
    ax.set_xticks(x, plabels); ax.set_ylabel("樣本數（網格 × 日）"); ax.grid(axis="x", visible=False)
    ax.set_ylim(0, cnt.values.max() * 1.15)
    ax.set_title("各類別的樣本數：恢復期約為年末返鄉的 50 倍（類別不平衡）", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout(); done(fig, "feat7_class_counts.png")

    # ---- F8：建議特徵分組 ----
    grp = {**{c: ("核心特徵", C[0]) for c in CORE}, **{c: ("補充特徵", C[2]) for c in SUPPORT},
           **{c: ("不建議", "#b4b2a9") for c in EXCLUDE}}
    best = sep.max(axis=1)  # 對任一震後時期的最佳分辨力
    order = [c for c in CORE + SUPPORT + EXCLUDE if c in best.index]
    fig, ax = plt.subplots(figsize=(10, 7))
    yv = np.arange(len(order))[::-1]
    for yy_, c in zip(yv, order):
        g, col = grp[c]
        ax.barh(yy_, best[c], color=col, height=0.7)
        ax.text(best[c] + 0.01, yy_, f"{best[c]:.2f}", va="center", fontsize=8, color=TXT2)
    ax.set_yticks(yv, [f"{names[c]}（{c}）" for c in order], fontsize=9)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col, label=g) for g, col in
                       [("核心特徵", C[0]), ("補充特徵", C[2]), ("不建議", "#b4b2a9")]],
              frameon=False, loc="lower right")
    ax.set_xlabel("最佳分辨力（對急性期、避難期、恢復期三者取最大）"); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1.1)
    ax.set_title("建議特徵分組與分辨力（脈絡特徵：距震央距離、星期、假日，另行加入）", loc="left", fontweight="bold")
    fig.tight_layout(); done(fig, "feat8_feature_groups.png")

    # ---- MLP 初步測試 ----
    oku = df[df.region == 0]
    d = pd.concat([g.sample(min(len(g), 3000), random_state=0) for _, g in oku.groupby("phase")])
    y = d["phase"].values
    cell_feats = CORE + SUPPORT + ["out_deg"] + CONTEXT

    def run(cols, cv, groups=None):
        X = d[cols].fillna(d[cols].median()).values
        m = make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=300, early_stopping=True, random_state=0))
        p = cross_val_predict(m, X, y, cv=cv, groups=groups)
        return p, f1_score(y, p, average="macro")

    gkf = GroupKFold(5); groups = d["cell"].values
    p_cell, f_cell = run(cell_feats, gkf, groups)
    p_leak, f_leak = run(cell_feats + ["region_share"], gkf, groups)
    p_rand, f_rand = run(cell_feats, StratifiedKFold(5, shuffle=True, random_state=0))
    print(f"MLP macro-F1：網格特徵 {f_cell:.3f}｜＋region_share {f_leak:.3f}｜隨機切分 {f_rand:.3f}")

    # ---- F9：混淆矩陣（有無 region_share） ----
    seq = LinearSegmentedColormap.from_list("s", ["#fcfcfb", "#86b6ef", "#1c5cab", "#0d366b"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"wspace": 0.3})
    for ax, p, ttl in [(axes[0], p_cell, f"只用網格層級特徵（macro-F1 = {f_cell:.2f}）"),
                       (axes[1], p_leak, f"加入分區比重指數 region_share（macro-F1 = {f_leak:.2f}）")]:
        cm = confusion_matrix(y, p, labels=range(5), normalize="true") * 100
        im = ax.imshow(cm, cmap=seq, vmin=0, vmax=100)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j] > 55 else "#0b0b0b")
        ax.set_xticks(range(5), plabels, rotation=30, fontsize=9); ax.set_yticks(range(5), plabels, fontsize=9)
        ax.set_xlabel("模型預測"); ax.grid(False)
        if ax is axes[0]:
            ax.set_ylabel("實際類別")
        ax.set_title(ttl, loc="left", fontweight="bold", fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.8, label="各實際類別被預測為各類的比例（%）")
    fig.suptitle("MLP 初步測試的混淆矩陣（奧能登網格，以網格為單位 5 折交叉驗證）", x=0.01, ha="left", fontweight="bold")
    done(fig, "feat9_confusion.png", bbox_inches="tight")

    # ---- F10：資料洩漏與驗證方式的影響 ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels = ["網格層級特徵\n以網格切分（建議）", "網格層級特徵\n隨機切分", "＋region_share\n以網格切分"]
    vals = [f_cell, f_rand, f_leak]
    cols_ = [C[0], "#b4b2a9", C[1]]
    ax.bar(range(3), vals, color=cols_, width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=11, color="#0b0b0b")
    ax.set_xticks(range(3), labels, fontsize=9); ax.set_ylim(0, 1); ax.set_ylabel("macro-F1")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"同一個 MLP 在不同設定下的成績：洩漏特徵讓成績大幅虛高（+{f_leak - f_cell:.2f}），隨機切分僅略高（+{f_rand - f_cell:.2f}）", loc="left", fontweight="bold")
    fig.tight_layout(); done(fig, "feat10_leakage_validation.png")


def main():
    ap = argparse.ArgumentParser(description="人流狀態分類：候選特徵視覺化")
    ap.add_argument("--data", default=DEFAULT_SRC)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--save", action="store_true", help="同時存成 PNG")
    args, _ = ap.parse_known_args()
    data, res, fig = folders("features")
    cache = os.path.join(data, "features.npz")
    if args.rebuild or not os.path.exists(cache):
        extract(args.data, cache)
    df, dates = build_table(cache)
    df.to_csv(os.path.join(data, "features_table.csv"), index=False)
    print(f"特徵表：{len(df):,} 列（{df.cell.nunique()} 網格 × {df.date.nunique()} 天），各時期樣本數：")
    print(df.phase.map(lambda k: PHASES[k][0]).value_counts().to_string())
    sep = make_plots(df, dates, fig, args.save)
    make_model_plots(df, sep, fig, args.save)
    print("\n單一特徵分辨力（奧能登）：\n", sep.round(2).sort_values("平常 vs 避難期", ascending=False).to_string())
    plt.show()


if __name__ == "__main__":
    main()
