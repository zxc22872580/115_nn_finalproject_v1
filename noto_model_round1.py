"""第二階段 第一輪模型：以 DNN（全連接類神經網路）辨識地震前後的人流狀態，並以視覺化探討缺點。

在 VS Code 執行：開啟本檔，按 ▶「Run Python File」，圖以互動視窗顯示（加 --save 另存 PNG）。
需先執行 noto_features.py 產生 features_table.csv。

兩個任務（同一組特徵、同一種模型）：
    任務 A：二元分類   震前（平常＋年末返鄉） vs 震後（急性期＋避難期＋恢復期）
    任務 B：五類分類   平常 / 年末返鄉 / 震後急性期 / 震後避難期 / 恢復期

模型：scikit-learn MLPClassifier（多層感知器，即 DNN），ReLU、Adam、L2 正則化。
選擇 DNN 的理由見報告；簡述：輸入是「單一網格單一天」的表格式特徵向量，時間（7 日平均、
7 日波動）與空間（3×3 鄰近）脈絡已在特徵工程中算好，DNN 是處理這種固定長度向量的標準模型，
也作為第一輪基準，用來判斷第二輪是否需要改用能直接讀取時間序列的 CNN / LSTM。

驗證：以「網格」為單位切分（同一網格不會同時出現在訓練與測試），避免相鄰日期資訊外洩。
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import (confusion_matrix, f1_score, log_loss, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noto_analysis import DATA_DIR, folders, C, TXT2, EPI, NY, NX  # noqa: E402  (同時套用中文字型與圖表樣式)
from noto_features import PHASES, PC, FEATS     # noqa: E402

warnings.simplefilter("ignore", ConvergenceWarning)
warnings.simplefilter("ignore", RuntimeWarning)

# ---------- 特徵（第一階段建議的核心＋補充＋脈絡特徵；排除會洩漏日期的 region_share） ----------
FEATURES = ["nbr_ratio", "ratio_7d", "ratio_base", "roll_std7", "log_out",          # 核心
            "vanished", "has_move", "stay_ratio", "d7_change", "trip_km",           # 補充
            "dist_epi_km", "dow_sin", "dow_cos", "holiday"]                         # 脈絡
FNAME = {**dict(FEATS), "dist_epi_km": "距震央距離", "dow_sin": "星期（sin）", "dow_cos": "星期（cos）",
         "holiday": "假日"}
P5 = [p[0] for p in PHASES]
P2 = ["震前", "震後"]
PC2 = [C[0], "#e34948"]
HIDDEN = (64, 32)            # 第一輪架構
SEED = 0
N_PER_CLASS = 6000           # 訓練時每類別抽樣數（類別平衡）


# ====================== 資料準備 ======================
def load(path):
    df = pd.read_csv(path, parse_dates=["date"])
    df["dow_sin"] = np.sin(2 * np.pi * df.dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df.dow / 7)
    df["trip_km"] = df.trip_km.fillna(0)          # 無跨格移動 → 0（has_move 另外標示）
    df["stay_ratio"] = df.stay_ratio.fillna(1)    # 網格消失 → 視為全部停留
    df["y5"] = df.phase.astype(int)
    df["y2"] = (df.phase >= 2).astype(int)        # 0 震前、1 震後
    return df


def balance(idx, y, n, rng):
    """每個類別抽 n 筆（不足則重複抽樣），回傳訓練用索引。"""
    out = []
    for k in np.unique(y[idx]):
        pool = idx[y[idx] == k]
        out.append(rng.choice(pool, n, replace=len(pool) < n))
    return rng.permutation(np.concatenate(out))


class Prep:
    """以訓練資料的中位數補缺值、標準化。"""
    def fit(self, X):
        self.med = np.nanmedian(X, axis=0)
        self.sc = StandardScaler().fit(np.where(np.isnan(X), self.med, X))
        return self

    def transform(self, X):
        return self.sc.transform(np.where(np.isnan(X), self.med, X))


def new_mlp(hidden=HIDDEN):
    return MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam", alpha=1e-4,
                         batch_size=256, learning_rate_init=1e-3, random_state=SEED)


# ====================== 訓練：手動 epoch 迴圈，記錄學習曲線 ======================
def train_with_curve(Xtr, ytr, Xva, yva, classes, max_epoch=150, patience=15):
    m = new_mlp()
    hist = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}
    best, best_state, wait = -1, None, 0
    for ep in range(max_epoch):
        m.partial_fit(Xtr, ytr, classes=classes)
        ptr, pva = m.predict_proba(Xtr), m.predict_proba(Xva)
        hist["train_loss"].append(log_loss(ytr, ptr, labels=classes))
        hist["val_loss"].append(log_loss(yva, pva, labels=classes))
        hist["train_f1"].append(f1_score(ytr, classes[ptr.argmax(1)], average="macro"))
        hist["val_f1"].append(f1_score(yva, classes[pva.argmax(1)], average="macro"))
        if hist["val_f1"][-1] > best:
            best, wait = hist["val_f1"][-1], 0
            best_state = ([w.copy() for w in m.coefs_], [b.copy() for b in m.intercepts_], ep)
        else:
            wait += 1
            if wait >= patience:
                break
    m.coefs_, m.intercepts_, best_ep = best_state
    return m, hist, best_ep


def run_split(df, ycol, rng):
    """以網格切分 70/15/15，訓練一個模型並回傳學習曲線與測試結果。"""
    y = df[ycol].values; X = df[FEATURES].values.astype(float); g = df.cell.values
    gss = GroupShuffleSplit(1, test_size=0.30, random_state=SEED)
    tr, rest = next(gss.split(X, y, g))
    gss2 = GroupShuffleSplit(1, test_size=0.50, random_state=SEED)
    va_r, te_r = next(gss2.split(X[rest], y[rest], g[rest]))
    va, te = rest[va_r], rest[te_r]
    n = N_PER_CLASS if ycol == "y5" else N_PER_CLASS * 2
    trb = balance(tr, y, n, rng)
    prep = Prep().fit(X[tr])
    classes = np.unique(y)
    m, hist, best_ep = train_with_curve(prep.transform(X[trb]), y[trb], prep.transform(X[va]), y[va], classes)
    return dict(model=m, prep=prep, hist=hist, best_ep=best_ep, te=te, X=X, y=y)


def run_oof(df, ycol, hidden=HIDDEN, folds=5, rng=None):
    """以網格為單位 5 折交叉驗證，回傳每筆樣本的 out-of-fold 預測機率與各折分數。"""
    y = df[ycol].values; X = df[FEATURES].values.astype(float); g = df.cell.values
    classes = np.unique(y)
    proba = np.zeros((len(y), len(classes))); scores = []
    n = N_PER_CLASS if ycol == "y5" else N_PER_CLASS * 2
    for tr, te in GroupKFold(folds).split(X, y, g):
        trb = balance(tr, y, n, rng)
        prep = Prep().fit(X[tr])
        m = new_mlp(hidden).set_params(early_stopping=True, validation_fraction=0.15, n_iter_no_change=10,
                                       max_iter=200)
        m.fit(prep.transform(X[trb]), y[trb])
        proba[te] = m.predict_proba(prep.transform(X[te]))
        scores.append(f1_score(y[te], proba[te].argmax(1), average="macro"))
    return proba, np.array(scores)


# ====================== 視覺化 ======================
SEQ = LinearSegmentedColormap.from_list("s", ["#fcfcfb", "#86b6ef", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("d", ["#b8322f", "#e98b85", "#f0efec", "#86b6ef", "#1c5cab"])


def shade(ax, dates_min, dates_max):
    for k, (_, a, b) in enumerate(PHASES[1:4], start=1):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1), color=PC[k], alpha=0.12, lw=0)
    ax.axvspan(pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-31"), color="#f0efec", lw=0)


def cm_plot(ax, y, p, labels, title):
    cm = confusion_matrix(y, p, labels=range(len(labels)), normalize="true") * 100
    im = ax.imshow(cm, cmap=SEQ, vmin=0, vmax=100)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > 55 else "#0b0b0b")
    ax.set_xticks(range(len(labels)), labels, rotation=30, fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_xlabel("模型預測"); ax.grid(False)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
    return im


def make_plots(df, sp5, sp2, oof5, oof2, arch, imp, outdir, save):
    def done(fig, name, **kw):
        fig.canvas.manager.set_window_title(name.removesuffix(".png"))
        if save:
            fig.savefig(os.path.join(outdir, name), dpi=150, **kw)

    y5, y2 = df.y5.values, df.y2.values
    p5, p2 = oof5.argmax(1), oof2.argmax(1)
    df = df.assign(p5=p5, p2=p2, ok5=(p5 == y5), ok2=(p2 == y2), conf5=oof5.max(1), prob_post=oof2[:, 1])

    # ---- R1：學習曲線（上：loss，下：macro-F1） ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), sharex="col")
    for j, (sp, ttl) in enumerate([(sp2, "任務 A 二元（震前／震後）"), (sp5, "任務 B 五類")]):
        h = sp["hist"]; ep = np.arange(1, len(h["train_loss"]) + 1)
        for i, (kt, kv, ylab) in enumerate([("train_loss", "val_loss", "log loss"),
                                            ("train_f1", "val_f1", "macro-F1")]):
            ax = axes[i, j]
            ax.plot(ep, h[kt], color=C[0], label="訓練")
            ax.plot(ep, h[kv], color=C[1], label="驗證（未見過的網格）")
            ax.axvline(sp["best_ep"] + 1, color="#8a8984", lw=0.8, ls="--")
            ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(ttl, loc="left", fontweight="bold")
                ax.text(sp["best_ep"] + 1, ax.get_ylim()[1], " 最佳 epoch", va="top", fontsize=8, color=TXT2)
            else:
                ax.set_xlabel("epoch")
                gap = h[kt][sp["best_ep"]] - h[kv][sp["best_ep"]]
                ax.text(0.98, 0.05, f"最佳 epoch 時 訓練−驗證 = {gap:.2f}", transform=ax.transAxes,
                        ha="right", fontsize=9, color=TXT2)
        axes[0, j].legend(frameon=False, fontsize=9)
    fig.suptitle("R1 學習曲線：訓練與驗證差距越大，代表越過度擬合", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "r1_learning_curves.png")

    # ---- R2：混淆矩陣 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 2.1], "wspace": 0.35})
    cm_plot(axes[0], y2, p2, P2, f"任務 A（macro-F1 = {f1_score(y2, p2, average='macro'):.2f}）")
    axes[0].set_ylabel("實際類別")
    im = cm_plot(axes[1], y5, p5, P5, f"任務 B（macro-F1 = {f1_score(y5, p5, average='macro'):.2f}）")
    fig.colorbar(im, ax=axes, shrink=0.75, label="各實際類別被預測為各類的比例（%）")
    fig.suptitle("R2 混淆矩陣（5 折交叉驗證、以網格切分）", x=0.01, ha="left", fontweight="bold")
    done(fig, "r2_confusion.png", bbox_inches="tight")

    # ---- R3：各類別 precision / recall / F1 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 2.2]})
    for ax, y, p, labels in [(axes[0], y2, p2, P2), (axes[1], y5, p5, P5)]:
        pr, rc, f, sup = precision_recall_fscore_support(y, p, labels=range(len(labels)), zero_division=0)
        x = np.arange(len(labels)); w = 0.26
        for i, (v, lab, col) in enumerate([(pr, "precision（預測為此類時的正確率）", C[0]),
                                           (rc, "recall（此類被找出的比例）", C[1]), (f, "F1", C[2])]):
            ax.bar(x + (i - 1) * w, v, width=w - 0.02, color=col, label=lab)
            for xi, vi in zip(x, v):
                ax.text(xi + (i - 1) * w, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=7, color=TXT2)
        ax.set_xticks(x, [f"{l}\n(n={s:,})" for l, s in zip(labels, sup)], fontsize=9)
        ax.set_ylim(0, 1.08); ax.grid(axis="x", visible=False)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
    axes[0].set_title("任務 A", loc="left", fontweight="bold"); axes[1].set_title("任務 B", loc="left", fontweight="bold")
    fig.suptitle("R3 各類別的 precision / recall / F1：哪些類別容易被漏掉或誤判", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "r3_per_class.png")

    # ---- R4：逐日正確率（時間上哪裡錯） ----
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    full = pd.date_range(df.date.min(), df.date.max(), freq="D")
    for ax, col, ttl in [(axes[0], "ok2", "任務 A 逐日正確率"), (axes[1], "ok5", "任務 B 逐日正確率")]:
        shade(ax, None, None)
        for r, lab in [(0, "奧能登"), (1, "中能登")]:
            s = df[df.region == r].groupby("date")[col].mean().reindex(full)
            ax.plot(s.index, s.values * 100, color=C[r], lw=1.3, label=lab)
        ax.set_ylim(0, 100); ax.set_ylabel("正確率 %")
        ax.set_title(ttl, loc="left", fontweight="bold")
    for d, t in [("2024-05-04", "黃金週"), ("2024-08-14", "盂蘭盆"), ("2024-09-22", "能登豪雨")]:
        for ax in axes:
            ax.axvline(pd.Timestamp(d), color="#8a8984", lw=0.7, ls=":")
        axes[0].text(pd.Timestamp(d), 3, t, fontsize=8, color=TXT2, ha="center")
    axes[0].legend(frameon=False, loc="lower left", ncol=2)
    fig.suptitle("R4 時間上的錯誤分布（色帶：黃＝年末返鄉、紅＝急性期、紫＝避難期）", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "r4_daily_accuracy.png")

    # ---- R5：空間上的錯誤分布 ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.3), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    post = df[df.y2 == 1]
    for ax, sub, col, ttl in [(axes[0], post, "ok2", "任務 A：震後樣本被判為「震後」的比例"),
                              (axes[1], df, "ok5", "任務 B：各網格的五類正確率")]:
        g = sub.groupby("cell")[col].mean()
        img = np.full((NY, NX), np.nan)
        for cell, v in g.items():
            yy, xx = map(int, cell.split("_")); img[yy - 1, xx - 1] = v * 100
        im = ax.imshow(img, origin="lower", cmap=SEQ, vmin=0, vmax=100, extent=(0.5, NX + 0.5, 0.5, NY + 0.5))
        ax.plot(EPI[1], EPI[0], "*", color="#e34948", ms=13, mec="white")
        ax.set_xlim(28, 76); ax.set_ylim(33, 70); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(ttl, loc="left", fontweight="bold", fontsize=10)
    fig.colorbar(im, ax=axes[:2], shrink=0.8, label="%")
    cellstat = df.groupby("cell").agg(dist=("dist_epi_km", "first"), a2=("ok2", "mean"), a5=("ok5", "mean"),
                                      size=("log_out", "mean"), region=("region", "first"))
    for r, lab in [(0, "奧能登"), (1, "中能登")]:
        s = cellstat[cellstat.region == r]
        axes[2].scatter(s.dist, s.a5 * 100, s=12 + 10 * s["size"], color=C[r], alpha=0.6, label=lab,
                        edgecolors="white", linewidths=0.5)
    axes[2].set_xlabel("距震央距離 (km)"); axes[2].set_ylabel("任務 B 正確率 %")
    axes[2].set_title("網格正確率 vs 距震央距離（點大小＝活動量）", loc="left", fontweight="bold", fontsize=10)
    axes[2].legend(frameon=False)
    fig.suptitle("R5 空間上的錯誤分布（★ 震央）", x=0.01, ha="left", fontweight="bold")
    done(fig, "r5_spatial_errors.png", bbox_inches="tight")

    # ---- R6：活動量與信心度 ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    df["size_bin"] = pd.qcut(df.log_out, 5, labels=["最小 20%", "20–40%", "40–60%", "60–80%", "最大 20%"])
    acc = df.groupby("size_bin", observed=True)[["ok2", "ok5"]].mean() * 100
    x = np.arange(5); w = 0.38
    axes[0].bar(x - w / 2, acc.ok2, width=w - 0.03, color=C[0], label="任務 A")
    axes[0].bar(x + w / 2, acc.ok5, width=w - 0.03, color=C[1], label="任務 B")
    axes[0].set_xticks(x, acc.index, fontsize=9); axes[0].set_ylim(0, 100); axes[0].set_ylabel("正確率 %")
    axes[0].set_title("依網格活動量分組的正確率", loc="left", fontweight="bold", fontsize=10)
    axes[0].legend(frameon=False); axes[0].grid(axis="x", visible=False)
    bins = np.linspace(0.2, 1, 33)
    axes[1].hist(df.conf5[df.ok5], bins=bins, color=C[2], alpha=0.75, label="判對")
    axes[1].hist(df.conf5[~df.ok5], bins=bins, color="#e34948", alpha=0.6, label="判錯")
    axes[1].set_xlabel("模型最高類別機率（信心度）"); axes[1].set_ylabel("樣本數")
    axes[1].set_title("任務 B：判對與判錯樣本的信心度", loc="left", fontweight="bold", fontsize=10)
    axes[1].legend(frameon=False)
    # 校準：預測機率 vs 實際比例（任務 A）
    pb = pd.cut(df.prob_post, np.linspace(0, 1, 11))
    cal = df.groupby(pb, observed=True).agg(pred=("prob_post", "mean"), real=("y2", "mean"), n=("y2", "size"))
    axes[2].plot([0, 1], [0, 1], color="#8a8984", lw=0.8, ls="--")
    axes[2].plot(cal.pred, cal.real, marker="o", ms=7, color=C[0])
    axes[2].set_xlabel("模型預測「震後」的機率"); axes[2].set_ylabel("實際為震後的比例")
    axes[2].set_title(f"任務 A 機率校準（AUC = {roc_auc_score(df.y2, df.prob_post):.2f}）",
                      loc="left", fontweight="bold", fontsize=10)
    fig.suptitle("R6 活動量、信心度與機率校準", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "r6_size_confidence.png")

    # ---- R7：特徵重要度（置換重要度） ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, (k, ttl) in zip(axes, [("A", "任務 A"), ("B", "任務 B")]):
        s = imp[k].sort_values()
        cols_ = [C[0] if f in FEATURES[:5] else C[2] if f in FEATURES[5:10] else "#b4b2a9" for f in s.index]
        ax.barh(range(len(s)), s.values, color=cols_)
        ax.set_yticks(range(len(s)), [FNAME[f] for f in s.index], fontsize=9)
        ax.set_xlabel("打亂該特徵後 macro-F1 下降量"); ax.grid(axis="y", visible=False)
        ax.set_title(ttl, loc="left", fontweight="bold")
    axes[1].legend(handles=[Patch(color=C[0], label="核心"), Patch(color=C[2], label="補充"),
                            Patch(color="#b4b2a9", label="脈絡")], frameon=False, loc="lower right")
    fig.suptitle("R7 模型實際依賴哪些特徵（置換重要度，測試網格）", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "r7_feature_importance.png")

    # ---- R8：隱藏層表示的 PCA ----
    m, prep = sp5["model"], sp5["prep"]
    te = sp5["te"]; rng = np.random.default_rng(SEED)
    te = rng.choice(te, min(6000, len(te)), replace=False)
    h = prep.transform(sp5["X"][te])
    for W, b in zip(m.coefs_[:-1], m.intercepts_[:-1]):
        h = np.maximum(h @ W + b, 0)
    P = PCA(2).fit_transform(h)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    markers = ["o", "s", "^", "D", "v"]
    for k in range(5):
        mk = sp5["y"][te] == k
        ax.scatter(P[mk, 0], P[mk, 1], s=10, alpha=0.45, color=PC[k], marker=markers[k], label=P5[k],
                   edgecolors="none")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(frameon=False, markerscale=2)
    ax.set_title("R8 任務 B 最後一層隱藏層的 PCA（測試網格）：類別重疊之處即模型難以分辨之處",
                 loc="left", fontweight="bold", fontsize=11)
    fig.tight_layout(); done(fig, "r8_hidden_pca.png")

    # ---- R9：架構比較 ----
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = list(arch.keys())
    bp = ax.boxplot([arch[n] for n in names], widths=0.5, patch_artist=True, medianprops=dict(color="#0b0b0b"))
    for patch, col in zip(bp["boxes"], [C[2], C[0], C[1]]):
        patch.set_facecolor(col); patch.set_alpha(0.75); patch.set_edgecolor("white")
    for i, n in enumerate(names, start=1):
        ax.text(i, arch[n].max() + 0.005, f"平均 {arch[n].mean():.3f}", ha="center", fontsize=9, color=TXT2)
    ax.set_xticks(range(1, len(names) + 1), names); ax.set_ylabel("任務 B macro-F1（5 折）")
    lo_, hi_ = arch[names[0]].mean(), arch[names[-1]].mean()
    ax.set_title(f"R9 不同 DNN 架構的表現：加深網路只小幅改善（{lo_:.2f} → {hi_:.2f}）", loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); done(fig, "r9_architecture.png")
    return df


def main():
    ap = argparse.ArgumentParser(description="第一輪 DNN 模型")
    ap.add_argument("--features", default=os.path.join(DATA_DIR, "features_table.csv"))
    ap.add_argument("--save", action="store_true")
    args, _ = ap.parse_known_args()
    data, resdir, figdir = folders("round1")
    t0 = time.time()
    if not os.path.exists(args.features):
        # 特徵表不存在：自動執行 noto_features.py 的萃取步驟產生它
        import noto_features as nf
        print(f"找不到 {args.features}，先自動產生特徵表（第一次約需數分鐘）…")
        cache = os.path.join(os.path.dirname(args.features), "features.npz")
        if not os.path.exists(cache):
            nf.extract(nf.DEFAULT_SRC, cache)
        nf.build_table(cache)[0].to_csv(args.features, index=False)
    df = load(args.features)
    rng = np.random.default_rng(SEED)
    print(f"樣本 {len(df):,}（{df.cell.nunique()} 網格）；特徵 {len(FEATURES)} 個")

    print("[1/4] 以網格切分 70/15/15 訓練並記錄學習曲線 …")
    sp2, sp5 = run_split(df, "y2", rng), run_split(df, "y5", rng)

    print("[2/4] 5 折交叉驗證（out-of-fold 預測）…")
    oof2, s2 = run_oof(df, "y2", rng=rng)
    oof5, s5 = run_oof(df, "y5", rng=rng)

    print("[3/4] 架構比較 …")
    arch = {"(32)": run_oof(df, "y5", (32,), rng=rng)[1], "(64, 32)": s5,
            "(128, 64, 32)": run_oof(df, "y5", (128, 64, 32), rng=rng)[1]}

    print("[4/4] 置換重要度 …")
    imp = {}
    for k, sp in [("A", sp2), ("B", sp5)]:
        te = sp["te"]; Xte = sp["prep"].transform(sp["X"][te])
        r = permutation_importance(sp["model"], Xte, sp["y"][te], scoring="f1_macro", n_repeats=5,
                                   random_state=SEED)
        imp[k] = pd.Series(r.importances_mean, index=FEATURES)

    res = make_plots(df, sp5, sp2, oof5, oof2, arch, imp, figdir, args.save)
    res[["date", "cell", "region", "y2", "p2", "prob_post", "y5", "p5", "conf5"]].to_csv(
        os.path.join(resdir, "round1_predictions.csv"), index=False)
    summary = pd.DataFrame({
        "任務": ["A 二元", "B 五類"],
        "macro-F1（5 折平均）": [s2.mean(), s5.mean()], "macro-F1 標準差": [s2.std(), s5.std()],
        "測試網格 macro-F1（70/15/15）": [
            f1_score(sp["y"][sp["te"]], sp["model"].predict(sp["prep"].transform(sp["X"][sp["te"]])), average="macro")
            for sp in (sp2, sp5)],
        "最佳 epoch": [sp2["best_ep"] + 1, sp5["best_ep"] + 1]})
    summary.to_csv(os.path.join(resdir, "round1_metrics.csv"), index=False, encoding="utf-8-sig")
    print(summary.round(3).to_string(index=False))
    print("架構比較：", {k: round(v.mean(), 3) for k, v in arch.items()})
    print("置換重要度 A：", imp["A"].sort_values(ascending=False).round(3).to_dict())
    print("置換重要度 B：", imp["B"].sort_values(ascending=False).round(3).to_dict())
    print(f"完成（{time.time() - t0:.0f} 秒）；關閉所有圖表視窗即結束。")
    plt.show()


if __name__ == "__main__":
    main()
