"""第三階段 第二輪模型：修正「輸入」——把單日特徵改為過去 N 天的特徵序列，並移除日曆特徵。

在 VS Code 執行：開啟本檔，按 ▶「Run Python File」，圖以互動視窗顯示（加 --save 另存 PNG）。
需要：PyTorch（pip install torch）；同資料夾的 noto_analysis.py、noto_features.py、noto_model_round1.py。

修正內容（只改輸入，架構與訓練方式維持第一輪）：
    第一輪輸入：當天 14 個特徵（含星期 sin/cos、假日）
    第二輪輸入：過去 N 天（含當天）每天 10 個人流特徵 ＋ 距震央距離
               → 不再提供星期、假日，避免模型「看日曆猜答案」
               → 缺資料日（NA 日、2–3 月斷層）用「較近一天」的值補上，不加缺值旗標
                 （缺值日的日期是固定的，旗標的排列會洩漏日期；實驗中保留「0 補值＋旗標」作為對照）
模型：PyTorch 全連接 DNN（與第一輪相同：隱藏層 (64, 32)、ReLU、Adam、類別平衡抽樣、early stopping）
實驗：輸入天數 N、隱藏層層數、神經元數量、激活函數（ReLU / tanh / sigmoid / Leaky ReLU）
驗證：以網格為單位的 5 折交叉驗證（與第一輪相同），比較 macro-F1。

實驗結果會快取在 round2_*.csv，第二次執行直接讀取（約數秒出圖）；加 --rerun 重新訓練（約 6–10 分鐘）。
"""
import argparse
import copy
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

try:
    import torch
    from torch import nn
except ImportError:
    sys.exit("需要 PyTorch：請先在終端機執行  pip install torch")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noto_analysis import DATA_DIR, folders, C, TXT2                         # noqa: E402  (同時套用中文字型與圖表樣式)
from noto_features import PHASES, PC                            # noqa: E402
from noto_model_round1 import load, balance, N_PER_CLASS        # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

# ---------------- 設定 ----------------
SEQ_FEATS = ["nbr_ratio", "ratio_7d", "ratio_base", "roll_std7", "log_out",   # 每天都提供的 10 個人流特徵
             "vanished", "has_move", "stay_ratio", "d7_change", "trip_km"]
CAL_FEATS = ["dow_sin", "dow_cos", "holiday"]                                 # 日曆特徵（第二輪移除）
STATIC = ["dist_epi_km"]
SEED = 0
FOLDS = 5
BASE_HIDDEN = (64, 32)                 # 與第一輪相同
BASE_ACT = "ReLU"
DAYS_GRID = [1, 3, 7, 14, 21, 28]      # 實驗一：輸入天數
DEPTH_GRID = [1, 2, 3, 4]              # 實驗二：隱藏層層數（每層 64 個神經元）
WIDTH_GRID = [16, 32, 64, 128, 256]    # 實驗三：第一層神經元數（第二層為一半）
ACTS = {"ReLU": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "Leaky ReLU": lambda: nn.LeakyReLU(0.01)}
P5 = [p[0] for p in PHASES]
P2 = ["震前", "震後"]


# ====================== 1. 把特徵表整理成「網格 × 日曆日 × 特徵」的立方體 ======================
class SeqData:
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.cells = np.sort(self.df.cell.unique())
        self.dates = pd.date_range(self.df.date.min(), self.df.date.max(), freq="D")   # 含 2–3 月空白
        self.ci = pd.Series(np.arange(len(self.cells)), index=self.cells)[self.df.cell].values
        self.ti = self.dates.get_indexer(self.df.date)
        feats = SEQ_FEATS + CAL_FEATS
        self.cube = np.full((len(self.cells), len(self.dates), len(feats)), np.nan, np.float32)
        self.cube[self.ci, self.ti] = self.df[feats].values
        self.present = np.zeros((len(self.cells), len(self.dates)), bool)
        self.present[self.ci, self.ti] = True                 # False = NA 日或 2–3 月斷層
        self.static = self.df[STATIC].values.astype(np.float32)

    def build(self, rows, n_days, use_cal, stats, impute="recent"):
        """回傳 rows 這些樣本的輸入矩陣。stats = (mean, std) 由訓練資料計算。
        impute="recent"：缺資料日用「較近一天」的值補（正式做法，不洩漏日期）
        impute="zero_mask"：缺資料日補 0 並加缺值旗標（對照組；旗標排列會洩漏日期）"""
        mean, std = stats
        ci, ti = self.ci[rows], self.ti[rows]
        nseq = len(SEQ_FEATS)
        parts, masks, prev = [], [], None
        for k in range(n_days):                               # k = 0 是當天，k = 1 是前一天 …
            t = ti - k
            ok = (t >= 0) & self.present[ci, np.clip(t, 0, None)]
            v = (self.cube[ci, np.clip(t, 0, None), :nseq] - mean[:nseq]) / std[:nseq]
            v = np.where(np.isnan(v), 0.0, v)                 # 當天個別特徵缺值 → 0（即訓練平均）
            if impute == "recent":
                if prev is not None:
                    v = np.where(ok[:, None], v, prev)        # 缺資料日 → 複製較近一天（不看未來）
            else:
                v = np.where(ok[:, None], v, 0.0)
                if k > 0:
                    masks.append((~ok).astype(np.float32)[:, None])
            parts.append(v); prev = v
        X = parts + masks + [(self.static[rows] - mean[-1]) / std[-1]]
        if use_cal:                                           # 只在「第一輪設定」的對照組加入日曆特徵
            cal = self.cube[ci, ti, nseq:]
            X.append(np.nan_to_num((cal - mean[nseq:-1]) / std[nseq:-1]))
        return np.hstack(X).astype(np.float32)

    def complete(self, rows, n_days):
        """過去 n_days 天是否都有資料（用來挑出「完全沒有補值」的乾淨樣本）。"""
        ci, ti = self.ci[rows], self.ti[rows]
        ok = np.ones(len(rows), bool)
        for k in range(n_days):
            t = ti - k
            ok &= (t >= 0) & self.present[ci, np.clip(t, 0, None)]
        return ok

    def stats(self, rows):
        cur = self.cube[self.ci[rows], self.ti[rows]]
        allf = np.hstack([cur, self.static[rows]])
        mean, std = np.nanmean(allf, 0), np.nanstd(allf, 0)
        return mean, np.where(std > 0, std, 1.0)


# ====================== 2. PyTorch DNN 與訓練迴圈 ======================
class DNN(nn.Module):
    def __init__(self, n_in, hidden, n_out, act):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), ACTS[act]()]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def n_params(n_in, hidden, n_out):
    sizes = [n_in, *hidden, n_out]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def train(Xtr, ytr, Xva, yva, n_out, hidden, act, max_epoch=100, patience=10, seed=SEED):
    """Adam、batch 256、交叉熵；以驗證 macro-F1 做 early stopping，保留最佳 epoch 的權重。"""
    torch.manual_seed(seed)
    model = DNN(Xtr.shape[1], hidden, n_out, act)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.int64))
    Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.int64))
    sub = torch.randperm(len(Xt))[:5000]                     # 用 5,000 筆估計訓練集 F1
    hist = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}
    best, best_state, best_ep, wait = -1, None, 0, 0
    for ep in range(max_epoch):
        model.train()
        perm = torch.randperm(len(Xt)); tot = 0.0
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), yt[idx])
            loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            ov = model(Xv); ot = model(Xt[sub])
            hist["train_loss"].append(tot / len(Xt))
            hist["val_loss"].append(lossf(ov, yv).item())
            hist["train_f1"].append(f1_score(yt[sub].numpy(), ot.argmax(1).numpy(), average="macro"))
            hist["val_f1"].append(f1_score(yv.numpy(), ov.argmax(1).numpy(), average="macro"))
        if hist["val_f1"][-1] > best:
            best, best_ep, wait = hist["val_f1"][-1], ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist, best_ep


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), 1).numpy()


def run_cv(sd, ycol, n_days, use_cal=False, hidden=BASE_HIDDEN, act=BASE_ACT, keep_oof=False, keep_curve=False,
           impute="recent"):
    """以網格為單位的 5 折交叉驗證；訓練折內再切 15% 網格做驗證（early stopping 用）。"""
    y = sd.df[ycol].values; g = sd.df.cell.values
    n_out = len(np.unique(y)); n_per = N_PER_CLASS if ycol == "y5" else N_PER_CLASS * 2
    rng = np.random.default_rng(SEED)
    oof = np.zeros((len(y), n_out), np.float32) if keep_oof else None
    rows, curve, extra = [], None, {}
    for fold, (tr, te) in enumerate(GroupKFold(FOLDS).split(y, y, g)):
        a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(tr, y[tr], g[tr]))
        tr2, va = tr[a], tr[b]
        trb = balance(tr2, y, n_per, rng)
        st = sd.stats(tr2)
        Xtr, Xva, Xte = (sd.build(r_, n_days, use_cal, st, impute) for r_ in (trb, va, te))
        t0 = time.time()
        model, hist, best_ep = train(Xtr, y[trb], Xva, y[va], n_out, hidden, act)
        sec = time.time() - t0
        p = predict(model, Xte)
        if keep_oof:
            oof[te] = p
        if fold == 0 and keep_curve:
            curve = hist
            extra = dict(model=model, te=te, stats=st)
        rows.append(dict(fold=fold, f1=f1_score(y[te], p.argmax(1), average="macro"), best_epoch=best_ep + 1,
                         seconds=sec, params=n_params(Xtr.shape[1], hidden, n_out), n_input=Xtr.shape[1]))
    return pd.DataFrame(rows), oof, curve, extra


def lag_importance(sd, extra, n_days, ycol="y5", repeats=3):
    """把「第 k 天」的全部特徵在樣本之間打亂，看 macro-F1 下降多少（第 k 天的重要度）。"""
    model, te, st = extra["model"], extra["te"], extra["stats"]
    y = sd.df[ycol].values[te]
    X = sd.build(te, n_days, False, st)
    base = f1_score(y, predict(model, X).argmax(1), average="macro")
    nseq, rng, out = len(SEQ_FEATS), np.random.default_rng(SEED), []
    for k in range(n_days):
        cols = list(range(k * nseq, (k + 1) * nseq))
        drops = []
        for _ in range(repeats):
            Xp = X.copy(); perm = rng.permutation(len(Xp))
            Xp[:, cols] = Xp[perm][:, cols]
            drops.append(base - f1_score(y, predict(model, Xp).argmax(1), average="macro"))
        out.append(dict(lag=k, drop=np.mean(drops)))
    return pd.DataFrame(out)


# ====================== 3. 實驗 ======================
def run_experiments(sd, outdir):
    t_all = time.time()
    res, curves = [], []

    def add(exp, setting, task, df_, extra_cols=None):
        df_ = df_.assign(experiment=exp, setting=str(setting), task=task, **(extra_cols or {}))
        res.append(df_)
        print(f"  {exp:<6} {str(setting):<18} 任務{task}  macro-F1 = {df_.f1.mean():.3f} ± {df_.f1.std():.3f}"
              f"  （{df_.seconds.sum():.0f} 秒）", flush=True)

    print("[實驗一] 輸入天數 N（無日曆特徵）＋ 第一輪設定對照 ＋ 缺值旗標對照 …")
    oof = {}
    for task, ycol in [("A", "y2"), ("B", "y5")]:
        r, _, _, _ = run_cv(sd, ycol, 1, use_cal=True)
        add("days", "第一輪設定", task, r)
        for n in DAYS_GRID:
            r, o, _, _ = run_cv(sd, ycol, n, keep_oof=True)
            add("days", n, task, r)
            oof[(task, n)] = o
        r, o, _, _ = run_cv(sd, ycol, 14, keep_oof=True, impute="zero_mask")
        add("leak", "14 天＋缺值旗標", task, r)
        oof[(task, "leak")] = o
    res_df = pd.concat(res)
    days_b = res_df[(res_df.experiment == "days") & (res_df.task == "B") & (res_df.setting != "第一輪設定")]
    n_best = int(days_b.groupby("setting").f1.mean().idxmax())
    print(f"  → 任務 B 最佳輸入天數 N = {n_best}，以下實驗都使用 N = {n_best}")

    print("[實驗二] 隱藏層層數 …")
    for d in DEPTH_GRID:
        r, _, _, _ = run_cv(sd, "y5", n_best, hidden=(64,) * d)
        add("depth", d, "B", r)
    print("[實驗三] 神經元數量 …")
    for w in WIDTH_GRID:
        r, _, _, _ = run_cv(sd, "y5", n_best, hidden=(w, w // 2))
        add("width", w, "B", r)
    print("[實驗四] 激活函數 …")
    extra_final = None
    for act in ACTS:
        r, _, cv, ex = run_cv(sd, "y5", n_best, act=act, keep_curve=True)
        add("act", act, "B", r)
        curves.append(pd.DataFrame(cv).assign(act=act, task="B", epoch=lambda d: np.arange(1, len(d) + 1)))
        if act == BASE_ACT:
            extra_final = ex
    print("[最終模型] 學習曲線（任務 A）…")
    _, _, cv, _ = run_cv(sd, "y2", n_best, keep_curve=True)
    curves.append(pd.DataFrame(cv).assign(act=BASE_ACT, task="A", epoch=lambda d: np.arange(1, len(d) + 1)))
    print("[最終模型] 各天的重要度 …")
    lag = lag_importance(sd, extra_final, n_best)

    res_df = pd.concat(res)
    res_df.to_csv(os.path.join(outdir, "round2_experiments.csv"), index=False, encoding="utf-8-sig")
    pd.concat(curves).to_csv(os.path.join(outdir, "round2_curves.csv"), index=False, encoding="utf-8-sig")
    lag.to_csv(os.path.join(outdir, "round2_lag_importance.csv"), index=False)
    pred = sd.df[["date", "cell", "region", "y2", "y5"]].copy()
    pred["p2"] = oof[("A", n_best)].argmax(1); pred["p5"] = oof[("B", n_best)].argmax(1)
    pred["n_days"] = n_best
    pred["p2_leak"] = oof[("A", "leak")].argmax(1); pred["p5_leak"] = oof[("B", "leak")].argmax(1)
    pred["p2_14"] = oof[("A", 14)].argmax(1); pred["p5_14"] = oof[("B", 14)].argmax(1)
    pred["complete_best"] = sd.complete(np.arange(len(sd.df)), n_best)
    pred["complete_14"] = sd.complete(np.arange(len(sd.df)), 14)
    pred.to_csv(os.path.join(outdir, "round2_predictions.csv"), index=False)
    print(f"實驗完成（{(time.time() - t_all) / 60:.1f} 分鐘）")


# ====================== 4. 視覺化 ======================
SEQC = LinearSegmentedColormap.from_list("s", ["#fcfcfb", "#86b6ef", "#1c5cab", "#0d366b"])


def make_plots(outdir, save, figdir):
    def done(fig, name, **kw):
        fig.canvas.manager.set_window_title(name.removesuffix(".png"))
        if save:
            fig.savefig(os.path.join(figdir, name), dpi=150, **kw)

    res = pd.read_csv(os.path.join(outdir, "round2_experiments.csv"))
    curves = pd.read_csv(os.path.join(outdir, "round2_curves.csv"))
    lag = pd.read_csv(os.path.join(outdir, "round2_lag_importance.csv"))
    r2 = pd.read_csv(os.path.join(outdir, "round2_predictions.csv"), parse_dates=["date"])
    r1 = pd.read_csv(os.path.join(outdir, "round1_predictions.csv"), parse_dates=["date"])
    n_best = int(r2.n_days.iloc[0])
    agg = res.groupby(["experiment", "setting", "task"]).agg(
        f1=("f1", "mean"), sd=("f1", "std"), ep=("best_epoch", "mean"), sec=("seconds", "mean"),
        params=("params", "first"), n_input=("n_input", "first")).reset_index()

    def get(exp, task="B"):
        return agg[(agg.experiment == exp) & (agg.task == task)]

    # ---- S1：輸入天數 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for task, col, lab in [("A", C[0], "任務 A 二元"), ("B", C[1], "任務 B 五類")]:
        d = get("days", task); base = d[d.setting == "第一輪設定"].iloc[0]
        d = d[d.setting != "第一輪設定"].assign(n=lambda x: x.setting.astype(int)).sort_values("n")
        ax.errorbar(d.n, d.f1, yerr=d.sd, color=col, marker="o", ms=7, capsize=4, label=lab)
        ax.axhline(base.f1, color=col, lw=1, ls="--")
        ax.text(max(DAYS_GRID) + 0.8, base.f1, f"第一輪設定\n{base.f1:.2f}", color=TXT2, fontsize=8, va="center")
        for _, r in d.iterrows():
            ax.text(r.n, r.f1 + 0.02, f"{r.f1:.2f}", ha="center", fontsize=8, color=TXT2)
    ax.set_xticks(DAYS_GRID); ax.set_xlabel("輸入天數 N（含當天）"); ax.set_ylabel("macro-F1（5 折平均 ± 標準差）")
    ax.set_xlim(0, max(DAYS_GRID) + 4.5); ax.legend(frameon=False, loc="upper left")
    ax.set_title("輸入天數對成績的影響（虛線：第一輪設定＝單日＋日曆特徵）", loc="left", fontweight="bold", fontsize=11)
    ax = axes[1]
    for task, col in [("A", C[0]), ("B", C[1])]:
        d = pd.concat([get("days", task), get("leak", task)]).set_index("setting")
        labels = ["第一輪設定", "1", str(n_best), "14 天＋缺值旗標"]
        names = ["第一輪設定\n（單日＋日曆）", "單日\n無日曆", f"{n_best} 天\n無日曆", "14 天＋缺值\n旗標（洩漏）"]
        x = np.arange(4) + (-0.2 if task == "A" else 0.2)
        ax.bar(x, d.loc[labels, "f1"], width=0.38, color=col, label=f"任務 {task}")
        for xi, v in zip(x, d.loc[labels, "f1"]):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=TXT2)
    ax.set_xticks(range(4), names, fontsize=8); ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False); ax.set_title("拿掉日曆特徵 → 加入多天輸入", loc="left", fontweight="bold", fontsize=11)
    fig.suptitle("S1 實驗一：輸入天數", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "s1_input_days.png")

    # ---- S2：層數與神經元數量 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, exp, xl, ttl in [(axes[0], "depth", "隱藏層層數（每層 64 個神經元）", "隱藏層層數"),
                             (axes[1], "width", "第一層神經元數（第二層為一半）", "神經元數量")]:
        d = get(exp).assign(x=lambda x: x.setting.astype(int)).sort_values("x")
        xs = np.arange(len(d))
        ax.errorbar(xs, d.f1, yerr=d.sd, color=C[1], marker="o", ms=7, capsize=4)
        for xi, (_, r) in zip(xs, d.iterrows()):
            ax.text(xi, r.f1 + r.sd + 0.006, f"{r.f1:.3f}\n參數 {r.params:,}", ha="center", fontsize=8, color=TXT2)
        ax.set_xticks(xs, d.x.astype(str)); ax.set_xlabel(xl); ax.set_ylabel("任務 B macro-F1")
        lo, hi = (d.f1 - d.sd).min(), (d.f1 + d.sd).max()
        ax.set_ylim(lo - 0.02, hi + 0.05)
        ax.set_title(f"{ttl}（輸入 {n_best} 天）", loc="left", fontweight="bold", fontsize=11)
    fig.suptitle("S2 實驗二、三：模型層數與神經元數量", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "s2_depth_width.png")

    # ---- S3：激活函數 ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.4]})
    d = get("act").set_index("setting").loc[list(ACTS)]
    cols = [C[0], C[1], C[2], C[3]]
    axes[0].bar(range(4), d.f1, yerr=d.sd, color=cols, capsize=4, width=0.6)
    for i, v in enumerate(d.f1):
        axes[0].text(i, v + d.sd.iloc[i] + 0.005, f"{v:.3f}", ha="center", fontsize=9, color=TXT2)
    axes[0].set_xticks(range(4), d.index, fontsize=9); axes[0].set_ylabel("任務 B macro-F1")
    axes[0].set_ylim((d.f1 - d.sd).min() - 0.03, (d.f1 + d.sd).max() + 0.03); axes[0].grid(axis="x", visible=False)
    axes[0].set_title("成績", loc="left", fontweight="bold", fontsize=11)
    axes[1].bar(range(4), d.ep, color=cols, width=0.6)
    for i, v in enumerate(d.ep):
        axes[1].text(i, v + 0.5, f"{v:.0f}", ha="center", fontsize=9, color=TXT2)
    axes[1].set_xticks(range(4), d.index, fontsize=9); axes[1].set_ylabel("最佳 epoch（5 折平均）")
    axes[1].grid(axis="x", visible=False)
    axes[1].set_title("收斂所需 epoch", loc="left", fontweight="bold", fontsize=11)
    for a, col in zip(ACTS, cols):
        cv = curves[(curves.act == a) & (curves.task == "B")]
        axes[2].plot(cv.epoch, cv.val_f1, color=col, label=a)
    axes[2].set_xlabel("epoch"); axes[2].set_ylabel("驗證 macro-F1（第 1 折）")
    axes[2].legend(frameon=False, loc="lower right")
    axes[2].set_title("訓練過程", loc="left", fontweight="bold", fontsize=11)
    fig.suptitle(f"S3 實驗四：激活函數（輸入 {n_best} 天、隱藏層 (64, 32)）", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "s3_activation.png")

    # ---- S4：哪幾天的資料最重要 ----
    fig, ax = plt.subplots(figsize=(10, 4.2))
    labs = ["當天" if k == 0 else f"前 {k} 天" for k in lag.lag]
    ax.bar(range(len(lag)), lag["drop"], color=[C[1] if k == 0 else C[0] for k in lag.lag], width=0.65)
    ax.set_xticks(range(len(lag)), labs, fontsize=9, rotation=0 if len(lag) <= 7 else 45)
    ax.set_ylabel("打亂該天全部特徵後 macro-F1 下降量"); ax.grid(axis="x", visible=False)
    ax.set_title(f"S4 最終模型（任務 B、輸入 {n_best} 天）實際依賴哪幾天的資料", loc="left", fontweight="bold")
    fig.tight_layout(); done(fig, "s4_lag_importance.png")

    # ---- S5：第一輪 vs 第二輪 混淆矩陣 ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), gridspec_kw={"height_ratios": [1, 2.1]})
    for j, (df_, name) in enumerate([(r1, "第一輪（單日＋日曆）"), (r2, f"第二輪（{n_best} 天、無日曆）")]):
        for i, (yc, pc, labels) in enumerate([("y2", "p2", P2), ("y5", "p5", P5)]):
            ax = axes[i, j]
            cm = confusion_matrix(df_[yc], df_[pc], labels=range(len(labels)), normalize="true") * 100
            im = ax.imshow(cm, cmap=SEQC, vmin=0, vmax=100)
            for a in range(len(labels)):
                for b in range(len(labels)):
                    ax.text(b, a, f"{cm[a, b]:.0f}", ha="center", va="center", fontsize=10,
                            color="white" if cm[a, b] > 55 else "#0b0b0b")
            ax.set_xticks(range(len(labels)), labels, rotation=30, fontsize=9)
            ax.set_yticks(range(len(labels)), labels, fontsize=9); ax.grid(False)
            f = f1_score(df_[yc], df_[pc], average="macro")
            ax.set_title(f"{name}　任務 {'A' if i == 0 else 'B'}（macro-F1 = {f:.2f}）", loc="left",
                         fontweight="bold", fontsize=10)
            if j == 0:
                ax.set_ylabel("實際類別")
            if i == 1:
                ax.set_xlabel("模型預測")
    fig.colorbar(im, ax=axes, shrink=0.6, label="各實際類別被預測為各類的比例（%）")
    fig.suptitle("S5 第一輪與第二輪的混淆矩陣（5 折交叉驗證、以網格切分）", x=0.01, ha="left", fontweight="bold")
    done(fig, "s5_confusion_compare.png", bbox_inches="tight")

    # ---- S6：各類別 F1 比較 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 2.2]})
    for ax, yc, pc, labels, ttl in [(axes[0], "y2", "p2", P2, "任務 A"), (axes[1], "y5", "p5", P5, "任務 B")]:
        f_1 = precision_recall_fscore_support(r1[yc], r1[pc], labels=range(len(labels)), zero_division=0)[2]
        f_2 = precision_recall_fscore_support(r2[yc], r2[pc], labels=range(len(labels)), zero_division=0)[2]
        x = np.arange(len(labels))
        ax.bar(x - 0.2, f_1, width=0.38, color="#b4b2a9", label="第一輪")
        ax.bar(x + 0.2, f_2, width=0.38, color=C[0], label="第二輪")
        for xi, a, b in zip(x, f_1, f_2):
            ax.text(xi - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8, color=TXT2)
            ax.text(xi + 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=8, color=TXT2)
        ax.set_xticks(x, labels); ax.set_ylim(0, 1); ax.set_ylabel("F1"); ax.grid(axis="x", visible=False)
        ax.set_title(ttl, loc="left", fontweight="bold"); ax.legend(frameon=False)
    fig.suptitle("S6 各類別 F1：第一輪 vs 第二輪", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "s6_per_class_compare.png")

    # ---- S7：逐日正確率比較 ----
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    full = pd.date_range(r2.date.min(), r2.date.max(), freq="D")
    for ax, yc, pc, ttl in [(axes[0], "y2", "p2", "任務 A 逐日正確率"), (axes[1], "y5", "p5", "任務 B 逐日正確率")]:
        for k, (_, a, b) in enumerate(PHASES[1:4], start=1):
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1), color=PC[k], alpha=0.12, lw=0)
        ax.axvspan(pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-31"), color="#f0efec", lw=0)
        for df_, col, lab in [(r1, "#b4b2a9", "第一輪"), (r2, C[0], "第二輪")]:
            s = (df_[yc] == df_[pc]).groupby(df_.date).mean().reindex(full) * 100
            ax.plot(s.index, s.values, color=col, lw=1.3, label=lab)
        ax.set_ylim(0, 100); ax.set_ylabel("正確率 %"); ax.set_title(ttl, loc="left", fontweight="bold")
    for d_, t in [("2024-05-04", "黃金週"), ("2024-08-14", "盂蘭盆"), ("2024-09-22", "能登豪雨")]:
        for ax in axes:
            ax.axvline(pd.Timestamp(d_), color="#8a8984", lw=0.7, ls=":")
        axes[0].text(pd.Timestamp(d_), 3, t, fontsize=8, color=TXT2, ha="center")
    axes[0].legend(frameon=False, loc="lower left", ncol=2)
    fig.suptitle("S7 逐日正確率：第一輪 vs 第二輪（能登全部網格）", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "s7_daily_compare.png")

    # ---- S8：第二輪最終模型的學習曲線 ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), sharex="col")
    for j, task in enumerate(["A", "B"]):
        cv = curves[(curves.task == task) & (curves.act == BASE_ACT)]
        best = int(cv.val_f1.idxmax() - cv.index[0])
        for i, (kt, kv, yl) in enumerate([("train_loss", "val_loss", "loss"), ("train_f1", "val_f1", "macro-F1")]):
            ax = axes[i, j]
            ax.plot(cv.epoch, cv[kt], color=C[0], label="訓練"); ax.plot(cv.epoch, cv[kv], color=C[1], label="驗證")
            ax.axvline(best + 1, color="#8a8984", lw=0.8, ls="--"); ax.set_ylabel(yl)
            if i == 0:
                ax.set_title(f"任務 {task}", loc="left", fontweight="bold"); ax.legend(frameon=False)
            else:
                gap = cv[kt].iloc[best] - cv[kv].iloc[best]
                ax.text(0.98, 0.05, f"最佳 epoch 時 訓練−驗證 = {gap:.2f}", transform=ax.transAxes, ha="right",
                        fontsize=9, color=TXT2)
                ax.set_xlabel("epoch")
    fig.suptitle(f"S8 第二輪最終模型的學習曲線（輸入 {n_best} 天；第一輪差距：A 0.18、B 0.31）",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "s8_learning_curves.png")

    # ---- S9：洩漏檢查：只看「過去 14 天都有資料」的樣本（旗標全為 0，無法洩漏日期） ----
    clean = r2["complete_14"].values
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    models = [("第一輪", r1, "p2", "p5", "#b4b2a9"), ("14 天、補較近一天（正式做法）", r2, "p2_14", "p5_14", C[0]),
              ("14 天、補 0＋缺值旗標（洩漏）", r2, "p2_leak", "p5_leak", C[1]),
              (f"{n_best} 天、補較近一天（最終模型）", r2, "p2", "p5", C[2])]
    for ax, yc, task in [(axes[0], "y2", "A"), (axes[1], "y5", "B")]:
        for i, (name, df_, p2c, p5c, col) in enumerate(models):
            pc = p2c if yc == "y2" else p5c
            vals = [f1_score(df_[yc], df_[pc], average="macro"),
                    f1_score(df_[yc][clean], df_[pc][clean], average="macro")]
            x = np.arange(2) + (i - 1.5) * 0.2
            ax.bar(x, vals, width=0.18, color=col, label=name)
            for xi, v in zip(x, vals):
                ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=TXT2)
        ax.set_xticks(range(2), ["全部樣本", f"乾淨樣本（過去 14 天皆有資料，n={clean.sum():,}）"], fontsize=9)
        ax.set_ylim(0, 1.05); ax.set_ylabel("macro-F1"); ax.grid(axis="x", visible=False)
        ax.set_title(f"任務 {task}", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("S9 洩漏檢查：過去 14 天沒有缺值日時，旗標無法洩漏日期，此時的成績差距才是真正的改善",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); done(fig, "s9_leak_check.png")

    # ---- 文字摘要 ----
    print("\n=== 實驗結果（macro-F1，5 折平均） ===")
    print(agg[["experiment", "setting", "task", "f1", "sd", "ep", "params"]].round(3).to_string(index=False))
    for yc, pc, t in [("y2", "p2", "A"), ("y5", "p5", "B")]:
        print(f"任務 {t}：第一輪 {f1_score(r1[yc], r1[pc], average='macro'):.3f} → "
              f"第二輪 {f1_score(r2[yc], r2[pc], average='macro'):.3f}")


def main():
    ap = argparse.ArgumentParser(description="第二輪模型：多天輸入 DNN 與參數實驗")
    ap.add_argument("--features", default=os.path.join(DATA_DIR, "features_table.csv"))
    ap.add_argument("--rerun", action="store_true", help="重新訓練所有實驗（約 15–25 分鐘）")
    ap.add_argument("--save", action="store_true", help="同時把圖存成 PNG")
    args, _ = ap.parse_known_args()
    need = ["round2_experiments.csv", "round2_curves.csv", "round2_lag_importance.csv", "round2_predictions.csv"]
    data, resdir, figdir = folders("round2")
    if args.rerun or not all(os.path.exists(os.path.join(resdir, f)) for f in need):
        if not os.path.exists(os.path.join(resdir, "round1_predictions.csv")):
            sys.exit("找不到 round1_predictions.csv：請先執行 noto_model_round1.py")
        print("載入特徵表並整理成多天序列 …")
        sd = SeqData(load(args.features))
        print(f"樣本 {len(sd.df):,}；網格 {len(sd.cells)}；日曆日 {len(sd.dates)}")
        run_experiments(sd, resdir)
    else:
        print("沿用已儲存的實驗結果（加 --rerun 可重新訓練）")
    make_plots(resdir, args.save, figdir)
    print("關閉所有圖表視窗即結束。")
    plt.show()


if __name__ == "__main__":
    main()
