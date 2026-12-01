"""能登半島地震（2024-01-01 16:10 JST）人流分析：資料彙總 + 視覺化，單一程式。

在 VS Code 執行：開啟本檔，按右上角 ▶「Run Python File」。
    8 張圖會各自開成互動視窗（可縮放、平移，滑鼠移到圖上左下角會顯示座標），
    關掉所有視窗後程式結束。

命令列選項（可選）：
    python noto_analysis.py --save                   # 同時把圖存成 PNG
    python noto_analysis.py --data 路徑.tsv --out 輸出資料夾
    python noto_analysis.py --rebuild                # 強制重新解析原始資料（否則沿用快取）

流程：
  1. aggregate()  解析 humob2026-dataset.tsv（每列：日期 + OD 巢狀 dict），算出每日各網格
                  outflow / inflow / 原地停留、分區間 OD、跨格移動平均距離，存成 aggregates.npz
                  （約數分鐘，只需跑一次）
  2. make_plots() 讀快取，即時顯示 fig0–fig7，並輸出 summary_periods.csv
"""
import argparse
import ast
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap, LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))  # 本程式所在資料夾
# 資料夾配置（四支程式共用）
DATA_DIR = os.path.join(HERE, "data")        # 快取與特徵表：aggregates.npz、features.npz、features_table.csv
RESULT_DIR = os.path.join(HERE, "results")   # 各階段的數值結果（CSV）
FIG_DIR = os.path.join(HERE, "figures")      # 圖檔（加 --save 時才會存）


def folders(stage):
    """建立並回傳 (data, results, figures/<stage>) 三個資料夾。"""
    fig = os.path.join(FIG_DIR, stage)
    for d in (DATA_DIR, RESULT_DIR, fig):
        os.makedirs(d, exist_ok=True)
    return DATA_DIR, RESULT_DIR, fig


DEFAULT_SRC = r"C:\Users\USER\Desktop\humob_dataset\humob_dataset\humob2026-dataset.tsv"
NY, NX = 70, 100          # 網格：y 1–70（緯度），x 1–100（經度），1 格 = 2 km
NR = 5                    # 分區數
ANOM = (68, 98)           # 網格 69_99（0-based 索引）：位於海上、占全部紀錄約 15% 的異常格，分析時排除
EQ = pd.Timestamp("2024-01-01")
NAMES = ["奧能登(輪島/珠洲/能登/穴水)", "中能登(七尾/志賀/羽咋)", "金澤・加賀", "富山", "其他"]
CITIES = {"輪島": (37.39, 136.90), "珠洲": (37.44, 137.26), "七尾": (37.04, 136.97),
          "金澤": (36.56, 136.66), "富山": (36.70, 137.21), "穴水": (37.23, 136.91)}


def to_grid(lat, lon):
    """經緯度 -> (y, x) 網格座標（README 給的範圍）。"""
    return (1 + (lat - 36.203) / (37.646 - 36.203) * 69,
            1 + (lon - 136.029) / (138.042 - 136.029) * 99)


EPI = to_grid(37.50, 137.27)  # 震央


def region(y, x):
    """網格 (y, x)（1-based）所屬分區。"""
    if y >= 45 and x <= 75:
        return 0  # 奧能登
    if 34 <= y < 45 and x <= 56:
        return 1  # 中能登
    if 10 <= y < 34 and x <= 45:
        return 2  # 金澤・加賀
    if y < 40 and x > 45:
        return 3  # 富山
    return 4      # 其他


# ====================== 1. 資料彙總 ======================
def aggregate(src, cache):
    """解析原始 TSV，彙總成每日陣列並存成 npz 快取。"""
    reg = np.array([[region(y, x) for x in range(1, NX + 1)] for y in range(1, NY + 1)])
    dates, valid, outflow, inflow, stay, odreg, trips, tripdist = ([] for _ in range(8))

    with open(src) as f:
        for line in f:
            d, payload = line.rstrip("\n").split("\t", 1)
            dates.append(d)
            o, i, s = np.zeros((NY, NX)), np.zeros((NY, NX)), np.zeros((NY, NX))
            rr = np.zeros((NR, NR))
            if payload.strip() == "NA":          # README 列出的資料品質不佳日
                valid.append(False)
                for a in (o, i, s, rr):
                    a[:] = np.nan
                trips.append(np.nan); tripdist.append(np.nan)
            else:
                valid.append(True)
                od = ast.literal_eval(payload)
                tsum = tdist = 0.0
                for org, dests in od.items():
                    oy, ox = map(int, org.split("_"))
                    ro = reg[oy - 1, ox - 1]
                    for dst, v in dests.items():
                        dy, dx = map(int, dst.split("_"))
                        o[oy - 1, ox - 1] += v
                        i[dy - 1, dx - 1] += v
                        rr[ro, reg[dy - 1, dx - 1]] += v
                        if (oy, ox) == (dy, dx):
                            s[oy - 1, ox - 1] += v
                        else:
                            tsum += v
                            tdist += v * 2.0 * np.hypot(oy - dy, ox - dx)
                trips.append(tsum); tripdist.append(tdist / tsum if tsum else np.nan)
            outflow.append(o); inflow.append(i); stay.append(s); odreg.append(rr)
            print(d, end=" ", flush=True)

    np.savez_compressed(
        cache, dates=np.array(dates), valid=np.array(valid), outflow=np.array(outflow),
        inflow=np.array(inflow), stay=np.array(stay), odreg=np.array(odreg),
        trips=np.array(trips), tripdist=np.array(tripdist), reg=reg)
    print(f"\n已儲存快取 {cache}")


# ====================== 2. 視覺化 ======================
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "Microsoft YaHei", "sans-serif"],
    "axes.unicode_minus": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "text.color": "#0b0b0b", "axes.grid": True,
    "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10,
})
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
TXT2 = "#52514e"
DIV = LinearSegmentedColormap.from_list("div", ["#b8322f", "#e98b85", "#f0efec", "#86b6ef", "#1c5cab"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])


def mark_eq(ax, label=True):
    ax.axvline(EQ, color="#e34948", lw=1.2, ls="--")
    if label:
        ax.text(EQ, ax.get_ylim()[1], " 1/1 地震", color="#b8322f", va="top", fontsize=9)


def shade_gap(ax):
    ax.axvspan(pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-31"), color="#f0efec", lw=0)
    ax.text(pd.Timestamp("2024-03-01"), ax.get_ylim()[1], "2–3月\n(預測目標,無資料)",
            ha="center", va="top", fontsize=8, color=TXT2)


def smooth(arr, index, w=7):
    return pd.Series(arr, index=index).rolling(w, center=True, min_periods=3).mean()


def make_plots(cache, outdir, save_figs=False, resdir=RESULT_DIR):
    """讀取快取，建立 8 張圖（由呼叫端 plt.show() 即時顯示），並輸出 summary_periods.csv。"""
    def save(fig, name, **kw):
        fig.canvas.manager.set_window_title(name.removesuffix(".png"))
        if save_figs:
            fig.savefig(os.path.join(outdir, name), dpi=150, **kw)

    z = np.load(cache)
    raw_dates = pd.to_datetime(z["dates"])
    dates = pd.date_range(raw_dates.min(), raw_dates.max(), freq="D")  # 完整日曆：2–3 月成為空缺
    pos = dates.get_indexer(raw_dates)

    def full(a):
        f = np.full((len(dates),) + a.shape[1:], np.nan)
        f[pos] = a
        return f

    valid = np.zeros(len(dates), bool); valid[pos] = z["valid"]
    na_days = raw_dates[~z["valid"]]
    out, stay = full(z["outflow"]), full(z["stay"])
    td = pd.Series(full(z["tripdist"]), index=dates)
    reg = z["reg"].copy()
    reg[ANOM] = 5  # 異常格不歸入任何分區

    active = np.nansum(out, axis=(1, 2)) - out[:, ANOM[0], ANOM[1]]
    active[~valid] = np.nan
    regact = np.array([[np.nansum(out[t][reg == r]) for r in range(NR)] for t in range(len(dates))])
    regact[~valid] = np.nan
    base = (dates >= "2023-11-01") & (dates <= "2023-11-30") & valid   # 基準期：2023 年 11 月

    # 指數：活動量 / 11 月平均；比重指數：先除以全區總量，扣除年假等全區共同變動
    idx = regact / np.nanmean(regact[base], axis=0) * 100
    share = regact / np.nansum(regact, axis=1, keepdims=True)
    sidx = share / np.nanmean(share[base], axis=0) * 100

    # ---------- Fig 1：全區每日總量與平均移動距離 ----------
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    s = pd.Series(active, index=dates)
    axes[0].plot(dates, s / 1e3, color=C[0], lw=1.4)
    axes[0].plot(dates, s.rolling(7, center=True, min_periods=4).mean() / 1e3, color="#0d366b", lw=2)
    axes[0].set_title("全區每日總活動量（OD 總和，排除異常格 69_99）", loc="left", fontweight="bold")
    axes[0].set_ylabel("千（正規化單位）")
    mark_eq(axes[0]); shade_gap(axes[0])
    for d in na_days:
        axes[0].axvline(d, color="#c3c2b7", lw=0.6, alpha=0.6)
    axes[1].plot(dates, td, color=C[1], lw=1.4)
    axes[1].set_title("跨格移動的平均距離 (km)", loc="left", fontweight="bold")
    axes[1].set_ylabel("km")
    mark_eq(axes[1], False); shade_gap(axes[1])
    fig.tight_layout(); save(fig, "fig1_overall_timeseries.png")

    # ---------- Fig 2：各區指數 ----------
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    for ax, data, ttl in [(axes[0], idx, "各區活動量指數（2023年11月平均 = 100，7日移動平均）"),
                          (axes[1], sidx, "各區占全區比重指數（扣除全區共同變動如年假，11月 = 100）")]:
        for r in range(4):
            sm = smooth(data[:, r], dates)
            ax.plot(dates, sm, color=C[r], label=NAMES[r])
            if r == 0:
                last = sm.dropna()
                ax.text(last.index[-1] + pd.Timedelta(days=2), last.iloc[-1], f"{last.iloc[-1]:.0f}",
                        color=TXT2, fontsize=9, va="center")
        ax.axhline(100, color="#8a8984", lw=0.8)
        ax.set_title(ttl, loc="left", fontweight="bold")
        mark_eq(ax); shade_gap(ax)
    axes[0].legend(loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(1, 0.93))
    fig.tight_layout(); save(fig, "fig2_region_index.png")

    # ---------- Fig 3：地震前後逐日 ----------
    win = (dates >= "2023-12-10") & (dates <= "2024-01-31")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for r in range(4):
        ax.plot(dates[win], sidx[win, r], marker="o", ms=4, color=C[r], label=NAMES[r])
    ax.axhline(100, color="#8a8984", lw=0.8)
    ax.set_title("地震前後逐日：各區占全區比重指數（11月 = 100）", loc="left", fontweight="bold")
    mark_eq(ax)
    ax.legend(loc="lower left", frameon=False, ncol=2)
    fig.tight_layout(); save(fig, "fig3_quake_window_daily.png")

    # ---------- Fig 4：空間變化地圖 ----------
    valid_out = np.where(valid[:, None, None], out, np.nan)
    valid_out[:, ANOM[0], ANOM[1]] = np.nan

    def period_mean(a, b):
        m = (dates >= a) & (dates <= b) & valid
        return np.nanmean(valid_out[m], axis=0)

    b_map = period_mean("2023-11-01", "2023-11-30")

    def ratio(a, b):  # 各格占比相對基準期的 log2 倍數；基準太小的格不顯示
        p = period_mean(a, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (p / np.nansum(p)) / (b_map / np.nansum(b_map))
            return np.where(b_map > 5, np.log2(r), np.nan)

    periods = [("2023-12-01", "2023-12-31", "2023年12月（震前）"),
               ("2024-01-02", "2024-01-14", "1/2–1/14（震後兩週）"),
               ("2024-01-15", "2024-01-31", "1/15–1/31"),
               ("2024-04-01", "2024-04-30", "2024年4月"),
               ("2024-07-01", "2024-07-31", "2024年7月"),
               ("2024-10-01", "2024-10-31", "2024年10月")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    norm = TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1.5)
    for ax, (a, b, t) in zip(axes.ravel(), periods):
        im = ax.imshow(np.clip(ratio(a, b), -1.5, 1.5), origin="lower", cmap=DIV, norm=norm,
                       extent=(0.5, 100.5, 0.5, 70.5), interpolation="nearest")
        ax.plot(EPI[1], EPI[0], marker="*", color="#0b0b0b", ms=12, mec="white")
        for n, (la, lo) in CITIES.items():
            gy, gx = to_grid(la, lo)
            if gy > 31:
                ax.text(gx + 1, gy, n, fontsize=9, color="#0b0b0b")
        ax.set_title(t, loc="left", fontweight="bold"); ax.grid(False)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(28, 76); ax.set_ylim(30, 70)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, ticks=[-1.5, -1, 0, 1, 1.5])
    cb.ax.set_yticklabels(["≤ 0.35（含消失）", "1/2", "相同", "×2", "≥ ×2.8"])
    cb.set_label("各格占比相對2023年11月的倍數（log2）")
    fig.suptitle("能登半島各網格活動占比 vs 2023年11月基準（已扣除全區總量變動；★ 震央）",
                 x=0.02, ha="left", fontweight="bold")
    save(fig, "fig4_spatial_ratio_maps.png", bbox_inches="tight")

    # ---------- Fig 0：基準期活動底圖與分區 ----------
    fig, ax = plt.subplots(figsize=(9, 6.5))
    im = ax.imshow(np.where(b_map > 0, b_map, np.nan), origin="lower", cmap=SEQ, norm=LogNorm(),
                   extent=(0.5, 100.5, 0.5, 70.5))
    for r, col in zip(range(4), C):
        ax.contour(np.arange(1, 101), np.arange(1, 71), (reg == r).astype(float),
                   levels=[0.5], colors=[col], linewidths=1.5)
    ax.plot(EPI[1], EPI[0], marker="*", color="#e34948", ms=14, mec="white")
    for n, (la, lo) in CITIES.items():
        gy, gx = to_grid(la, lo)
        ax.text(gx + 1, gy, n, fontsize=9)
    ax.set_title("2023年11月平均活動量（log）與分析分區；★ 震央", loc="left", fontweight="bold")
    ax.grid(False); ax.set_xlabel("x（經度格，2 km）"); ax.set_ylabel("y（緯度格，2 km）")
    cb0 = fig.colorbar(im, ax=ax, shrink=0.8, label="日均 OD 量")
    cb0.set_ticks([0.1, 1, 10, 100, 1000]); cb0.set_ticklabels(["0.1", "1", "10", "100", "1000"])
    fig.tight_layout(); save(fig, "fig0_baseline_map_regions.png")

    # ---------- Fig 5：依距震央距離分帶 ----------
    yy, xx = np.mgrid[1:NY + 1, 1:NX + 1]
    dist = 2 * np.hypot(yy - EPI[0], xx - EPI[1])
    bands = [(0, 20), (20, 40), (40, 60), (60, 90), (90, 300)]
    tot = np.nansum(valid_out, axis=(1, 2))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for k, (lo, hi) in enumerate(bands):
        msk = (dist >= lo) & (dist < hi)
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.where(valid, np.nansum(valid_out[:, msk], axis=1) / tot, np.nan)
        v = v / np.nanmean(v[base]) * 100
        ax.plot(dates, smooth(v, dates), color=C[k],
                label=f"距震央 {lo}–{hi} km" if hi < 300 else f"> {lo} km")
    ax.axhline(100, color="#8a8984", lw=0.8)
    ax.set_title("依距震央距離分帶：活動占比指數（11月 = 100，7日平均）", loc="left", fontweight="bold")
    mark_eq(ax); shade_gap(ax)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    fig.tight_layout(); save(fig, "fig5_distance_bands.png")

    # ---------- Fig 6：能登內部（跨區 OD 被 k-匿名遮蔽，改看覆蓋網格數與移動占比） ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for r in (0, 1):
        m = reg == r
        ncell = np.array([(out[t][m] > 0).sum() if valid[t] else np.nan for t in range(len(dates))])
        mv = np.array([1 - np.nansum(stay[t][m]) / np.nansum(out[t][m]) if valid[t] else np.nan
                       for t in range(len(dates))])
        axes[0].plot(dates, smooth(ncell, dates), color=C[r], label=NAMES[r])
        axes[1].plot(dates, smooth(mv * 100, dates), color=C[r], label=NAMES[r])
    axes[0].set_title("有紀錄的網格數（活動覆蓋範圍，7日平均）", loc="left", fontweight="bold")
    axes[1].set_title("跨格移動占比 %（非原地停留，7日平均）", loc="left", fontweight="bold")
    for ax in axes:
        mark_eq(ax); shade_gap(ax); ax.legend(frameon=False, loc="center right")
    fig.tight_layout(); save(fig, "fig6_noto_coverage_mobility.png")

    # ---------- Fig 7：奧能登星期別型態 ----------
    fig, ax = plt.subplots(figsize=(8, 4))
    dow = dates.dayofweek
    for k, (a, b, t) in enumerate([("2023-11-01", "2023-12-28", "震前 11–12月"),
                                   ("2024-01-02", "2024-01-31", "震後 1月"),
                                   ("2024-09-01", "2024-10-31", "9–10月")]):
        m = (dates >= a) & (dates <= b) & valid
        ax.plot(list("一二三四五六日"), [np.nanmean(regact[m & (dow == d), 0]) for d in range(7)],
                marker="o", ms=6, color=C[k], label=t)
    ax.set_title("奧能登：星期別平均活動量", loc="left", fontweight="bold")
    ax.legend(frameon=False); ax.set_xlabel("星期")
    fig.tight_layout(); save(fig, "fig7_okunoto_weekday.png")

    # ---------- 分期摘要表 ----------
    def pm(a, b, arr):
        m = (dates >= a) & (dates <= b) & valid
        return np.nanmean(arr[m], axis=0)

    rows = []
    for a, b, t in [("2023-11-01", "2023-11-30", "Nov23"), ("2023-12-01", "2023-12-28", "Dec23"),
                    ("2023-12-29", "2023-12-31", "YearEnd"), ("2024-01-01", "2024-01-01", "Jan1"),
                    ("2024-01-02", "2024-01-07", "Jan2-7"), ("2024-01-08", "2024-01-14", "Jan8-14"),
                    ("2024-01-15", "2024-01-31", "Jan15-31"), ("2024-04-01", "2024-04-30", "Apr"),
                    ("2024-07-01", "2024-07-31", "Jul"), ("2024-10-01", "2024-10-31", "Oct")]:
        rows.append([t] + list(np.round(pm(a, b, idx), 1)) + list(np.round(pm(a, b, sidx)[:4], 1))
                    + [round(float(pm(a, b, td.values)), 2)])
    cols = (["period"] + [f"idx_r{r}" for r in range(NR)] + [f"share_r{r}" for r in range(4)]
            + ["tripkm"])
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(os.path.join(resdir, "summary_periods.csv"), index=False)
    print(df.to_string())
    print("分區代號 r0–r4：", "、".join(NAMES))


# ====================== 主程式 ======================
def main():
    ap = argparse.ArgumentParser(description="能登半島地震人流分析")
    ap.add_argument("--data", default=DEFAULT_SRC, help="humob2026-dataset.tsv 路徑")
    ap.add_argument("--rebuild", action="store_true", help="忽略快取，重新解析原始資料")
    ap.add_argument("--save", action="store_true", help="同時把圖存成 PNG 檔")
    args, _ = ap.parse_known_args()
    data, res, fig = folders("analysis")
    cache = os.path.join(data, "aggregates.npz")
    if args.rebuild or not os.path.exists(cache):
        aggregate(args.data, cache)
    else:
        print(f"沿用快取 {cache}（加 --rebuild 可重算）")
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        make_plots(cache, fig, save_figs=args.save, resdir=res)
    print("完成：摘要表在 results/，圖檔（--save）在 figures/analysis/；關閉所有圖表視窗即結束。")
    plt.show()


if __name__ == "__main__":
    main()
