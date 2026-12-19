"""T504 總覽圖（研究定位與投稿規劃項目免動畫，以圖代替）。

  PYTHONPATH=. python3 scripts/t504_media.py      # 先執行 scripts/t504_plan.py（讀它寫出的報告資料 JSON）

輸出 docs/media/2026-12-19_T504_plan.png：
(a) T501–T503 定位表各列對應到三篇論文後的判定分布；(b) 剩餘 ROADMAP 項目的執行排程（目前順序 vs 建議順序，
P1 撰寫 T801 與 IROS 2027 截稿日）；(c) T602 預算估計（各預算點分開訓練 vs 一路訓練到 8×＋checkpoint）。
"""

from __future__ import annotations

import datetime as dt
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from sixaxis import papers as pp  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # dataviz 參考調色盤前五槽（固定順序，同 lit_media）
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
DATE = "2026-12-19"
DATA = pp.ROOT / "docs" / "test-reports" / "data" / f"{DATE}_T504.json"
OUT = pp.ROOT / "docs" / "media" / f"{DATE}_T504_plan.png"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)


def main():
    d = json.loads(DATA.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(15, 9.4), dpi=110)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0], hspace=0.45, wspace=0.28)

    # (a) 定位判定 × 論文
    ax = fig.add_subplot(gs[0, 0])
    papers = list(d["inventory"]["per_paper"])
    for j, p in enumerate(papers):
        left = 0
        nv = d["inventory"]["per_paper"][p]["novelty"]
        for i, w in enumerate(pp.NOVELTY):
            n = nv[w]
            if n:
                ax.barh(j, n, left=left, color=SERIES[i], height=0.55, edgecolor="white", linewidth=2)
                ax.text(left + n / 2, j, str(n), ha="center", va="center", fontsize=9, color="white", weight="bold")
            left += n
        ag = d["inventory"]["per_paper"][p]["agreement"]
        extra = f"＋T501 對照 一致 {ag['一致']}／矛盾 {ag['矛盾']}" if sum(ag.values()) else ""
        ax.text(left + 0.3, j, f"{d['inventory']['per_paper'][p]['rows']} 列 {extra}", va="center", fontsize=9,
                color=TEXT2)
    ax.set_yticks(range(len(papers)), papers)
    ax.set_ylim(len(papers) + 0.1, -0.5)  # 下方留空放圖例
    ax.set_xlabel("定位表列數（T502／T503 的定位判定；一列可兼具多個判定）", color=TEXT2, fontsize=9)
    ax.set_xlim(0, 32)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i]) for i in range(len(pp.NOVELTY))]
    ax.legend(handles, pp.NOVELTY, ncol=4, fontsize=9, frameon=False, loc="lower right")
    ax.set_title("(a) 文獻定位 → 三篇論文（T501–T503 第 4 節，共 %d 列）" % d["inventory"]["rows"],
                 loc="left", fontsize=11, color=TEXT)
    _style(ax)

    # (c) T602 預算
    ax = fig.add_subplot(gs[0, 1])
    b = d["budget"]
    tasks = list(b["tasks"])
    xs = range(len(tasks))
    w = 0.36
    for k, (key, lab) in enumerate((("separate_core_h", "各預算點分開訓練"), ("incremental_core_h", "一路訓練到 8×＋checkpoint"))):
        vals = [b["tasks"][t][key] for t in tasks]
        ax.bar([x + (k - 0.5) * w for x in xs], vals, width=w - 0.03, color=SERIES[k], label=lab)
        for x, v in zip(xs, vals):
            ax.text(x + (k - 0.5) * w, v + 0.8, f"{v:g}", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(list(xs), [pp.T602_TASKS[t] for t in tasks], fontsize=9)
    ax.set_ylabel("核·時（3 種子 × 2×／4×／8×）", color=TEXT2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"(c) T602 預算估計：合計 {b['separate_core_h']:.1f} vs {b['incremental_core_h']:.1f} 核·時"
                 f"（{b['separate_runs']} vs {b['incremental_runs']} 次執行，每次 {b['core_h_per_run']:g} 核·時）",
                 loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)

    # (b) 排程
    ax = fig.add_subplot(gs[1, :])
    start = dt.date.fromisoformat(d["start"])
    per_day = d["runs_per_day"]

    def when(k):  # 第 k 次執行（1 起算）的時段起點
        return start + dt.timedelta(days=(k - 1) / per_day)

    phase_col = {"T6": SERIES[0], "T7": SERIES[1], "T8": SERIES[2]}
    rows = [("目前順序", d["schedule_current"]), ("建議順序", d["schedule_suggested"])]
    for j, (lab, sched) in enumerate(rows):
        for r in sched:
            x0 = mdates.date2num(when(r["first_run"]))
            x1 = mdates.date2num(when(r["last_run"] + 1))
            hl = r["id"] == "T801"
            ax.barh(j, x1 - x0, left=x0, height=0.5, color=phase_col[r["id"][:2]], edgecolor=TEXT if hl else "white",
                    linewidth=2 if hl else 1)
            if hl:
                ax.annotate("T801（P1 撰寫）", ((x0 + x1) / 2, j - 0.3), ha="center", va="bottom", fontsize=9, color=TEXT)
            elif r["id"] == "T602":
                ax.annotate(f"T602（{r['runs']} 次執行）", ((x0 + x1) / 2, j + 0.3), ha="center", va="top", fontsize=9,
                            color=TEXT)
    dl = mdates.date2num(dt.date.fromisoformat(d["deadline_p1"]))
    ax.axvline(dl, color=TEXT, linewidth=1.2, linestyle="--")
    ax.text(dl, 1.45, f" IROS 2027 截稿 {d['deadline_p1']}", fontsize=9, color=TEXT, va="center")
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.set_ylim(1.75, -0.75)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.SU))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in phase_col.values()]
    ax.legend(handles, ["Phase 7 實驗", "Phase 8 課程", "Phase 9 論文"], ncol=3, frameon=False, fontsize=9,
              loc="upper center")
    s = d["slack_days_p1"]
    ax.set_title(f"(b) 剩餘 {len(d['schedule_current'])} 項的排程（每日 {per_day} 次開發執行，起點 {d['start']}）："
                 f"P1 初稿到截稿的餘裕 目前 {s['current']} 天／建議 {s['suggested']} 天",
                 loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)

    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("→", OUT.relative_to(pp.ROOT), OUT.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
