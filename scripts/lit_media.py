"""Phase 6 文獻項目的總覽圖（T502 起共用；T501 用 scripts/t501_media.py；文獻項目免動畫，以圖代替）。

  PYTHONPATH=. python3 scripts/lit_media.py T502 2026-12-18 --first-year 2010

輸出 docs/media/<日期>_<Task>_overview.png：
(a) 已查核文獻的年份 × 類別（堆疊長條）；(b) 查核結果（識別碼查詢與候選）；
(c) 「與本專案的關係」連到的本專案報告 × 類別（次數熱圖）。資料全部取自 docs/literature/data/<Task>_*.json。
"""

from __future__ import annotations

import argparse
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sixaxis import literature as lit  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # 類別 A–E（dataviz 參考調色盤前五槽，固定順序）
GRAY = "#9e9e9e"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("date")
    ap.add_argument("--first-year", type=int, default=2013, help="此年之前併為一欄")
    a = ap.parse_args(argv)
    OUT = lit.ROOT / "docs" / "media" / f"{a.date}_{a.task}_overview.png"
    src, ver = lit.load_sources(a.task), lit.load_verify(a.task)
    V = {v["key"]: v for v in ver["results"]}
    cats = src["categories"]
    passed = [c for c in src["candidates"] if V[c["key"]]["status"] == "pass"]
    year = {c["key"]: V[c["key"]]["records"][V[c["key"]]["primary"]]["year"] for c in passed}

    fig = plt.figure(figsize=(15, 9.2), dpi=110)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.6, 1.0], hspace=0.42, wspace=0.22)

    # (a) 年份 × 類別
    ax = fig.add_subplot(gs[0, :])
    last = max(year.values())
    yrs = list(range(a.first_year, last + 1))
    labels = [f"≤ {a.first_year - 1}"] + [str(y) for y in yrs]
    bottom = np.zeros(len(labels))
    for i, (k, name) in enumerate(cats.items()):
        cnt = np.zeros(len(labels))
        for c in passed:
            if c["cat"] == k:
                y = year[c["key"]]
                cnt[0 if y < a.first_year else yrs.index(y) + 1] += 1
        ax.bar(np.arange(len(labels)), cnt, bottom=bottom, color=SERIES[i], width=0.66, label=f"{k} {name}",
               edgecolor="white", linewidth=2)
        bottom += cnt
    for x, t in enumerate(bottom):
        if t:
            ax.text(x, t + 0.15, f"{int(t)}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=9, color=TEXT2)
    ax.set_ylabel("篇數", color=TEXT2)
    ax.set_ylim(0, bottom.max() + 7)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", fontsize=9, frameon=False, ncol=3)
    ax.set_title(f"(a) 已查核文獻 {len(passed)} 篇的出版年份與類別（以權威紀錄年份計）", loc="left", fontsize=12, color=TEXT)

    # (b) 查核結果
    ax = fig.add_subplot(gs[1, 0])
    st = ver["stats"]
    qr = st["query_results"]
    rows = [("識別碼查詢", [("符合", qr["match"], SERIES[0]), ("不符（剔除識別碼）", qr["mismatch"], GRAY),
                            ("查無", qr["not_found"], "#d9d9d9")]),
            ("候選文獻", [("通過（列入）", st["pass"], SERIES[0]), ("剔除", st["reject"], GRAY)]),
            ("可比較數據原句", [("逐字見於 arXiv 摘要", st["evidence_found"], SERIES[0]),
                         ("未見", st["evidence"] - st["evidence_found"], GRAY)])]
    for yi, (name, parts) in enumerate(rows):
        left = 0
        for lab, n, col in parts:
            if n == 0:
                continue
            ax.barh(yi, n, left=left, color=col, height=0.5, edgecolor="white", linewidth=2)
            ax.text(left + n / 2 if n > 12 else left + n + 1, yi, f"{lab} {n}", va="center",
                    ha="center" if n > 12 else "left", fontsize=9.5, color="white" if n > 12 else TEXT)
            left += n
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(st["queries"], st["candidates"]) * 1.18)
    ax.set_xlabel("數量", color=TEXT2)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    kinds = st["queries_by_kind"]
    ax.set_title(f"(b) 查核：{st['candidates']} 筆候選、{st['queries']} 次識別碼查詢"
                 f"（DOI {kinds['doi']}／arXiv {kinds['arxiv']}／出版頁 {kinds['url']}）", loc="left",
                 fontsize=12, color=TEXT)

    # (c) 本專案報告 × 類別
    ax = fig.add_subplot(gs[1, 1])
    cnt = Counter()
    for c in passed:
        for t in set(re.findall(r"\{([A-Z]\d{3}[a-z]?)\}", c["relation"])):
            cnt[(c["cat"], t)] += 1
    tids = [t for t, _ in Counter(t for (_, t) in cnt.elements()).most_common(10)]
    tids.sort()
    M = np.array([[cnt[(k, t)] for t in tids] for k in cats])
    vmax = max(M.max(), 1)
    cm = matplotlib.colors.ListedColormap(BLUES[: vmax + 1])
    ax.imshow(M, cmap=cm, vmin=-0.5, vmax=vmax + 0.5, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if M[i, j] >= vmax * 0.55 else TEXT)
    ax.set_xticks(range(len(tids)), tids, rotation=45, ha="right", fontsize=9, color=TEXT2)
    ax.set_yticks(range(len(cats)), list(cats), fontsize=10, color=TEXT)
    ax.set_xticks(np.arange(-0.5, len(tids)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(cats)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title("(c) 「與本專案的關係」連到的報告（前 10）", loc="left", fontsize=12, color=TEXT)

    fig.text(0.01, 0.005, f"資料：docs/literature/data/{a.task}_sources.json、{a.task}_verify.json；類別 A–E 見文獻回顧第 3 節。",
             fontsize=8.5, color=TEXT2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("→", OUT.relative_to(lit.ROOT), f"{OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
