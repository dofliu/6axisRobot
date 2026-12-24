"""F008b 報告資料與媒體：+20 000 步策略的驗證集 200 情境評估、判定、圖與動畫（試驗本體見 scripts/f008b_probe.py）。

--eval：本次的 3 組（refill138k σ／σ'、v1 σ）與續訓前 checkpoint 在驗證集 7000–7199 逐回合評估；其餘組別的逐情境成敗引用
        F008a JSON。續訓前的策略重新評估是為了檢查本容器與 F008a 的評估逐回合相同（不同則不可配對）。
--media：學習曲線、筆數–效果圖、v1 vs 重新收集 138k 的多視角動畫與關節曲線。
無參數：由快取與 JSON 重算判定與容量／時間（不重跑）。

F008_CACHE=<probe 的暫存目錄> PYTHONPATH=.:scripts python3 scripts/f008b_report.py --eval --media
"""

from __future__ import annotations

import json
import sys
from multiprocessing import get_context

import f008_report as A
import matplotlib.pyplot as plt
import numpy as np
from f008_probe import OUT as OUT_A
from f008b_probe import N_DEMO, OUT, TAG, decide, demo_fraction
from qa_t9_boundary import CHAINS

NEW = ("refill138k_s550", "refill138k_s500", "v1_s500")
CITED = ("v1_s550", "refill40k_s550", "refill40k_s500")
RUNS = ("start", "v1_s500", "v1_s550", "refill40k_s500", "refill40k_s550", "refill138k_s500", "refill138k_s550")
SIG = ("s500", "s550")
PAIRS = [(f"{a}_{s}", f"{b}_{s}") for a, b in (("v1", "refill138k"), ("refill40k", "refill138k"), ("v1", "refill40k"))
         for s in SIG] + [("start", f"{r}_{s}") for r in ("refill138k", "refill40k", "v1") for s in SIG]


def evaluate(n: int = 4) -> dict:
    from sixaxis.compare import mcnemar_exact
    from sixaxis.stats import paired_diff_ci, seed_summary, wilson

    fa = json.loads(OUT_A.read_text())["val"]
    assert fa["seeds"] == [A.VAL_SEEDS[0], A.VAL_SEEDS[-1]]
    jobs = [(c, r, i) for c in CHAINS for r in ("start", *NEW) for i in range(0, 200, A.CHUNK)]
    rows: dict = {}
    with get_context("spawn").Pool(n) as pool:
        for c, r, x in pool.imap_unordered(A.eval_job, jobs, chunksize=1):
            rows.setdefault((c, r), []).extend(x)
    out = {"seeds": fa["seeds"], "rates": {}, "pairs": {}, "start_same_as_f008a": {}}
    for (c, r), x in rows.items():
        x.sort(key=lambda e: e["seed"])
        assert [e["seed"] for e in x] == A.VAL_SEEDS
        s = "".join("01"[bool(e["success"])] for e in x)
        k = s.count("1")
        out["rates"].setdefault(c, {})[r] = {"k": k, "rate": k / 200, "wilson": wilson(k, 200), "succ": s}
    for c in CHAINS:
        out["start_same_as_f008a"][c] = out["rates"][c]["start"]["succ"] == fa["rates"][c]["start"]["succ"]
        for r in CITED:
            out["rates"][c][r] = {**fa["rates"][c][r], "cited": OUT_A.name}
    for a, b in PAIRS:
        S = {(c, r): [ch == "1" for ch in out["rates"][c][r]["succ"]] for c in CHAINS for r in (a, b)}
        per = {}
        for c in CHAINS:
            m = mcnemar_exact(S[c, a], S[c, b])
            per[c] = {**m, **paired_diff_ci(m["n10"], m["n01"], 200)}
        m = mcnemar_exact(*(sum((S[c, r] for c in CHAINS), []) for r in (a, b)))
        out["pairs"][f"{a}->{b}"] = {"per_chain": per, "pooled": {**m, **paired_diff_ci(m["n10"], m["n01"], 600)},
                                     "seed_diff": seed_summary([per[c]["diff"] for c in CHAINS])}
    out["means"] = {r: seed_summary([out["rates"][c][r]["rate"] for c in CHAINS]) for r in RUNS}
    return out


def cost(M: dict) -> dict:
    """重新收集 138k 的時間與環境互動成本（一段＝138 000 個訓練步）。"""
    R = [r for c in M["chains"].values() for r in c["runs"].values()]
    w = [r["refill"] for r in R if r["refill"]]
    ms = 1e3 * sum(x["wall_s"] for x in w) / sum(x["transitions"] for x in w)
    step = 1e3 * sum(r["learn_s"] for r in R) / sum(r["n_steps"] for r in R)
    n = [x["transitions"] for x in w]
    return {"refill_ms_per_env_step": ms, "learn_ms_per_step": step, "refill138k_s": 138 * ms,
            "wall_frac": ms / step, "env_frac": 1.0, "refill_n": [min(n), max(n)],
            "refill_success": [min(x["success_rate"] for x in w), max(x["success_rate"] for x in w)]}


COL = {"v1": "#eb6834", "refill40k": "#2a78d6", "refill138k": "#1baf7a", "full": "#666666"}
MK = {"v1": "o", "refill40k": "s", "refill138k": "D", "full": "x"}
NAME = {"v1": "v1 清空緩衝", "refill40k": "重新收集 40k", "refill138k": "重新收集 138k", "full": "全緩衝（QA）"}


def plots(M: dict) -> list[str]:
    fa = json.loads(OUT_A.read_text())["chains"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for a, (c, r) in zip(ax, M["chains"].items(), strict=True):
        a.axhline(r["before_mean"], color="#191919", ls=":", lw=1.2, label="續訓前（最後 2 次平均）")
        q, F, R = fa[c]["qa"], fa[c]["runs"], r["runs"]
        for k, cv, s in (("full", q["curves"]["reset_buf"], "σ"), ("v1", R["v1_s500"]["curve"], "σ"),
                         ("v1", F["v1_s550"]["curve"], "σ'"), ("refill40k", F["refill40k_s500"]["curve"], "σ"),
                         ("refill40k", F["refill40k_s550"]["curve"], "σ'"),
                         ("refill138k", R["refill138k_s500"]["curve"], "σ"),
                         ("refill138k", R["refill138k_s550"]["curve"], "σ'")):
            a.plot([p["dt"] / 1e3 for p in cv], [p["success_rate"] for p in cv], "-" if s == "σ" else "--",
                   marker=MK[k], ms=5, color=COL[k], lw=2.4 if k == "refill138k" else 1.3, label=f"{NAME[k]}，{s}")
        a.set_title(c)
        a.set_xlabel("續訓步數（千步，自 690 000 步起）")
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("評估集成功率（50 回合）")
    ax[0].set_ylim(0, 1)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="lower center", fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(A.MEDIA / f"{TAG}_curves.png", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), width_ratios=(1, 1.45))
    # 左：評估集 D 對示範比例的時間平均（同 σ 的單次執行；小點＝各鏈、大點＝3 鏈平均）
    pts = [("v1", "v1_s500", 0, "v1"), ("buf", "buf20k_s500", 20_000, "存檔 20k"), ("buf", "buf40k_s500", 40_000, "存檔 40k"),
           ("refill40k", "refill40k_s500", 40_000, "收集 40k"), ("refill138k", "refill138k_s500", 138_000, "收集 138k"),
           ("full", "reset_buf_s500", 138_000, "全緩衝")]
    dx = {"存檔 40k": -0.012, "收集 40k": 0.012, "收集 138k": 0.012, "全緩衝": -0.012}
    for col, k, n, lab in pts:
        x = demo_fraction(n, 20_000) + dx.get(lab, 0)
        y = [(c["D"] | c["D_cited"])[k] for c in M["chains"].values()]
        color = COL.get(col, "#8a6d3b")
        ax[0].plot([x] * 3, y, "o", ms=4, color=color, alpha=0.55)
        ax[0].plot(x, np.mean(y), MK.get(col, "^"), ms=9, color=color, mew=2.2)
        ax[0].annotate(lab, (x, np.mean(y)), xytext=(9, 4), textcoords="offset points", fontsize=9, color="#191919")
    ax[0].axhline(0, color="#191919", lw=0.8)
    ax[0].set_xlabel("續訓 20 000 步內批次的示範比例（時間平均，理論；同筆數的兩組左右錯開 0.024）")
    ax[0].set_ylabel("D：續訓後 6 次評估平均 − 續訓前")
    ax[0].set_title("評估集：下降量與示範比例（σ，每點單次執行）", fontsize=10)
    ax[0].set_xlim(0.04, 0.74)
    for i, r in enumerate(RUNS):
        k = r.rsplit("_", 1)[0]
        for j, c in enumerate(CHAINS):
            e = M["val"]["rates"][c][r]
            ax[1].errorbar(i + 0.2 * (j - 1), e["rate"], yerr=[[e["rate"] - e["wilson"][0]], [e["wilson"][1] - e["rate"]]],
                           fmt="os^"[j], color=COL.get(k, "#191919"), ms=6, capsize=2.5, lw=1.3)
        m = M["val"]["means"][r]["mean"]
        ax[1].plot([i - 0.33, i + 0.33], [m, m], color="#191919", lw=1.2)
        ax[1].text(i, 0.045, f"{m:.3f}", ha="center", fontsize=9, color="#191919")
    ax[1].set_xticks(range(len(RUNS)), ["續訓前", "v1\nσ", "v1\nσ'", "收集 40k\nσ", "收集 40k\nσ'", "收集 138k\nσ", "收集 138k\nσ'"],
                     fontsize=9)
    ax[1].set_ylim(0, 1)
    ax[1].set_ylabel("成功率")
    ax[1].set_title("驗證集 200 情境，+20 000 步（○□△＝rand_s0／s1／s2，Wilson 95 %；橫線與數字＝3 鏈平均）", fontsize=10)
    for a in ax:
        a.grid(alpha=0.25, axis="y")
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(A.MEDIA / f"{TAG}_effect.png", dpi=100)
    plt.close(fig)
    return [f"{TAG}_curves.png", f"{TAG}_effect.png"]


if __name__ == "__main__":
    M = json.loads(OUT.read_text())
    if "--eval" in sys.argv:
        M["val"] = evaluate()
    M["cost"], M["n_demo"] = cost(M), N_DEMO
    M["decision"] = decide(M)
    if "--media" in sys.argv:
        M["figures"] = plots(M)
        M["anim"] = A.anim(M, ("v1_s500", "refill138k_s500"), ("v1: buffer cleared", "v3r: 138k refill"),
                           ("v1 清空緩衝", "重新收集 138k"), TAG)
    OUT.write_text(json.dumps(M, indent=1, ensure_ascii=False))
    print("start 同 F008a：", M["val"]["start_same_as_f008a"])
    for c, r in M["val"]["rates"].items():
        print(c, {k: r[k]["rate"] for k in RUNS})
    for k, v in M["val"]["pairs"].items():
        print(k, {q: round(v["pooled"][q], 4) for q in ("diff", "lo", "hi", "p")},
              [round(v["per_chain"][c]["diff"], 3) for c in CHAINS])
    print(json.dumps({"mean": M["mean"], "decision": M["decision"], "cost": M["cost"], "anim": M.get("anim")}, indent=1))
