"""T207c：傳統規劃控制 vs RL 的開發成本、運算成本與「何時用哪一種」結論。

資料來源（皆為實際執行產物）：
* models/*_log.json：所有 RL 訓練組態的學習曲線、步數、牆鐘（`sixaxis.cost.training_ledger`）；
* models/*_best.zip：策略參數量與乘加數（`policy_footprint`）；
* 原始碼：方法專屬邏輯行數（`code_inventory`）；PROGRESS.md：開發執行筆數（`dev_sessions`）；
* docs/test-reports/data/2026-12-02_T207a.json、2026-12-03_T207b.json：標稱指標、逐回合結果與擾動掃描；
* 本腳本另以 20 情境重測每決策步運算時間（`--timing`，同一台機器上傳統 vs RL）。

PYTHONPATH=. python3 scripts/t207c_report.py          # 成本彙整＋計時重測＋圖＋動畫，寫 JSON
PYTHONPATH=. python3 scripts/t207c_report.py --plots  # 讀既有 JSON，只重做圖與動畫
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import cost  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG = "2026-12-03_T207c"
T207A = DATA / "2026-12-02_T207a.json"
T207B = DATA / "2026-12-03_T207b.json"
TASKS = list(C.TASKS)
TLAB = {"reach": "reach", "pick": "pick", "place": "place", "randplace": "rand. place+DR", "obstplace": "obstacle place"}
PHASE2 = ["T101", "T102", "T103", "T104", "T105", "T106", "T107", "T108", "T109", "T110", "T111", "T112"]
TIMING = {"place": ["scripted", "sac_place_demo_s1"], "randplace": ["scripted", "sac_rand_demo_s2"],
          "obstplace": ["planned", "sac_obst_demo_s2"]}
TIMING_SEEDS = list(range(1000, 1020))
DT = 0.05


def _timing_job(args):
    task, name = args
    import torch

    torch.set_num_threads(1)
    env, pol = C.make(task, name)
    out = []
    for s in TIMING_SEEDS:
        r = C.run_compare_episode(task, env, pol, s)
        out.append({k: r[k] for k in ("seed", "success", "ms_mean", "ms_max", "compute_s", "wall_s", "steps")})
    if hasattr(pol, "close"):
        pol.close()
    env.close()
    return task, name, out


def evaluate() -> dict:
    a = json.loads(T207A.read_text())
    b = json.loads(T207B.read_text())
    logs = cost.load_logs()
    ledger = cost.training_ledger(logs)
    progress = (ROOT / "docs" / "PROGRESS.md").read_text()
    sessions = {t: cost.dev_sessions(progress, ids) for t, ids in cost.TASK_IDS.items()}
    sessions_p2 = {t: cost.dev_sessions(progress, [t]) for t in PHASE2}
    foot = {n: cost.policy_footprint(cost.MODELS / f"{n}_best.zip") for t in cost.FINAL for n in cost.FINAL[t]}
    inv = cost.code_inventory()

    # 有效產能與損益平衡成功率（T207a 逐回合結果）
    thr = {}
    for t in TASKS:
        res = a["results"][t]
        trad = C.TRAD[t]
        t_fail = max(r["steps"] for r in res[trad]) * DT  # 逾時長度（max_steps·dt）
        R_ref = cost.effective_throughput(res[trad], DT) / 3600.0
        row = {"trad": trad, "t_fail": t_fail, "methods": {}}
        for m, rr in res.items():
            succ = [r for r in rr if r["success"]]
            tc = float(np.mean([r["t_cycle"] for r in succ])) if succ else None
            row["methods"][m] = {
                "success": len(succ) / len(rr), "t_cycle_succ": tc,
                "throughput_h": cost.effective_throughput(rr, DT),
                "p_break_even": (cost.break_even_success(tc, R_ref, t_fail) if (tc and m != trad) else None),
            }
        # 混合：最佳 RL 先做、失敗退回傳統（逾時偵測／1 s 內偵測兩種假設）
        best = max((m for m in res if m != trad), key=lambda m: row["methods"][m]["throughput_h"])
        row["hybrid"] = {"primary": best,
                         "timeout": cost.hybrid_throughput(res[best], res[trad], DT),
                         "detect_1s": cost.hybrid_throughput(res[best], res[trad], DT, detect_s=1.0)}
        thr[t] = row

    # 運算時間重測
    t0 = time.perf_counter()
    jobs = [(t, n) for t in TIMING for n in TIMING[t]]
    with Pool(min(4, len(jobs))) as pool:
        tim = pool.map(_timing_job, jobs)
    timing = {}
    for t, n, out in tim:
        ms = [o["ms_mean"] for o in out]
        timing.setdefault(t, {})[n] = {
            "n": len(out), "ms_mean": float(np.mean(ms)), "ms_max": float(max(o["ms_max"] for o in out)),
            "compute_s_mean": float(np.mean([o["compute_s"] for o in out])),
            "wall_s_mean": float(np.mean([o["wall_s"] for o in out])),
            "compute_frac": float(np.sum([o["compute_s"] for o in out]) / np.sum([o["wall_s"] for o in out])),
            "t207a_ms_mean": float(np.mean([r["ms_mean"] for r in a["results"][t][n] if r["seed"] in TIMING_SEEDS])),
            "t207a_ms_max": float(max(r["ms_max"] for r in a["results"][t][n] if r["seed"] in TIMING_SEEDS)),
            "success_same": int(sum(o["success"] == r["success"] for o, r in
                                    zip(out, [r for r in a["results"][t][n] if r["seed"] in TIMING_SEEDS]))),
        }
    timing_s = time.perf_counter() - t0

    # 學習曲線（最終採用模型＋所有組態的 best 對牆鐘）
    curves = {n: [{"timesteps": c["timesteps"], "wall_s": c["wall_s"], "success_rate": c["success_rate"]}
                  for c in lg["curve"]] for n, lg in logs.items()}

    return {"tag": TAG, "code": inv, "ledger": {t: {k: v for k, v in L.items()} for t, L in ledger.items()},
            "sessions": sessions, "sessions_phase2": sessions_p2, "footprint": foot,
            "throughput": thr, "timing": timing, "timing_s": timing_s, "curves": curves,
            "t207a_summary": {t: {m: {k: s[k] for k in ("success_rate", "wilson", "t_cycle_mean", "acc_mm_mean",
                                                        "tau_max_mean", "E_cycle_mean", "ms_mean", "ms_max")}
                                  for m, s in a["summary"][t].items()} for t in TASKS},
            "t207a_rl_group": {t: a["rl_group"][t]["success_rate"] for t in TASKS},
            "t207b_boundary50": b["boundary50"],
            "t207b_group": {t: {g: {c: v["mean"] for c, v in gv.items()} for g, gv in b["group"][t].items()}
                            for t in b["group"]},
            "t207b_physics": b["physics"]}


# ---------------------------------------------------------------- 圖
def plots(d: dict):
    MEDIA.mkdir(parents=True, exist_ok=True)
    L = d["ledger"]
    x = np.arange(len(TASKS))

    # 1. 成本 vs 成效
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    ax[0].bar(x - 0.2, [d["code"][t]["trad_total"] for t in TASKS], 0.4, label="traditional (policy [+ T110 planner])",
              color="#2a6fb0")
    ax[0].bar(x + 0.2, [d["code"][t]["rl_total"] for t in TASKS], 0.4, label="RL (train infra + demo policy)",
              color="#d9822b")
    ax[0].set_xticks(x, [TLAB[t] for t in TASKS], rotation=20)
    ax[0].set_ylabel("method-specific logical SLOC")
    ax[0].set_title("Development: code")
    ax[0].legend(fontsize=8)
    ax[1].bar(x - 0.2, [L[t]["all"]["core_h"] for t in TASKS], 0.4, label="all RL configs tried", color="#d9822b")
    ax[1].bar(x + 0.2, [L[t]["final"]["core_h"] for t in TASKS], 0.4, label="adopted models only", color="#f2c38f")
    ax[1].set_xticks(x, [TLAB[t] for t in TASKS], rotation=20)
    ax[1].set_ylabel("training CPU core-hours (traditional: 0)")
    ax[1].set_title("Development: training compute")
    ax[1].legend(fontsize=8)
    s = d["t207a_summary"]
    trad = [s[t][C.TRAD[t]]["success_rate"] * 100 for t in TASKS]
    rl_best = [max(v["success_rate"] for m, v in s[t].items() if m != C.TRAD[t]) * 100 for t in TASKS]
    ax[2].bar(x - 0.2, trad, 0.4, label="traditional", color="#2a6fb0")
    ax[2].bar(x + 0.2, rl_best, 0.4, label="best RL model", color="#d9822b")
    ax[2].set_xticks(x, [TLAB[t] for t in TASKS], rotation=20)
    ax[2].set_ylabel("success on 200 test scenarios [%]")
    ax[2].set_title("Outcome (T207a nominal)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_cost.png", dpi=110)
    plt.close(fig)

    # 2. 有效產能
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    th = d["throughput"]
    tr = [th[t]["methods"][th[t]["trad"]]["throughput_h"] for t in TASKS]
    best = [max(v["throughput_h"] for m, v in th[t]["methods"].items() if m != th[t]["trad"]) for t in TASKS]
    hyb = [th[t]["hybrid"]["timeout"]["throughput_h"] for t in TASKS]
    ax.bar(x - 0.27, tr, 0.27, label="traditional", color="#2a6fb0")
    ax.bar(x, best, 0.27, label="best RL model", color="#d9822b")
    ax.bar(x + 0.27, hyb, 0.27, label="RL first, traditional fallback (reset assumed)", color="#7a9a3a")
    for i, t in enumerate(TASKS):
        ax.text(i, best[i], f"{best[i] / tr[i]:.2f}x", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.27, hyb[i], f"{hyb[i] / tr[i]:.2f}x", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [TLAB[t] for t in TASKS])
    ax.set_ylabel("successful parts per hour (failure = full episode)")
    ax.set_title("Effective throughput = 3600·Σsuccess / Σepisode time (T207a, 200 scenarios)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_throughput.png", dpi=110)
    plt.close(fig)

    # 3. 學習曲線 vs 牆鐘（最終採用模型），傳統成功率為水平線
    fig, axs = plt.subplots(1, 5, figsize=(17, 3.6), sharey=True)
    for a_, t in zip(axs, TASKS):
        for n in cost.FINAL[t]:
            c = d["curves"][n]
            a_.plot([e["wall_s"] / 3600 for e in c], [e["success_rate"] * 100 for e in c], lw=1.3, label=n)
        a_.axhline(s[t][C.TRAD[t]]["success_rate"] * 100, color="k", ls="--", lw=1, label="traditional")
        a_.set_title(TLAB[t])
        a_.set_xlabel("training wall-clock [core-h]")
        a_.legend(fontsize=6, loc="lower right")
    axs[0].set_ylabel("eval success [%]")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_curves.png", dpi=110)
    plt.close(fig)


def animate(d: dict):
    """動畫：五任務學習曲線隨累計訓練牆鐘展開（傳統為虛線，訓練成本 0）。"""
    s = d["t207a_summary"]
    tmax = max(max(e["wall_s"] for e in d["curves"][n]) for t in TASKS for n in cost.FINAL[t]) / 3600
    frames = []
    n_f = 60
    for k in range(n_f + 1):
        tc = tmax * k / n_f
        fig, axs = plt.subplots(1, 5, figsize=(12.8, 3.2), sharey=True, dpi=80)
        for a_, t in zip(axs, TASKS):
            for n in cost.FINAL[t]:
                c = [e for e in d["curves"][n] if e["wall_s"] / 3600 <= tc]
                a_.plot([e["wall_s"] / 3600 for e in c], [e["success_rate"] * 100 for e in c], lw=1.4)
            a_.axhline(s[t][C.TRAD[t]]["success_rate"] * 100, color="k", ls="--", lw=1)
            a_.set_xlim(0, tmax)
            a_.set_ylim(-3, 103)
            a_.set_title(TLAB[t], fontsize=9)
            a_.set_xlabel("core-h", fontsize=8)
        axs[0].set_ylabel("eval success [%]")
        fig.suptitle(f"RL learning vs traditional (dashed) — training time {tc:4.2f} h", fontsize=10)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    frames += [frames[-1]] * 15
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=12, quality=7, macro_block_size=8)
    imageio.mimsave(MEDIA / f"{TAG}.gif", frames[::2], duration=1 / 6, loop=0)


def main():
    path = DATA / f"{TAG}.json"
    if "--plots" in sys.argv:
        d = json.loads(path.read_text())
    else:
        d = evaluate()
        path.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    plots(d)
    animate(d)
    print("wrote", path)


if __name__ == "__main__":
    main()
