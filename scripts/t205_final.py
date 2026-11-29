"""T205 最終：DR／無 DR 各 3 種子、等訓練預算（≈ 70 分鐘/組）的交叉評估、統計與輪次比較，並選定 models/T205_best.txt。

沿用 scripts/t205_seeds.py 的評估管線（200 組 DR 測試任務＋同種子 200 組標稱任務、Wilson 區間、種子間平均 ± 標準差、
t 區間、Welch 檢定、分組成功率、動畫），另外加入：
* 輪次比較：第二輪（兩組皆 ≈ 35 分鐘，data/2026-11-28_T205_seeds.json）→ 最終（兩組皆 ≈ 70 分鐘）的逐種子配對差；
* 2 × 2 交叉表（訓練 DR/無 DR × 評估 DR/標稱）與交互作用
  I = (DR − 無 DR)_DR 環境 − (DR − 無 DR)_標稱 環境（逐種子對應 s0/s1/s2 計算，再取平均 ± 標準差）；
* 重現檢查：DR 三模型自第三輪後未再訓練，本次評估與 data/2026-11-29_T205_round3.json 逐回合比對；
* 最佳模型：DR 組中 DR 測試成功率最高者，門檻 = floor(10·rate − 1.5)/10（同 t205_report.py 規則）寫入 models/T205_best.txt。

PYTHONPATH=. python3 scripts/t205_final.py          # 評估＋圖＋動畫＋寫 T205_best.txt
PYTHONPATH=. python3 scripts/t205_final.py --anim   # 讀既有 JSON，只重做圖與動畫
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import t205_report as R  # noqa: E402
import t205_seeds as S  # noqa: E402

from sixaxis.rltrain import MODELS  # noqa: E402
from sixaxis.stats import seed_summary  # noqa: E402

TAG = "2026-11-29_T205_final"
S.TAG = TAG  # t205_seeds 的 plots/anim 以模組全域 TAG 命名輸出
R2 = R.DATA / "2026-11-28_T205_seeds.json"
R3 = R.DATA / "2026-11-29_T205_round3.json"


def extend(M):
    P2 = json.loads(R2.read_text(encoding="utf-8"))
    P3 = json.loads(R3.read_text(encoding="utf-8"))
    Mo = M["models"]
    E = {"rounds": {}, "delta_vs_r2": {}, "interaction": None, "repro_r3": {}}
    for g, ns in S.GROUPS.items():
        for kind in S.ENVS:
            E["rounds"][f"{g}:{kind}"] = {
                "r2": P2["groups"][g][f"{kind}:success_rate"],
                "final": M["groups"][g][f"{kind}:success_rate"],
                "r2_wall_min": [P2["train"][n]["wall_s"] / 60 for n in ns],
                "final_wall_min": [M["train"][n]["wall_s"] / 60 for n in ns],
                "r2_steps": [P2["train"][n]["timesteps"] for n in ns],
                "final_steps": [M["train"][n]["timesteps"] for n in ns],
            }
            E["delta_vs_r2"][f"{g}:{kind}"] = seed_summary(
                [Mo[n][kind]["success_rate"] - P2["models"][n][kind]["success_rate"] for n in ns])
    adv = {kind: [Mo[a][kind]["success_rate"] - Mo[b][kind]["success_rate"]
                  for a, b in zip(S.GROUPS["DR"], S.GROUPS["noDR"], strict=True)] for kind in S.ENVS}
    E["dr_advantage_paired"] = {kind: seed_summary(v) for kind, v in adv.items()}
    E["interaction"] = seed_summary([x - y for x, y in zip(adv["test"], adv["test_nodr"], strict=True)])
    for n in S.GROUPS["DR"]:
        out = {}
        for kind in S.ENVS:
            a = {r["seed"]: r["success"] for r in M["per_episode"][n][kind]}
            b = {r["seed"]: r["success"] for r in P3["per_episode"][n][kind]}
            out[kind] = {"same_episodes": int(sum(a[s] == b[s] for s in a)), "n": len(a),
                         "rate_now": Mo[n][kind]["success_rate"], "rate_r3": P3["models"][n][kind]["success_rate"]}
        E["repro_r3"][n] = out
    # 不同評估方式下的最佳點：50 組評估集最佳 checkpoint 何時出現
    E["best_ckpt"] = {n: {"timesteps": M["train"][n]["best"]["timesteps"],
                          "eval_success": M["train"][n]["best"]["success_rate"],
                          "final_eval_success": M["train"][n]["final"]["success_rate"],
                          "last5_mean": float(np.mean([c["success_rate"] for c in M["train"][n]["curve"][-5:]]))}
                      for ns in S.GROUPS.values() for n in ns}
    best = max(S.GROUPS["DR"], key=lambda n: (Mo[n]["test"]["success_rate"], Mo[n]["test"]["return_mean"]))
    thr = max(0.0, np.floor(10 * Mo[best]["test"]["success_rate"] - 1.5) / 10)
    first20 = [r["success"] for r in M["per_episode"][best]["test"] if r["seed"] < 1020]
    E["best"] = {"model": best, "threshold": float(thr), "rate_first20": float(np.mean(first20))}
    (MODELS / "T205_best.txt").write_text(f"{best} {thr:.1f}\n", encoding="utf-8")
    M["final"] = E


def plot_rounds(M):
    E = M["final"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for j, kind in enumerate(S.ENVS):
        for g, ns in S.GROUPS.items():
            R_ = E["rounds"][f"{g}:{kind}"]
            for i, n in enumerate(ns):
                x = [R_["r2_wall_min"][i], R_["final_wall_min"][i]]
                y = [100 * R_["r2"]["values"][i], 100 * R_["final"]["values"][i]]
                ax[j].plot(x, y, "o-", color=S.GCOL[g], alpha=0.45, lw=0.8)
            xm = [np.mean(R_["r2_wall_min"]), np.mean(R_["final_wall_min"])]
            ym = [100 * R_["r2"]["mean"], 100 * R_["final"]["mean"]]
            ax[j].errorbar(xm, ym, yerr=[100 * R_["r2"]["std"], 100 * R_["final"]["std"]], fmt="s-", ms=7,
                           color=S.GCOL[g], lw=2.2, capsize=4, label=f"trained {g}: mean ± std (thin: seeds)")
        ax[j].axhline(100 * M["models"]["scripted"][kind]["success_rate"], color="k", ls="--", lw=1,
                      label="scripted FSM")
        ax[j].set_title(f"evaluated on {S.ENVS[kind]} (200 tasks)", fontsize=10)
        ax[j].set_xlabel("training wall time [min] (1 CPU core per run)")
        ax[j].set_ylim(0, 105)
        ax[j].legend(fontsize=8, loc="lower right")
    ax[0].set_ylabel("success [%]")
    fig.suptitle("T205 equal-budget comparison: round 2 (~35 min) → final (~70 min)", fontsize=11)
    fig.tight_layout()
    fig.savefig(R.MEDIA / f"{TAG}_rounds.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    path = R.DATA / f"{TAG}.json"
    if "--anim" in sys.argv:
        M = json.loads(path.read_text(encoding="utf-8"))
    else:
        M = S.collect()
        extend(M)
    S.plots(M)
    plot_rounds(M)
    S.anim(M)
    path.write_text(json.dumps(M, ensure_ascii=False, indent=1), encoding="utf-8")
    for n, v in M["models"].items():
        print(n, {k: (round(v[k]["success_rate"], 3), [round(x, 3) for x in v[k]["wilson"]]) for k in S.ENVS})
    for g, G in M["groups"].items():
        print(g, {k: (round(G[k]["mean"], 3), G[k]["std"] and round(G[k]["std"], 3), G[k]["ci"]) for k in G
                  if k.endswith("success_rate") or k.startswith("gap")})
    E = M["final"]
    print("welch", M["welch"])
    print("delta_vs_r2", {k: (round(v["mean"], 3), round(v["std"], 3)) for k, v in E["delta_vs_r2"].items()})
    print("adv", {k: (round(v["mean"], 3), round(v["std"], 3)) for k, v in E["dr_advantage_paired"].items()},
          "interaction", round(E["interaction"]["mean"], 3), round(E["interaction"]["std"], 3))
    print("repro", E["repro_r3"])
    print("best", E["best"], "anim", M["anim"], "runtime", M["runtime_s"])
