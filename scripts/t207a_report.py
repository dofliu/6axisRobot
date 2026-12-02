"""T207a：傳統規劃控制 vs RL 策略——同一組 200 測試情境（種子 1000–1199）、統一指標的標稱條件比較。

五個任務（reach／pick／place／randplace(DR)／obstplace）× 傳統基準與已訓練 RL 模型，以 `sixaxis.compare`
的 `run_compare_episode` 量測成功率（Wilson）、碰撞、週期時間、放置精度、最大力矩使用率、逐子步能耗 ∫|τ·q̇|dt、
每決策步運算時間；配對統計（McNemar、配對 t／Wilcoxon）；與過去各任務報告的逐回合成敗一致性檢查；
圖表、關節曲線（place 任務 seed 1000）與三任務 × 兩方法動畫。

PYTHONPATH=. python3 scripts/t207a_report.py          # 評估（4 行程）＋圖＋動畫，寫 JSON
PYTHONPATH=. python3 scripts/t207a_report.py --plots  # 讀既有 JSON，只重做圖、曲線與動畫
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
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis.stats import seed_summary, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG = "2026-12-02_T207a"
CHUNK = 50

PRIOR = {  # 各任務原報告的逐回合結果（同一組種子 1000–1199）
    "reach": ("2026-11-23_T202_metrics.json", None),
    "pick": ("2026-11-24_T203_metrics.json", None),
    "place": ("2026-11-26_T204_metrics.json", None),
    "randplace": ("2026-11-29_T205_final.json", "test"),
    "obstplace": ("2026-12-01_T206b.json", None),
}
PRIOR_TRAD_OBST = "2026-11-30_T206a.json"  # planned 基準在 T206a 的 results
TLAB = {"reach": "reach (T201/T202)", "pick": "pick (T203)", "place": "place (T204)",
        "randplace": "rand. place + DR (T205)", "obstplace": "obstacle place (T206)"}
TRAD_LAB = {"planner_joint": "IK + quintic", "scripted": "scripted FSM", "planned": "T110 RRT* + FSM"}


def _job(args):
    task, name, seeds = args
    import torch

    torch.set_num_threads(1)
    env, pol = C.make(task, name)
    out = [C.run_compare_episode(task, env, pol, s) for s in seeds]
    if hasattr(pol, "close"):
        pol.close()
    env.close()
    return task, name, out


def prior_success(task, name):
    f, kind = PRIOR[task]
    if task == "obstplace" and name == "planned":
        f, kind = PRIOR_TRAD_OBST, None
    d = json.loads((DATA / f).read_text(encoding="utf-8"))
    pe = d.get("per_episode") or d.get("results")
    if name not in pe:
        return None
    v = pe[name][kind] if kind else pe[name]
    return {r["seed"]: bool(r["success"]) for r in v}


def evaluate():
    t0 = time.time()
    jobs = []
    for task in C.TASKS:
        for name in [C.TRAD[task], *C.RL_MODELS[task]]:
            for i in range(0, len(C.SEEDS), CHUNK):
                jobs.append((task, name, C.SEEDS[i:i + CHUNK]))
    # 規劃器回合最慢，先排
    jobs.sort(key=lambda j: j[1] != "planned")
    res: dict = {}
    with Pool(4) as pool:
        for task, name, out in pool.imap_unordered(_job, jobs):
            res.setdefault(task, {}).setdefault(name, []).extend(out)
            print(f"{time.time() - t0:7.1f}s {task:10s} {name:20s} +{len(out)}", flush=True)
    for task in res:
        for name in res[task]:
            res[task][name].sort(key=lambda r: r["seed"])
    M = {"tag": TAG, "seeds": [C.SEEDS[0], C.SEEDS[-1]], "trad": C.TRAD, "rl_models": C.RL_MODELS,
         "results": res, "runtime_s": time.time() - t0}
    analyse(M)
    return M


def analyse(M):
    res = M["results"]
    M["summary"], M["paired"], M["rl_group"], M["repro"] = {}, {}, {}, {}
    for task in C.TASKS:
        tr = C.TRAD[task]
        M["summary"][task] = {n: C.summarize(v) for n, v in res[task].items()}
        M["paired"][task] = {n: C.paired_stats(res[task][tr], res[task][n]) for n in C.RL_MODELS[task]}
        ns = C.RL_MODELS[task]
        S = M["summary"][task]
        grp = {}
        for key in ("success_rate", "collision_rate", "t_cycle_mean", "acc_mm_mean", "tau_max_mean",
                    "E_cycle_mean", "ms_mean"):
            vals = [S[n][key] for n in ns if S[n][key] is not None]
            grp[key] = seed_summary(vals) if vals else None
        k = sum(S[n]["k"] for n in ns)
        nn = sum(S[n]["n"] for n in ns)
        grp["pooled_wilson"] = wilson(k, nn)
        grp["pooled_k"], grp["pooled_n"] = k, nn
        M["rl_group"][task] = grp
        rep = {}
        for n in [tr, *ns]:
            prev = prior_success(task, n)
            if prev is None:
                rep[n] = None
                continue
            now = {r["seed"]: r["success"] for r in res[task][n]}
            same = sum(now[s] == prev[s] for s in now if s in prev)
            rep[n] = {"same": int(same), "n": len(now), "rate_now": float(np.mean(list(now.values()))),
                      "rate_prior": float(np.mean([prev[s] for s in now if s in prev]))}
        M["repro"][task] = rep
    # 能耗：逐子步積分 vs T206a 每控制週期近似
    ob = [r for n in res["obstplace"] for r in res["obstplace"][n]]
    a = np.array([r["E_ep"] for r in ob])
    b = np.array([r["E_ep_t206a"] for r in ob])
    M["energy_check"] = {"n": len(ob), "ratio_mean": float(np.mean(b / np.maximum(a, 1e-9))),
                         "ratio_p05": float(np.percentile(b / np.maximum(a, 1e-9), 5)),
                         "ratio_p95": float(np.percentile(b / np.maximum(a, 1e-9), 95)),
                         "corr": float(np.corrcoef(a, b)[0, 1])}


# ---------------------------------------------------------------- 圖
def methods(task):
    return [C.TRAD[task], *C.RL_MODELS[task]]


def col(task, n):
    if n == C.TRAD[task]:
        return "#333333"
    i = C.RL_MODELS[task].index(n)
    return ["#c0392b", "#e8a33d", "#1f6fb4", "#6aa9de"][i]


def short(task, n):
    if n == C.TRAD[task]:
        return TRAD_LAB[n]
    return n.replace("_best", "").replace("sac_", "SAC ").replace("ppo_", "PPO ")


def figures(M):
    S = M["summary"]
    fig, ax = plt.subplots(1, 5, figsize=(19, 4.2), sharey=True)
    for j, task in enumerate(C.TASKS):
        ns = methods(task)
        for i, n in enumerate(ns):
            s = S[task][n]
            lo, hi = s["wilson"]
            ax[j].bar(i, 100 * s["success_rate"], color=col(task, n))
            ax[j].errorbar(i, 100 * s["success_rate"], yerr=[[max(0.0, 100 * (s["success_rate"] - lo))],
                                                             [max(0.0, 100 * (hi - s["success_rate"]))]], color="k", capsize=3)
        ax[j].set_xticks(range(len(ns)), [short(task, n) for n in ns], rotation=35, ha="right", fontsize=8)
        ax[j].set_title(TLAB[task], fontsize=10)
        ax[j].grid(axis="y", alpha=0.3)
    ax[0].set_ylabel("success rate on 200 test scenarios [%] (Wilson 95 % CI)")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_success.png", dpi=110)
    plt.close(fig)

    keys = [("t_cycle", "cycle time to success [s]"), ("E_cycle", "energy ∫|τ·q̇|dt to success [J]"),
            ("tau_max", "max torque usage max|τ|/τ_max"), ("acc_mm", "final accuracy [mm]"),
            ("ms_mean", "compute per decision [ms]")]
    fig, ax = plt.subplots(len(keys), 5, figsize=(19, 3.0 * len(keys)))
    for j, task in enumerate(C.TASKS):
        ns = methods(task)
        for i, (k, lab) in enumerate(keys):
            data = []
            for n in ns:
                rr = M["results"][task][n]
                if k in ("tau_max", "ms_mean"):
                    v = [r[k] for r in rr]
                else:
                    v = [r[k] for r in rr if r["success"] and r[k] is not None]
                data.append(v if v else [np.nan])
            bp = ax[i, j].boxplot(data, showfliers=False, patch_artist=True)
            for p, n in zip(bp["boxes"], ns, strict=True):
                p.set_facecolor(col(task, n))
                p.set_alpha(0.55)
            if k == "ms_mean":
                ax[i, j].set_yscale("log")
            ax[i, j].set_xticks(range(1, len(ns) + 1), [short(task, n) for n in ns] if i == len(keys) - 1 else
                                [""] * len(ns), rotation=35, ha="right", fontsize=7)
            ax[i, j].grid(alpha=0.3)
            if j == 0:
                ax[i, j].set_ylabel(lab, fontsize=8)
            if i == 0:
                ax[i, j].set_title(TLAB[task], fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_metrics.png", dpi=100)
    plt.close(fig)

    # 配對散佈：兩者皆成功的情境，RL（最佳）vs 傳統 的週期時間與能耗
    fig, ax = plt.subplots(2, 5, figsize=(19, 7))
    for j, task in enumerate(C.TASKS):
        tr = C.TRAD[task]
        A = {r["seed"]: r for r in M["results"][task][tr]}
        for n in C.RL_MODELS[task]:
            B = {r["seed"]: r for r in M["results"][task][n]}
            both = [s for s in A if A[s]["success"] and B[s]["success"]]
            for i, k in enumerate(("t_cycle", "E_cycle")):
                ax[i, j].scatter([A[s][k] for s in both], [B[s][k] for s in both], s=7, alpha=0.6,
                                 color=col(task, n), label=f"{short(task, n)} (n={len(both)})")
        for i, k in enumerate(("cycle time [s]", "energy [J]")):
            lim = ax[i, j].get_xlim() + ax[i, j].get_ylim()
            lo, hi = min(lim), max(lim)
            ax[i, j].plot([lo, hi], [lo, hi], "k--", lw=0.8)
            ax[i, j].set_xlabel(f"{TRAD_LAB[tr]}: {k}", fontsize=8)
            ax[i, j].set_ylabel(f"RL: {k}", fontsize=8)
            ax[i, j].grid(alpha=0.3)
            ax[i, j].legend(fontsize=6)
        ax[0, j].set_title(TLAB[task], fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_paired.png", dpi=100)
    plt.close(fig)


def curves(M, seed=1000):
    """place 任務同一情境：傳統 FSM vs 最佳 RL（T204_best）的關節角／速度／力矩／物件-目標誤差。"""
    from sixaxis.rlplace import run_place_episode

    best = (ROOT / "models" / "T204_best.txt").read_text().split()[0]
    logs = {}
    for n in ("scripted", best):
        env, pol = C.make("place", n)
        r = run_place_episode(env, pol, seed, record=True)
        logs[n] = (r, r["log"])
        env.close()
    fig, ax = plt.subplots(4, 2, figsize=(13, 10), sharex=True)
    for j, n in enumerate(logs):
        r, L = logs[n]
        t = L["t"]
        ax[0, j].plot(t, L["q"])
        ax[1, j].plot(t, L["qd"])
        ax[2, j].plot(t, L["tau"])
        ax[3, j].plot(t, 1e3 * np.asarray(L["e_goal"]), color="k")
        ax[0, j].set_title(f"{short('place', n)} | seed {seed} | success={r['success']} "
                           f"t_succ={r['t_success']}", fontsize=9)
        for i, lab in enumerate(("q [rad]", "q̇ [rad/s]", "τ [N·m]", "|p_obj − goal| [mm]")):
            ax[i, j].set_ylabel(lab)
            ax[i, j].grid(alpha=0.3)
        ax[3, j].set_xlabel("t [s]")
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_curves.png", dpi=100)
    plt.close(fig)
    return {n: {"success": logs[n][0]["success"], "t_success": logs[n][0]["t_success"]} for n in logs}


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 16], fill=(20, 24, 30))
    d.text((5, 2), text, fill=(240, 240, 240))
    return np.asarray(im)


def anim(M):
    """3 任務（place／randplace／obstplace）× 上：傳統、下：最佳 RL，同一情境（各任務第一個兩者皆成功的種子）。"""
    from sixaxis.rlobst import run_obst_episode
    from sixaxis.rlplace import run_place_episode

    best = {"place": (ROOT / "models" / "T204_best.txt").read_text().split()[0],
            "randplace": (ROOT / "models" / "T205_best.txt").read_text().split()[0],
            "obstplace": (ROOT / "models" / "T206_best.txt").read_text().split()[0]}
    size = (320, 240)
    cols, seeds = [], {}
    for task in ("place", "randplace", "obstplace"):
        tr = C.TRAD[task]
        A = {r["seed"]: r["success"] for r in M["results"][task][tr]}
        B = {r["seed"]: r["success"] for r in M["results"][task][best[task]]}
        seed = next((s for s in sorted(A) if A[s] and B[s]), C.SEEDS[0])
        seeds[task] = seed
        rows = []
        for n in (tr, best[task]):
            env, pol = C.make(task, n, render_mode="rgb_array", render_size=size)
            run = run_obst_episode if task == "obstplace" else run_place_episode
            r = run(env, pol, seed, frames=True, frame_every=2)
            tag = "success" if r["success"] else ("COLLISION" if r["collision"] else "fail")
            who = "TRAD " + TRAD_LAB[tr] if n == tr else "RL " + short(task, n)
            rows.append([label(f, f"{task} s{seed} | {who} | t={2 * k * env.dt_c:.1f}s | {tag}")
                         for k, f in enumerate(r["frames"])])
            if hasattr(pol, "close"):
                pol.close()
            env.close()
        cols.append(rows)
    n = max(len(c) for col_ in cols for c in col_)

    def at(c, k):
        return c[min(k, len(c) - 1)]

    frames = [np.concatenate([np.concatenate([at(c[0], k), at(c[1], k)], axis=0) for c in cols], axis=1)
              for k in range(n)]
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, quality=7)
    small = [f[::2, ::2] for f in frames[::2]]
    imageio.mimsave(MEDIA / f"{TAG}.gif", small, duration=0.2, loop=0)
    for nm, idx in (("start", 0), ("mid", len(frames) // 2), ("end", len(frames) - 1)):
        imageio.imwrite(MEDIA / f"{TAG}_{nm}.png", frames[idx])
    return {"frames": len(frames), "seeds": seeds, "best": best}


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{TAG}.json"
    if "--plots" in sys.argv:
        M = json.loads(path.read_text(encoding="utf-8"))
    else:
        M = evaluate()
        path.write_text(json.dumps(M, indent=1, ensure_ascii=False), encoding="utf-8")
    figures(M)
    M["demo"] = curves(M)
    M["anim"] = anim(M)
    path.write_text(json.dumps(M, indent=1, ensure_ascii=False), encoding="utf-8")
    for task in C.TASKS:
        for n, s in M["summary"][task].items():
            print(f"{task:10s} {n:20s} succ={s['success_rate']:.3f} coll={s['collision_rate']:.3f} "
                  f"tc={s['t_cycle_mean']} acc={s['acc_mm_mean']} tau={s['tau_max_mean']:.3f} "
                  f"E={s['E_cycle_mean']} ms={s['ms_mean']:.3f}")
    print(json.dumps({"repro": M["repro"], "energy_check": M["energy_check"], "runtime_s": M["runtime_s"]},
                     indent=1))


if __name__ == "__main__":
    main()
