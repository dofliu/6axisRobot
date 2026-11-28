"""T205 第三輪（續訓 DR 三種子）：評估續訓後 DR 模型，並與第二輪（等預算 ≈ 35 分鐘）數值配對比較。

第三輪只續訓 DR 三組（sac_rand_demo_s0/1/2，再 ≈ 35 分鐘，總預算 ≈ 70 分鐘）；無 DR 三組留待下一輪續訓，
因此本輪「DR vs 無 DR」為**不等預算**，只作參考，正式交叉評估待兩邊同為 ≈ 70 分鐘後以 t205_seeds.py 重做。

* 各 DR 模型（best checkpoint，50 組評估集選出）在 200 組 DR 測試任務（種子 1000–1199）與 200 組標稱任務評估；
  成功率附 Wilson 95 % 區間；種子間平均 ± 標準差與 t 區間（sixaxis/stats.py）；
* 第三輪 − 第二輪的逐種子配對差（同模型名、同測試種子）；
* 學習曲線（DR 三種子延伸、標出第二輪結束步數；無 DR 三種子第二輪曲線）；
* 動畫：DR 最佳模型在 |Δ₀| 最大的成功 DR 測試任務（兩視角），與該回合時間序列。

PYTHONPATH=. python3 scripts/t205_round3.py          # 評估＋圖＋動畫
PYTHONPATH=. python3 scripts/t205_round3.py --anim   # 讀既有 JSON，只重做圖與動畫
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import t205_report as R  # noqa: E402
import t205_seeds as S  # noqa: E402
from PIL import Image  # noqa: E402
from t201_report import label  # noqa: E402

from sixaxis.rltrain import MODELS  # noqa: E402
from sixaxis.stats import seed_summary, welch  # noqa: E402

TAG = "2026-11-29_T205"
PREV = R.DATA / "2026-11-28_T205_seeds.json"
DR = S.GROUPS["DR"]
NODR = S.GROUPS["noDR"]
KEYS = ("success_rate", "ever_success", "place_rate", "grasp_rate", "collision_rate", "drop_rate",
        "e_xy_succ_mean_mm", "t_success_mean", "tau_ratio_max")


def collect():
    t0 = time.time()
    P = json.loads(PREV.read_text(encoding="utf-8"))
    jobs = [(n, kind) for n in DR for kind in S.ENVS]
    with Pool(4) as pool:
        out = pool.map(R.job, jobs)
    M = {"models": {}, "per_episode": {}, "by": {}, "train": {}, "prev_train": {}}
    for name, kind, res in out:
        M["models"].setdefault(name, {})[kind] = S.model_stats(res)
        M["per_episode"].setdefault(name, {})[kind] = [{k: r[k] for k in ("seed", "success", "t_success")}
                                                       for r in res]
        if kind == "test":
            M["by"][name] = R.breakdown(res)
    G = {}
    for kind in S.ENVS:
        for key in KEYS:
            G[f"{kind}:{key}"] = seed_summary([M["models"][n][kind][key] for n in DR])
            G[f"prev_{kind}:{key}"] = P["groups"]["DR"][f"{kind}:{key}"]
            G[f"nodr_{kind}:{key}"] = P["groups"]["noDR"][f"{kind}:{key}"]
        G[f"delta_{kind}"] = seed_summary([M["models"][n][kind]["success_rate"] - P["models"][n][kind]["success_rate"]
                                           for n in DR])
        G[f"welch_vs_nodr_r2_{kind}"] = welch([M["models"][n][kind]["success_rate"] for n in DR],
                                              [P["models"][n][kind]["success_rate"] for n in NODR])
    G["gap_nominal_minus_dr"] = seed_summary([M["models"][n]["test_nodr"]["success_rate"]
                                              - M["models"][n]["test"]["success_rate"] for n in DR])
    V = {key: np.array([[np.nan if v is None else v for v in M["by"][n][key]["success"]] for n in DR])
         for key in R.BINS}
    G["by"] = {key: np.nanmean(v, axis=0).tolist() for key, v in V.items()}
    G["by_std"] = {key: np.nanstd(v, axis=0, ddof=1).tolist() for key, v in V.items()}
    G["by_prev"] = P["groups"]["DR"]["by"]
    G["by_nodr"] = P["groups"]["noDR"]["by"]
    M["group"] = G
    M["prev_models"] = {n: P["models"][n] for n in DR + NODR}
    M["scripted"] = P["models"]["scripted"]
    M["bin_count"] = P["bin_count"]
    M["bins"] = P["bins"]
    for n in DR + NODR:
        lg = json.loads((MODELS / f"{n}_log.json").read_text())
        cv = lg["curve"]
        M["train"][n] = {"timesteps": lg["timesteps"], "wall_s": lg["wall_s"], "best": lg["best"], "final": cv[-1],
                         "n_evals": len(cv),
                         "curve": [{k: c[k] for k in ("timesteps", "success_rate", "place_rate", "return_mean")}
                                   for c in cv]}
        M["prev_train"][n] = {k: P["train"][n][k] for k in ("timesteps", "wall_s", "best")}
    M["runtime_s"] = time.time() - t0
    return M


def plots(M):
    G = M["group"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
    for j, kind in enumerate(S.ENVS):
        bars = [("DR r2 (~35 min)", G[f"prev_{kind}:success_rate"], "#e8a33d"),
                ("DR r3 (~70 min)", G[f"{kind}:success_rate"], "#c0392b"),
                ("noDR r2 (~35 min)", G[f"nodr_{kind}:success_rate"], "#8e44ad")]
        for i, (lab, st, c) in enumerate(bars):
            x = j + (i - 1) * 0.27
            ax[0].bar(x, 100 * st["mean"], 0.25, color=c, alpha=0.6, label=lab if j == 0 else None)
            ax[0].errorbar(x, 100 * st["mean"], yerr=100 * st["std"], color="k", capsize=4)
            ax[0].plot([x] * len(st["values"]), 100 * np.array(st["values"]), "o", color=c, ms=4, mec="k", mew=0.5)
        ax[0].hlines(100 * M["scripted"][kind]["success_rate"], j - 0.45, j + 0.45, colors="k", linestyles="--",
                     label="scripted FSM" if j == 0 else None)
    ax[0].set_xticks([0, 1], ["evaluated: DR test env (200)", "evaluated: nominal env (200)"])
    ax[0].set_ylabel("success [%]")
    ax[0].set_ylim(0, 108)
    ax[0].set_title("3 seeds each: bar mean ± std, dots per seed (noDR not yet resumed: unequal budget)", fontsize=9)
    ax[0].legend(fontsize=8, loc="upper left")
    for g, ns, c in (("DR", DR, "#c0392b"), ("noDR", NODR, "#8e44ad")):
        tmax = min(M["train"][n]["curve"][-1]["timesteps"] for n in ns)
        grid = np.arange(10_000, tmax + 1, 10_000)
        Y = np.array([np.interp(grid, [q["timesteps"] for q in M["train"][n]["curve"]],
                                [q["success_rate"] for q in M["train"][n]["curve"]]) for n in ns])
        m, s = 100 * Y.mean(0), 100 * Y.std(0, ddof=1)
        ax[1].plot(grid / 1e3, m, color=c, lw=2, label=f"trained {g} (mean of 3 seeds)")
        ax[1].fill_between(grid / 1e3, m - s, m + s, color=c, alpha=0.18)
        for n in ns:
            cv = M["train"][n]["curve"]
            ax[1].plot([q["timesteps"] / 1e3 for q in cv], [100 * q["success_rate"] for q in cv], color=c, lw=0.6,
                       alpha=0.5)
    r2 = np.mean([M["prev_train"][n]["timesteps"] for n in DR])
    ax[1].axvline(r2 / 1e3, color="0.4", ls=":", label="end of round 2 (DR mean)")
    ax[1].set_xlabel("environment steps [×1000]")
    ax[1].set_ylabel("eval success, 50 fixed tasks [%]")
    ax[1].set_title("learning curves (DR on DR env, noDR on nominal env); band ±1 std", fontsize=9)
    ax[1].set_ylim(-3, 103)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R.MEDIA / f"{TAG}_round3.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for i, (key, (xl, _, b)) in enumerate(R.BINS.items()):
        xc = np.array([(lo + hi) / 2 for lo, hi in zip(b, b[1:])])
        ax[i].errorbar(xc, 100 * np.array(G["by"][key]), yerr=100 * np.array(G["by_std"][key]), fmt="o-",
                       color="#c0392b", capsize=3, label="DR r3 (3 seeds)")
        ax[i].plot(xc, 100 * np.array(G["by_prev"][key]), "o--", color="#e8a33d", label="DR r2")
        ax[i].plot(xc, 100 * np.array(G["by_nodr"][key]), "o--", color="#8e44ad", label="noDR r2")
        ax[i].set_xlabel(xl + "  (n per bin: " + ",".join(map(str, M["bin_count"][key]["count"])) + ")")
        ax[i].set_ylim(-3, 108)
    ax[0].set_ylabel("success [%] on 200 DR test tasks")
    ax[0].legend(fontsize=7)
    fig.suptitle("DR test success by initial yaw misalignment / length / mass / friction (seed means)", fontsize=10)
    fig.tight_layout()
    fig.savefig(R.MEDIA / f"{TAG}_breakdown.png", dpi=110)
    plt.close(fig)


def anim(M):
    best = max(DR, key=lambda n: (M["models"][n]["test"]["success_rate"], M["models"][n]["test"]["return_mean"]))
    ok = {r["seed"] for r in M["per_episode"][best]["test"] if r["success"]}
    env = R.RandPlaceEnv()
    cands = []
    for s in R.SEEDS:
        if s in ok:
            env.reset(seed=s)
            cands.append((abs(env.yaw_rel0), s))
    env.close()
    seed = max(cands)[1]
    M["anim"] = {"seed": seed, "model": best}
    W, H = 400, 300
    env, pol = R.make(best, render_mode="rgb_array", render_size=(W, H))
    lg = R.record_episode(env, pol, seed)
    obs, _ = env.reset(seed=seed)
    pol.reset()
    frames = []
    for k in range(env.max_steps):
        obs, _, term, trunc, info = env.step(pol(obs))
        if k % 2 == 1 or term or trunc:
            st = (" PLACED" if info["success"] else (" at goal" if info["at_goal"] else
                  (" grasped" if info["grasped"] else "")))
            f1 = env.pbr.render(target=(0.45, 0.0, 0.25), distance=1.4, yaw=60, pitch=-30, size=(W, H),
                                supersample=1)
            f2 = env.pbr.render(target=(0.475, 0.0, 0.1), distance=0.9, yaw=90, pitch=-80, size=(W, H),
                                supersample=1)
            p = env.params
            frames.append(np.concatenate([
                label(f1, f"{S.LAB[best]} r3 | DR task {seed} | t={env.k * env.dt_c:.1f}s "
                          f"dyaw={np.degrees(info['yaw_rel']):+.0f}deg{st}"),
                label(f2, f"top | box {1e3 * p['L']:.0f}x{1e3 * p['w']:.0f}x{1e3 * p['h']:.0f} mm "
                          f"{p['mass']:.2f} kg mu {p['mu']:.2f} F {p['f_grip']:.0f} N")], axis=1))
        if term or trunc:
            break
    env.close()
    frames += [frames[-1]] * 5
    imageio.mimsave(R.MEDIA / f"{TAG}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((560, 210), Image.LANCZOS) for x in frames]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(R.MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    for tag, k in (("start", 0), ("grasp", 20), ("end", len(frames) - 1)):
        Image.fromarray(frames[min(k, len(frames) - 1)]).save(R.MEDIA / f"{TAG}_key_{tag}.png", optimize=True)

    fig, ax = plt.subplots(5, 1, figsize=(8, 12), sharex=True)
    t = lg["t"]
    ax[0].plot(t, lg["q"])
    ax[0].set_title(f"{S.LAB[best]} (round 3) on DR task {seed}: q [rad]", fontsize=9)
    ax[0].legend([f"q{i + 1}" for i in range(6)], fontsize=7, ncol=3)
    ax[1].plot(t, lg["qd"])
    ax[1].set_title("q̇ [rad/s]")
    ax[2].plot(t, lg["tau"])
    ax[2].set_title("τ [N·m]")
    ax[3].plot(t, 1e3 * lg["e_goal"], label="|p_obj − goal| [mm]")
    ax[3].plot(t, 1e3 * lg["obj"][:, 2], label="object z [mm]")
    ax[3].axhline(20, color="r", ls=":", lw=1, label="tol 20 mm")
    ax[3].set_title("placement error / object height")
    ax[3].legend(fontsize=7)
    ax[4].plot(t, np.degrees(lg["yaw_rel"]), label="Δ yaw [deg]")
    ax[4].plot(t, lg["fc"][:, 0], label="left pad [N]")
    ax[4].plot(t, lg["fc"][:, 1], "--", label="right pad [N]")
    ax[4].set_title("yaw misalignment / pad forces")
    ax[4].legend(fontsize=7)
    ax[4].set_xlabel("t [s]")
    fig.tight_layout()
    fig.savefig(R.MEDIA / f"{TAG}_episode.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    path = R.DATA / f"{TAG}_round3.json"
    M = json.loads(path.read_text(encoding="utf-8")) if "--anim" in sys.argv else collect()
    plots(M)
    anim(M)
    path.write_text(json.dumps(M, ensure_ascii=False, indent=1), encoding="utf-8")
    G = M["group"]
    for n in DR:
        print(n, M["train"][n]["timesteps"], {k: (round(M["models"][n][k]["success_rate"], 3),
                                                  [round(x, 3) for x in M["models"][n][k]["wilson"]]) for k in S.ENVS})
    for k in G:
        if isinstance(G[k], dict) and "mean" in G[k]:
            if k.endswith("success_rate") or k.startswith(("delta", "gap")) or "e_xy" in k or "drop" in k \
                    or "ever" in k or "t_success" in k:
                print(k, round(G[k]["mean"], 4), G[k]["std"] and round(G[k]["std"], 4), G[k]["ci"])
        elif k.startswith("welch"):
            print(k, G[k])
    print("anim", M["anim"], "runtime", M["runtime_s"])
