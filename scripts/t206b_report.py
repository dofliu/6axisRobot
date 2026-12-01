"""T206b 報告資料：有障礙物取放的 RL 訓練與評估（`SixAxisObstPlace-v0`）。

200 組測試種子 1000–1199（與 T206a 相同情境；環境為決定性），4 行程平行：
  * rl_s0/s1/s2：SAC＋避障示範預填（`scripts/t206b_train.py`，models/sac_obst_demo_s{0,1,2}_best.zip），確定性策略
  * via：`ViaPointPlacePolicy`（RL 同一動作空間的可視圖避障 FSM，即示範策略、無雜訊）
  * planned / naive：沿用 T206a JSON 的逐回合結果（T110 規劃＋FSM、不避障 FSM）
指標：成功率（Wilson）、碰撞率／撞障礙物率、最小間隙分布、首次成功時間（與規劃基準逐種子配對）、能耗、力矩使用率、
運算成本（每回合 wall time、規劃 CPU 與策略推論時間）；RL 3 種子平均 ± 標準差與 t 區間、Welch 檢定。

PYTHONPATH=. python3 scripts/t206b_report.py            # 全部（≈ 6 分鐘）
PYTHONPATH=. python3 scripts/t206b_report.py --anim     # 只重做圖/動畫（讀既有 JSON）
T206B_TAG=2026-12-01_T206b PYTHONPATH=.:scripts python3 scripts/t206b_report.py   # 續訓輪（新標籤，不覆寫舊報告）
T206B_PREFIX=sac_obst_cur T206B_TAG=2026-12-02_T206b_r4 PYTHONPATH=.:scripts python3 scripts/t206b_report.py  # 第四輪課程
"""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from t201_report import label  # noqa: E402
from t206a_report import KEYS, by_group, summarize  # noqa: E402

from sixaxis.rlobst import (  # noqa: E402
    D_OBS,
    ObstPlaceEnv,
    PlannedPlacePolicy,
    ViaPointPlacePolicy,
    run_obst_episode,
)
from sixaxis.stats import seed_summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAG = os.environ.get("T206B_TAG", "2026-11-30_T206b")  # 續訓輪以環境變數指定新日期標籤
A_TAG = "2026-11-30_T206a"
MEDIA, DATA, MODELS = ROOT / "docs/media", ROOT / "docs/test-reports/data", ROOT / "models"
SEEDS = list(range(1000, 1200))
RL_ALGO = os.environ.get("T206B_ALGO", "sac")  # 第三輪：T206B_ALGO=sacbc
PREFIX = os.environ.get("T206B_PREFIX", f"{RL_ALGO}_obst_demo")  # 第四輪：T206B_PREFIX=sac_obst_cur
RL = [f"{PREFIX}_s{s}" for s in range(3)]
_KIND = "curriculum" if "_cur" in PREFIX else "demo"
LABEL = {"via": "via-point FSM (demo policy)", "planned": "T110 planner + FSM", "naive": "T204 FSM (no avoidance)",
         **{n: f"{RL_ALGO.upper()}+{_KIND} s{n[-1]}" for n in RL}}
COL = {"via": "#8e44ad", "planned": "#1b7f3b", "naive": "#c0392b", RL[0]: "#1f6fb4", RL[1]: "#2e86c1",
       RL[2]: "#5dade2", "rl": "#1f6fb4"}


class TimedPolicy:
    """SB3 確定性策略＋推論時間量測。"""

    def __init__(self, model):
        self.model, self.t = model, 0.0

    def reset(self):
        pass

    def __call__(self, obs):
        t0 = time.perf_counter()
        a, _ = self.model.predict(obs, deterministic=True)
        self.t += time.perf_counter() - t0
        return a


def _work(args):
    name, seeds = args
    import torch

    torch.set_num_threads(1)
    env = ObstPlaceEnv()
    if "@" in name:  # 課程階段分佈上的評估（第四輪）："<模型>@<階段>"
        name, k = name.split("@")
        env.set_stage(int(k))
    if name == "via":
        pol = ViaPointPlacePolicy(env)
    else:
        from sixaxis.rltrain import load

        pol = TimedPolicy(load(MODELS / f"{name}_best.zip"))
    out = []
    for s in seeds:
        t0 = time.perf_counter()
        if name != "via":
            pol.t = 0.0
        r = run_obst_episode(env, pol, s)
        k = {key: r[key] for key in KEYS}
        k["wall_s"] = time.perf_counter() - t0
        if name != "via":
            k["t_infer"] = pol.t
        out.append(k)
    env.close()
    return out


def evaluate():
    A = json.loads((DATA / f"{A_TAG}.json").read_text())
    R = {"planned": A["results"]["planned"], "naive": A["results"]["naive"]}
    chunks = [SEEDS[i::4] for i in range(4)]
    with Pool(4) as pool:
        for name in [*RL, "via"]:
            t0 = time.perf_counter()
            parts = pool.map(_work, [(name, c) for c in chunks])
            R[name] = sorted([r for p in parts for r in p], key=lambda r: r["seed"])
            print(name, f"{time.perf_counter() - t0:.0f}s", summarize(R[name])["success_rate"], flush=True)
    if _KIND == "curriculum":  # 第四輪：同一測試種子、課程第 0/1 階分佈（1 道矮牆／1 個任意障礙物）
        with Pool(4) as pool:
            for k in (0, 1):
                for name in [*RL, "via"]:
                    parts = pool.map(_work, [(f"{name}@{k}", c) for c in chunks])
                    R[f"{name}@{k}"] = sorted([r for p in parts for r in p], key=lambda r: r["seed"])
                    print(f"{name}@{k}", summarize(R[f"{name}@{k}"])["success_rate"], flush=True)
    S = {k: summarize(v) for k, v in R.items()}
    for n in RL:
        S[n]["t_infer_step_ms"] = 1e3 * float(np.sum([r["t_infer"] for r in R[n]]) /
                                              np.sum([r["steps"] for r in R[n]]))
    pooled = [r for n in RL for r in R[n]]
    S["rl_pooled"] = summarize(pooled)
    stage_agg = {}
    if _KIND == "curriculum":
        for k in (0, 1):
            stage_agg[str(k)] = {key: seed_summary([S[f"{n}@{k}"][key] for n in RL])
                                 for key in ("success_rate", "collision_rate", "obstacle_hit_rate")}
            stage_agg[str(k)]["via"] = S[f"via@{k}"]["success_rate"]
    agg = {}
    for key in ("success_rate", "collision_rate", "obstacle_hit_rate", "drop_rate", "t_success_mean",
                "e_xy_succ_mean_mm", "clear_min_p05_mm", "clear_min_mean_mm", "energy_succ_mean"):
        agg[key] = seed_summary([S[n][key] for n in RL])
    # RL 3 種子 vs 規劃基準：規劃基準為決定性單一數值 → 以 RL 種子 t 區間是否涵蓋該值判斷；
    # 另給 RL vs via-point 示範策略（同為單一數值）的差
    tests = {"planned_success": S["planned"]["success_rate"], "via_success": S["via"]["success_rate"],
             "rl_minus_planned_pp": 100 * (agg["success_rate"]["mean"] - S["planned"]["success_rate"]),
             "rl_minus_via_pp": 100 * (agg["success_rate"]["mean"] - S["via"]["success_rate"])}
    # 逐種子配對週期時間：RL 與規劃基準皆成功的情境
    cyc = {}
    for n in [*RL, "via"]:
        d = np.array([a["t_success"] - b["t_success"] for a, b in zip(R[n], R["planned"], strict=True)
                      if a["t_success"] is not None and b["t_success"] is not None])
        cyc[n] = {"n": int(len(d)), "mean_s": float(d.mean()) if len(d) else None,
                  "std_s": float(d.std(ddof=1)) if len(d) > 1 else None,
                  "median_s": float(np.median(d)) if len(d) else None,
                  "frac_faster": float(np.mean(d < 0)) if len(d) else None}
    cyc["rl_mean_of_seeds"] = seed_summary([cyc[n]["mean_s"] for n in RL])
    groups = {}
    for gk, fn, gs in (("n_obstacles", lambda r: r["n_obstacles"], [1, 2, 3]),
                       ("has_post", lambda r: "post" in r["kinds"], [True, False]),
                       ("has_wall", lambda r: "wall" in r["kinds"], [True, False])):
        groups[gk] = {k: by_group(R[k], fn, gs) for k in ("planned", "via", "naive")}
        groups[gk]["rl_pooled"] = by_group(pooled, fn, gs)
        groups[gk]["rl_seeds"] = {str(g): seed_summary([by_group(R[n], fn, [g])[str(g)]["success_rate"]
                                                        for n in RL]) for g in gs}
    # 失敗型態（RL 合併 600 回合）
    fail = {"collision_obstacle": int(sum(r["obstacle_hit"] for r in pooled)),
            "collision_other": int(sum(r["collision"] and not r["obstacle_hit"] for r in pooled)),
            "drop": int(sum(r["drop"] for r in pooled)),
            "timeout": int(sum(not r["success"] and not r["collision"] and not r["drop"] for r in pooled)),
            "n": len(pooled)}
    # 情境難度：規劃基準與 RL 的成功是否相關（2×2 表，取最佳種子）
    bn = max(RL, key=lambda n: (S[n]["success_rate"], -S[n]["collision_rate"]))
    tab = {f"planned_{a}_rl_{b}": int(sum((p["success"] == a) and (q["success"] == b)
                                          for p, q in zip(R["planned"], R[bn], strict=True)))
           for a in (True, False) for b in (True, False)}
    logs = {}
    for n in RL:
        lg = json.loads((MODELS / f"{n}_log.json").read_text())
        logs[n] = {"timesteps": lg["timesteps"], "wall_s": lg["wall_s"], "best": lg["best"],
                   "demo": lg.get("demo"), "curriculum": lg.get("curriculum"),
                   "curve": [{k: c.get(k) for k in ("timesteps", "wall_s", "success_rate", "collision_rate",
                                                    "return_mean", "grasp_rate", "place_rate", "stage",
                                                    "stage_success")} for c in lg["curve"]]}
    M = {"tag": TAG, "seeds": [SEEDS[0], SEEDS[-1]], "summary": S, "agg_rl": agg, "stage_agg": stage_agg, "tests": tests,
         "cycle_vs_planned": cyc, "groups": groups, "fail_rl": fail, "best": bn, "contingency_best": tab,
         "train": logs, "results": {k: v for k, v in R.items() if k not in ("planned", "naive")}}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"{TAG}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False))
    M["results"].update({"planned": R["planned"], "naive": R["naive"]})
    return M


def figures(M):
    R, S = M["results"], M["summary"]
    # 學習曲線
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for n in RL:
        c = M["train"][n]["curve"]
        t = [x["timesteps"] / 1e3 for x in c]
        ax[0].plot(t, [x["success_rate"] for x in c], color=COL[n], label=LABEL[n])
        ax[1].plot(t, [x["collision_rate"] for x in c], color=COL[n], label=LABEL[n])
        for sw in (M["train"][n].get("curriculum") or {}).get("switches", []):  # 課程升級時點
            for a in ax:
                a.axvline(sw["timesteps"] / 1e3, color=COL[n], ls=":", lw=1)
    for a, ttl in zip(ax, ("eval success (seeds 5000–5049)", "eval collision rate"), strict=True):
        a.axhline(S["planned"]["success_rate"] if "success" in ttl else S["planned"]["collision_rate"],
                  color=COL["planned"], ls="--", lw=1, label="T110 planner (test set)")
        a.set_xlabel("env steps [k]")
        a.set_title(ttl)
        a.set_ylim(0, 1.02)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_learning.png", dpi=110)
    plt.close(fig)

    pols = ["planned", "via", *RL, "naive"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(pols))
    sr = [S[k]["success_rate"] for k in pols]
    lo = [max(0.0, S[k]["success_rate"] - S[k]["success_ci"][0]) for k in pols]
    hi = [max(0.0, S[k]["success_ci"][1] - S[k]["success_rate"]) for k in pols]
    ax[0].bar(x - 0.2, sr, 0.4, yerr=[lo, hi], color=[COL[k] for k in pols], capsize=4, label="success")
    ax[0].bar(x + 0.2, [S[k]["collision_rate"] for k in pols], 0.4, color="none", edgecolor="k", hatch="//",
              label="collision")
    ax[0].set_xticks(x, [LABEL[k] for k in pols], rotation=18, fontsize=7)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Success (95% Wilson) / collision, 200 test seeds")
    ax[0].legend(fontsize=8)
    pooled = [r for n in RL for r in R[n]]
    bins = np.linspace(0, 1e3 * D_OBS, 31)
    for k, rs in (("planned", R["planned"]), ("via", R["via"]), ("rl", pooled)):
        cl = [1e3 * r["clear_min"] for r in rs if not r["collision"]]
        w = np.ones(len(cl)) / max(len(cl), 1)
        ax[1].hist(cl, bins=bins, weights=w, alpha=0.5, color=COL[k],
                   label=LABEL.get(k, f"{RL_ALGO.upper()}+{_KIND} (3 seeds pooled)"))
    ax[1].set_xlabel("min clearance ↔ obstacles [mm] (non-colliding episodes)")
    ax[1].set_ylabel("fraction")
    ax[1].legend(fontsize=8)
    for k, rs in (("planned", R["planned"]), ("via", R["via"]), ("rl", pooled)):
        ts = [r["t_success"] for r in rs if r["t_success"] is not None]
        w = np.ones(len(ts)) / max(len(ts), 1)
        ax[2].hist(ts, bins=np.linspace(1, 10, 37), weights=w, alpha=0.5, color=COL[k],
                   label=LABEL.get(k, f"{RL_ALGO.upper()}+{_KIND} (3 seeds pooled)"))
    ax[2].set_xlabel("first-success time [s]")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_metrics.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for j, (gk, ttl) in enumerate((("n_obstacles", "number of obstacles"), ("has_post", "contains a tall post"),
                                   ("has_wall", "contains a low wall"))):
        G = M["groups"][gk]
        keys = list(G["planned"])
        xx = np.arange(len(keys))
        for o, k in ((-0.27, "planned"), (-0.09, "via"), (0.09, "rl_pooled"), (0.27, "naive")):
            v = [G[k][g]["success_rate"] for g in keys]
            ax[j].bar(xx + o, v, 0.18, color=COL.get(k, COL["rl"]), label=LABEL.get(k, f"{RL_ALGO.upper()}+{_KIND} (pooled)"))
        ax[j].set_xticks(xx, [f"{g}\n(n={G['planned'][g]['n']})" for g in keys])
        ax[j].set_title(f"Success by {ttl}")
        ax[j].set_ylim(0, 1.05)
        ax[j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_groups.png", dpi=110)
    plt.close(fig)


def pick_seed(M):
    R, bn = M["results"], M["best"]
    cand = [a["seed"] for a, b in zip(R[bn], R["planned"], strict=True)
            if a["success"] and b["success"] and a["n_obstacles"] >= 2 and "post" in a["kinds"]]
    if not cand:  # 階段模型成功少：退而求其次取任一雙方皆成功、障礙物最多的情境
        both = [a for a, b in zip(R[bn], R["planned"], strict=True) if a["success"] and b["success"]]
        cand = [max(both, key=lambda r: r["n_obstacles"])["seed"]] if both else []
    return cand[0] if cand else SEEDS[0]


def curves(M, seed):
    from sixaxis.rltrain import SB3Policy, load

    env = ObstPlaceEnv()
    pol = SB3Policy(load(MODELS / f"{M['best']}_best.zip"))
    r = run_obst_episode(env, pol, seed, record=True)
    L = r["log"]
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    t = L["t"]
    for i in range(6):
        ax[0].plot(t, np.degrees(L["q"][:, i]), label=f"q{i + 1}")
        ax[1].plot(t, np.degrees(L["qd"][:, i]))
        ax[2].plot(t, L["tau"][:, i] / env.robot.tau_max[i])
    ax[0].set_ylabel("q [deg]")
    ax[0].legend(ncol=6, fontsize=8)
    ax[1].set_ylabel("q̇ [deg/s]")
    ax[2].set_ylabel("τ/τ_max")
    ax[3].plot(t, 1e3 * L["e_goal"], label="‖p_obj − g‖ [mm]")
    ax[3].plot(t, 1e3 * np.linalg.norm(L["tcp"] - L["obj"], axis=1), label="‖p_tcp − p_obj‖ [mm]")
    ax[3].set_yscale("log")
    ax[3].set_ylabel("error [mm]")
    ax[3].set_xlabel("t [s]")
    ax[3].legend(fontsize=8)
    ax[0].set_title(f"T206b {M['best']}, seed {seed}: success={r['success']}, t_success={r['t_success']} s, "
                    f"clear_min={1e3 * r['clear_min']:.1f} mm")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_curves.png", dpi=110)
    plt.close(fig)
    env.close()
    return {"seed": seed, "success": r["success"], "t_success": r["t_success"], "clear_min": r["clear_min"],
            "energy": r["energy"], "tau_ratio": r["tau_ratio"]}


def anim(M, seed):
    """左：RL 最佳模型；右：T110 規劃基準（同情境）；上下為斜視與俯視。"""
    from sixaxis.rltrain import SB3Policy, load

    clips = {}
    for name in ("rl", "planned"):
        env = ObstPlaceEnv(render_mode="rgb_array", render_size=(400, 300))
        pol = SB3Policy(load(MODELS / f"{M['best']}_best.zip")) if name == "rl" else PlannedPlacePolicy(env)

        def two_view(env=env):
            a = env.pbr.render(target=(0.47, 0.0, 0.22), distance=1.35, yaw=60, pitch=-30, size=env.render_size,
                               supersample=1)
            b = env.pbr.render(target=(0.47, 0.0, 0.15), distance=1.0, yaw=0, pitch=-89, size=env.render_size,
                               supersample=1)
            return np.concatenate([a, b], axis=0)

        env.render = two_view
        r = run_obst_episode(env, pol, seed, frames=True, frame_every=2)
        tag = "success" if r["success"] else ("COLLISION" if r["collision"] else "fail")
        nm = f"RL {M['best']}" if name == "rl" else LABEL["planned"]
        clips[name] = [label(f, f"{nm} | seed {seed} | t={2 * k * env.dt_c:.1f}s | {tag}")
                       for k, f in enumerate(r["frames"])]
        if hasattr(pol, "close"):
            pol.close()
        env.close()
    n = max(len(v) for v in clips.values())
    frames = [np.concatenate([clips["rl"][min(k, len(clips["rl"]) - 1)],
                              clips["planned"][min(k, len(clips["planned"]) - 1)]], axis=1) for k in range(n)]
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, quality=7)
    small = [f[::2, ::2] for f in frames[::2]]
    imageio.mimsave(MEDIA / f"{TAG}.gif", small, duration=0.2, loop=0)
    for nm, idx in (("start", 0), ("mid", len(frames) // 2), ("end", len(frames) - 1)):
        imageio.imwrite(MEDIA / f"{TAG}_{nm}.png", frames[idx])
    return {"frames": len(frames)}


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    if "--anim" in sys.argv:
        M = json.loads((DATA / f"{TAG}.json").read_text())
        A = json.loads((DATA / f"{A_TAG}.json").read_text())
        M["results"].update({"planned": A["results"]["planned"], "naive": A["results"]["naive"]})
    else:
        M = evaluate()
    figures(M)
    seed = pick_seed(M)
    M["demo"] = curves(M, seed)
    M["anim"] = anim(M, seed)
    out = {k: v for k, v in M.items() if k != "results"}
    out["results"] = {k: v for k, v in M["results"].items() if k not in ("planned", "naive")}
    (DATA / f"{TAG}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: M[k] for k in ("agg_rl", "tests", "cycle_vs_planned", "fail_rl", "best",
                                        "contingency_best", "demo")}, indent=1, ensure_ascii=False))
    for k, v in M["summary"].items():
        print(k, {kk: v[kk] for kk in ("success_rate", "collision_rate", "t_success_mean", "clear_min_p05_mm")})


if __name__ == "__main__":
    main()
