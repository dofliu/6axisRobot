"""T206a 報告資料：有障礙物取放環境（`SixAxisObstPlace-v0`）與傳統基準。

內容（200 組測試種子 1000–1199，4 行程平行）：
  * planned：T110 規劃器（保證式邊檢查＋RRT*＋捷徑＋五次多項式）＋T204 腳本 FSM（`PlannedPlacePolicy`）
  * naive：T204 腳本 FSM（直線搬運，不避障）——量測「障礙物確實擋路」的比例
  * random：均勻隨機動作
  * planned_free：同一組物件/目標但移除障礙物（options obstacles=[]）——避障造成的週期時間代價
另：情境產生器統計（障礙物數/類型、起點間隙）、觀測一致性抽查、環境吞吐量、圖與動畫。

PYTHONPATH=. python3 scripts/t206a_report.py            # 全部（≈ 5 分鐘）
PYTHONPATH=. python3 scripts/t206a_report.py --anim     # 只重做圖/動畫（讀既有 JSON）
"""

from __future__ import annotations

import json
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

from sixaxis.rlobst import (  # noqa: E402
    D_OBS,
    ObstPlaceEnv,
    PlannedPlacePolicy,
    RandomObstPolicy,
    run_obst_episode,
)
from sixaxis.rlplace import ScriptedPlacePolicy  # noqa: E402
from sixaxis.stats import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAG = "2026-11-30_T206a"
MEDIA, DATA = ROOT / "docs/media", ROOT / "docs/test-reports/data"
SEEDS = list(range(1000, 1200))
POLS = ["planned", "naive", "random", "planned_free"]
LABEL = {"planned": "T110 planner + FSM", "naive": "T204 FSM (no avoidance)", "random": "Random",
         "planned_free": "planner, obstacles removed"}
COL = {"planned": "#1b7f3b", "naive": "#c0392b", "random": "#999999", "planned_free": "#1f6fb4"}
KEYS = ("seed", "success", "collision", "drop", "tipped", "t_grasp", "t_lift", "t_place", "t_success", "steps",
        "return", "e_xy_final", "tau_ratio", "obj_xy", "goal_xy", "dist", "clear_min", "obstacle_hit", "energy",
        "n_obstacles", "kinds")


def make(name):
    env = ObstPlaceEnv()
    if name.startswith("planned"):
        return env, PlannedPlacePolicy(env)
    if name == "naive":
        return env, ScriptedPlacePolicy(env)
    return env, RandomObstPolicy(env)


def _work(args):
    name, seeds = args
    env, pol = make(name)
    out = []
    opts = {"obstacles": []} if name == "planned_free" else None
    for s in seeds:
        t0 = time.perf_counter()
        r = run_obst_episode(env, pol, s, options=opts)
        k = {key: r[key] for key in KEYS}
        k["wall_s"] = time.perf_counter() - t0
        if "plan" in r:
            k["plan"] = r["plan"]
        k["obstacles"] = [[*b.center, *b.half, b.yaw, b.name] for b in env.obstacles]
        out.append(k)
    env.close()
    return out


def _m(v):
    return float(np.mean(v)) if len(v) else None


def summarize(res):
    n = len(res)
    k = int(sum(r["success"] for r in res))
    ts = [r["t_success"] for r in res if r["t_success"] is not None]
    ex = [r["e_xy_final"] for r in res if r["success"]]
    cl = [r["clear_min"] for r in res if not r["collision"]]
    out = {
        "n": n, "success_rate": k / n, "success_ci": list(wilson(k, n)),
        "collision_rate": _m([r["collision"] for r in res]), "obstacle_hit_rate": _m([r["obstacle_hit"] for r in res]),
        "drop_rate": _m([r["drop"] for r in res]), "t_success_mean": _m(ts),
        "t_success_p95": float(np.percentile(ts, 95)) if ts else None,
        "e_xy_succ_mean_mm": 1e3 * _m(ex) if ex else None,
        "clear_min_mean_mm": 1e3 * _m(cl) if cl else None,
        "clear_min_p05_mm": 1e3 * float(np.percentile(cl, 5)) if cl else None,
        "energy_succ_mean": _m([r["energy"] for r in res if r["success"]]),
        "tau_ratio_max": float(np.max([r["tau_ratio"] for r in res])),
        "wall_s_mean": _m([r["wall_s"] for r in res]),
    }
    if res and "plan" in res[0]:
        P = [r["plan"] for r in res]
        out.update({"t_plan_mean": _m([p["t_plan"] for p in P]), "t_plan_max": float(np.max([p["t_plan"] for p in P])),
                    "rrt_frac": _m([p["n_rrt"] > 0 for p in P]), "plan_fail_rate": _m([p["plan_fail"] > 0 for p in P]),
                    "path_len_mean": _m([p["path_len"] for p in P]),
                    "goal_drop_frac": _m([p["n_goal_drop"] > 0 for p in P])})
    return out


def by_group(res, key_fn, groups):
    out = {}
    for g in groups:
        sub = [r for r in res if key_fn(r) == g]
        if sub:
            k = int(sum(r["success"] for r in sub))
            out[str(g)] = {"n": len(sub), "success_rate": k / len(sub), "ci": list(wilson(k, len(sub))),
                           "collision_rate": _m([r["collision"] for r in sub])}
    return out


def obs_check(n=30):
    """觀測一致性：障礙物槽存在旗標數 = 障礙物數、相對位置 = 中心 − TCP、間隙 ≥ 0 且 ≤ D_OBS。"""
    env = ObstPlaceEnv()
    err, cnt_ok, clear = 0.0, 0, []
    for s in range(n):
        obs, info = env.reset(seed=5000 + s)
        slots = obs[36:60].reshape(3, 8)
        cnt_ok += int(slots[:, 0].sum() == len(env.obstacles))
        p = env.last["p"]
        for j, i in enumerate(env.slot):
            b = env.obstacles[i]
            err = max(err, float(np.max(np.abs(slots[j, 1:3] - (np.array(b.center[:2]) - p[:2])))))
        clear.append(float(obs[60]))
    env.close()
    return {"n": n, "count_ok": cnt_ok, "rel_pos_err_max": err, "q0_clear_min": float(min(clear))}


def throughput(n=400):
    env = ObstPlaceEnv()
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for _ in range(n):
        _, _, te, tr, _ = env.step(rng.uniform(-1, 1, 4))
        if te or tr:
            env.reset()
    sps = n / (time.perf_counter() - t0)
    env.close()
    return sps


def evaluate():
    chunks = [SEEDS[i::4] for i in range(4)]
    R = {}
    with Pool(4) as pool:
        for name in POLS:
            t0 = time.perf_counter()
            parts = pool.map(_work, [(name, c) for c in chunks])
            R[name] = sorted([r for p in parts for r in p], key=lambda r: r["seed"])
            print(name, f"{time.perf_counter() - t0:.0f}s", summarize(R[name])["success_rate"], flush=True)
    S = {k: summarize(v) for k, v in R.items()}
    P = R["planned"]
    groups = {
        "n_obstacles": {k: by_group(R[k], lambda r: r["n_obstacles"], [1, 2, 3]) for k in ("planned", "naive")},
        "has_post": {k: by_group(R[k], lambda r: "post" in r["kinds"], [True, False]) for k in ("planned", "naive")},
    }
    # 配對：planned 與 planned_free 同物件/目標
    pair = [(a["t_success"], b["t_success"]) for a, b in zip(P, R["planned_free"], strict=True)
            if a["t_success"] is not None and b["t_success"] is not None]
    d = np.array([a - b for a, b in pair])
    gen = {"n_obstacles": {str(k): int(sum(r["n_obstacles"] == k for r in P)) for k in (1, 2, 3)},
           "posts": int(sum(r["kinds"].count("post") for r in P)), "walls": int(sum(r["kinds"].count("wall") for r in P)),
           "naive_blocked_frac": S["naive"]["obstacle_hit_rate"]}
    M = {"tag": TAG, "seeds": [SEEDS[0], SEEDS[-1]], "summary": S, "groups": groups, "generator": gen,
         "cycle_overhead": {"n": len(pair), "mean_s": float(d.mean()), "std_s": float(d.std(ddof=1)),
                            "median_s": float(np.median(d))},
         "obs_check": obs_check(), "throughput_sps": throughput(),
         "fails_planned": [{k: r[k] for k in ("seed", "collision", "obstacle_hit", "drop", "kinds", "plan")}
                           for r in P if not r["success"]],
         "results": R}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"{TAG}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False))
    return M


# ------------------------------------------------------------------ 圖
def figures(M):
    R, S = M["results"], M["summary"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(POLS))
    sr = [S[k]["success_rate"] for k in POLS]
    lo = [max(0.0, S[k]["success_rate"] - S[k]["success_ci"][0]) for k in POLS]
    hi = [max(0.0, S[k]["success_ci"][1] - S[k]["success_rate"]) for k in POLS]
    ax[0].bar(x - 0.2, sr, 0.4, yerr=[lo, hi], color=[COL[k] for k in POLS], capsize=4, label="success")
    ax[0].bar(x + 0.2, [S[k]["collision_rate"] for k in POLS], 0.4, color="none", edgecolor="k", hatch="//",
              label="collision")
    ax[0].set_xticks(x, [LABEL[k] for k in POLS], rotation=12, fontsize=8)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Success (95% Wilson) / collision, 200 test seeds")
    ax[0].legend(fontsize=8)
    for k in ("planned", "naive"):
        cl = [1e3 * r["clear_min"] for r in R[k] if not r["collision"]]
        ax[1].hist(cl, bins=np.linspace(0, 1e3 * D_OBS, 31), alpha=0.6, color=COL[k], label=LABEL[k])
    ax[1].axvline(15, color="k", ls="--", lw=1, label="planner margin 15 mm")
    ax[1].set_xlabel("min clearance robot/object ↔ obstacles [mm] (non-colliding episodes)")
    ax[1].set_ylabel("episodes")
    ax[1].legend(fontsize=8)
    for k in ("planned", "planned_free", "naive"):
        ts = [r["t_success"] for r in R[k] if r["t_success"] is not None]
        ax[2].hist(ts, bins=np.linspace(2, 10, 33), alpha=0.55, color=COL[k], label=LABEL[k])
    ax[2].set_xlabel("first-success time [s]")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_metrics.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for j, (gk, ttl) in enumerate((("n_obstacles", "number of obstacles"), ("has_post", "contains a tall post"))):
        G = M["groups"][gk]
        keys = list(G["planned"])
        xx = np.arange(len(keys))
        for o, k in ((-0.2, "planned"), (0.2, "naive")):
            v = [G[k][g]["success_rate"] for g in keys]
            ax[j].bar(xx + o, v, 0.4, color=COL[k], label=LABEL[k])
        ax[j].set_xticks(xx, [f"{g}\n(n={G['planned'][g]['n']})" for g in keys])
        ax[j].set_title(f"Success by {ttl}")
        ax[j].set_ylim(0, 1.05)
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_groups.png", dpi=110)
    plt.close(fig)


def pick_seeds(M):
    P, N = M["results"]["planned"], M["results"]["naive"]
    cand = [a["seed"] for a, b in zip(P, N, strict=True) if a["success"] and b["obstacle_hit"]
            and a["n_obstacles"] >= 2 and "post" in a["kinds"] and a["plan"]["n_rrt"] > 0]
    return cand[0] if cand else P[0]["seed"]


def curves(seed):
    env = ObstPlaceEnv()
    pol = PlannedPlacePolicy(env)
    r = run_obst_episode(env, pol, seed, record=True)
    L = r["log"]
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    t = L["t"]
    names = [f"q{i + 1}" for i in range(6)]
    for i in range(6):
        ax[0].plot(t, np.degrees(L["q"][:, i]), label=names[i])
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
    ax[0].set_title(f"T206a planner baseline, seed {seed}: success={r['success']}, "
                    f"t_success={r['t_success']} s, clear_min={1e3 * r['clear_min']:.1f} mm")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_curves.png", dpi=110)
    plt.close(fig)
    env.close()
    return {"seed": seed, "success": r["success"], "t_success": r["t_success"], "clear_min": r["clear_min"],
            "plan": r["plan"], "energy": r["energy"], "tau_ratio": r["tau_ratio"]}


def anim(seed):
    """左：規劃基準（兩視角）；右：不避障 FSM（同情境，撞到障礙物即終止）。"""
    frames = []
    clips = {}
    for name in ("planned", "naive"):
        env = ObstPlaceEnv(render_mode="rgb_array", render_size=(420, 315))
        pol = PlannedPlacePolicy(env) if name == "planned" else ScriptedPlacePolicy(env)
        imgs = []
        orig = env.render

        def two_view(env=env):
            a = env.pbr.render(target=(0.47, 0.0, 0.22), distance=1.35, yaw=60, pitch=-30, size=env.render_size,
                               supersample=1)
            b = env.pbr.render(target=(0.47, 0.0, 0.15), distance=1.0, yaw=0, pitch=-89, size=env.render_size,
                               supersample=1)
            return np.concatenate([a, b], axis=0)

        env.render = two_view
        r = run_obst_episode(env, pol, seed, frames=True, frame_every=2)
        env.render = orig
        tag = "success" if r["success"] else ("COLLISION" if r["collision"] else "fail")
        for k, f in enumerate(r["frames"]):
            imgs.append(label(f, f"{LABEL[name]} | seed {seed} | t={2 * k * env.dt_c:.1f}s | {tag}"))
        clips[name] = imgs
        env.close()
    n = max(len(v) for v in clips.values())
    for k in range(n):
        a = clips["planned"][min(k, len(clips["planned"]) - 1)]
        b = clips["naive"][min(k, len(clips["naive"]) - 1)]
        frames.append(np.concatenate([a, b], axis=1))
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
    else:
        M = evaluate()
    figures(M)
    seed = pick_seeds(M)
    M["demo"] = curves(seed)
    M["anim"] = anim(seed)
    (DATA / f"{TAG}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False))
    print(json.dumps({k: M[k] for k in ("summary", "generator", "cycle_overhead", "obs_check", "throughput_sps",
                                        "demo")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
