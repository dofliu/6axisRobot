"""T602 報告資料：分段訓練進度（階段報告）＋與舊協定（T204/T205 最終模型）的學習曲線對照＋圖與動畫。

* 讀 models/t602/<鏈>_log.json：各段步數／wall／每步時間、學習曲線（評估集 5000–5049）、已到的預算點、排程預估；
* 第 0 段與 rltrain.train 從頭訓練逐位元相同（tests/test_budget.py），故與舊模型第一段（同種子、同超參數、同示範）
  在共同評估步數上應完全相同——逐點比對成功率與平均回報，量測硬體／版本變動下的重現性；
* 圖：學習曲線（新協定實線、舊協定虛線、預算點）；動畫：rand_s0 目前 checkpoint 的 actor 在 DR 測試情境的取放（兩視角）。

PYTHONPATH=.:scripts python3 scripts/t602_report.py --interim 2026-12-21_T602        # JSON＋學習曲線圖
PYTHONPATH=.:scripts python3 scripts/t602_report.py --interim 2026-12-21_T602 --anim # 另做動畫
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sixaxis import budget as B  # noqa: E402
from sixaxis.rltrain import MODELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
# 舊協定（rltrain.train 分段續訓）的對應模型：同任務、同種子、同超參數與示範
OLD = {"rand_s0": "sac_rand_demo_s0", "rand_s1": "sac_rand_demo_s1", "rand_s2": "sac_rand_demo_s2",
       "place_s0": "sac_place_demo_s0", "place_s1": "sac_place_demo_s1"}


def old_first_session(curve: list[dict]) -> list[dict]:
    """舊紀錄第一段：評估點為 t = 1 與 10 000 的倍數；第一段結束時的評估（非倍數）之後即第二段。"""
    out = []
    for c in curve:
        t = c["timesteps"]
        if t != 1 and t % 10_000:
            out.append(c)
            break
        out.append(c)
    return out


def compare_old(name: str, new_curve: list[dict]) -> dict | None:
    if name not in OLD:
        return None
    old = json.loads((MODELS / f"{OLD[name]}_log.json").read_text())
    first = old_first_session(old["curve"])
    t_end_old = first[-1]["timesteps"]
    new = {c["timesteps"]: c for c in new_curve if c["session"] == 0}
    rows = []
    for c in first:
        t = c["timesteps"]
        if t in new:
            n = new[t]
            rows.append({"t": t, "old_succ": c["success_rate"], "new_succ": n["success_rate"],
                         "old_ret": c["return_mean"], "new_ret": n["return_mean"]})
    d = [abs(r["old_ret"] - r["new_ret"]) for r in rows]
    first_div = next((r["t"] for r in rows if r["old_ret"] != r["new_ret"]), None)
    return {"old_model": OLD[name], "old_first_session_end": t_end_old, "old_hparams": old["hparams"],
            "old_total_timesteps": old["timesteps"], "rows": rows, "n_common": len(rows),
            "identical": bool(rows) and first_div is None, "first_divergence_t": first_div,
            "max_abs_ret_diff": max(d) if d else None,
            "old_curve": [[c["timesteps"], c["success_rate"], c["return_mean"]] for c in old["curve"]],
            "old_best": {k: old["best"][k] for k in ("timesteps", "success_rate", "return_mean")}}


def git_bytes() -> dict:
    out = {}
    for p in sorted(B.T602_DIR.glob("*")):
        out[p.name] = p.stat().st_size
    return out


def collect(tag: str) -> dict:
    import gymnasium
    import stable_baselines3
    import torch

    chains, rem = {}, {}
    for c in B.CHAINS:
        log = B.read_log(B.T602_DIR, c.name)
        st = B.status(c)
        rem[c.name] = st["remaining"]
        if log is None:
            chains[c.name] = {"status": st}
            continue
        sess = [{k: s[k] for k in ("k", "sigma", "t0", "t1", "wall_s", "learn_s", "step_ms", "evals", "eval_s",
                                   "ent_coef", "started_utc", "cpu", "numpy", "torch", "sb3")}
                | {"demo_transitions": s["demo"]["transitions"], "demo_wall_s": s["demo"]["wall_s"]}
                for s in log["sessions"]]
        curve = [{k: c_[k] for k in ("timesteps", "session", "success_rate", "return_mean", "grasp_rate",
                                     "place_rate", "drop_rate", "collision_rate", "e_xy_final_mean_mm",
                                     "t_success_mean", "train_success", "wall_cum_s")} for c_ in log["curve"]]
        chains[c.name] = {"status": st, "cfg": log["cfg"], "sessions": sess, "curve": curve,
                          "best": {k: log["best"][k] for k in ("timesteps", "session", "success_rate", "return_mean")},
                          "budgets": log["budgets"], "old": compare_old(c.name, log["curve"])}
    done = [s for ch in chains.values() for s in ch.get("sessions", [])]
    rate = {}
    for task, t in B.TASKS.items():
        ss = [s for name, ch in chains.items() if B.Chain.parse(name).task == task for s in ch.get("sessions", [])]
        if ss:
            rate[task] = {"step_ms_mean": float(np.mean([s["step_ms"] for s in ss])),
                          "session_wall_mean_s": float(np.mean([s["wall_s"] for s in ss])),
                          "s_per_step_all": float(np.sum([s["wall_s"] for s in ss]) / np.sum([s["t1"] - s["t0"]
                                                                                              for s in ss]))}
    proj_core_h = 0.0
    for c in B.CHAINS:
        cfg = B.config(c.task)
        left = B.budget_points(cfg)[-1] - chains[c.name]["status"]["timesteps"]
        if c.task in rate:
            proj_core_h += left * rate[c.task]["s_per_step_all"] / 3600
    return {
        "tag": tag, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {"numpy": np.__version__, "torch": torch.__version__, "sb3": stable_baselines3.__version__,
                     "gymnasium": gymnasium.__version__, "python": sys.version.split()[0]},
        "cpu": B.cpu_name(),
        "protocol": {task: {**t, "budget_points": B.budget_points(B.config(task)),
                            "sessions": len(B.session_bounds(B.config(task))),
                            "session_bounds": B.session_bounds(B.config(task))} for task, t in B.TASKS.items()},
        "defaults": {k: v for k, v in B.DEFAULT_CFG.items() if k != "eval_seeds"} | {"eval_seeds": "5000–5049"},
        "chains": chains, "rate": rate,
        "projection": {"remaining_sessions": rem, "remaining_total": sum(rem.values()),
                       "runs_4core": B.project_runs(rem, 4), "core_h_done": sum(s["wall_s"] for s in done) / 3600,
                       "core_h_remaining_est": proj_core_h},
        "files_bytes": git_bytes(),
    }


def plots(M: dict, tag: str) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = []
    for ax, task in zip(axes, ("randplace", "place")):
        b1 = M["protocol"][task]["B1"]
        for i, c in enumerate([c for c in B.CHAINS if c.task == task]):
            ch = M["chains"][c.name]
            col = f"C{i}"
            if c.name in OLD:  # 舊協定（T207 採用模型的訓練紀錄）參考曲線，鏈尚未開始也畫
                oc = np.array([[x["timesteps"], x["success_rate"]] for x in
                               json.loads((MODELS / f"{OLD[c.name]}_log.json").read_text())["curve"]])
                ax.plot(oc[:, 0] / b1, oc[:, 1], ls="--", color=col, lw=1, alpha=0.6,
                        label=f"old {OLD[c.name]}")
            if "curve" in ch:
                cv = ch["curve"]
                ax.plot([x["timesteps"] / b1 for x in cv], [x["success_rate"] for x in cv], color=col, lw=1.6,
                        marker=".", ms=3, label=f"T602 {c.name}")
        for m in (1, 2, 4, 8):
            ax.axvline(m, color="0.7", lw=0.8)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, 8.3)
        ax.set_xticks([0, 0.5, 1, 2, 4, 8])
        ax.set_xticklabels(["0", "0.5", "1×", "2×", "4×", "8×"])
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(f"training steps / B1 (B1 = {b1:,d})")
        ax.set_ylabel("eval-set success (seeds 5000-5049)")
        ax.set_title({"randplace": "T205 randplace (DR), SAC + demos", "place": "T204 place, SAC + demos"}[task])
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    p = MEDIA / f"{tag}_curves.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    names.append(p.name)

    rows = [(n, ch["old"]) for n, ch in M["chains"].items() if ch.get("old") and ch["old"]["rows"]]
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        lo, hi = np.inf, -np.inf
        for i, (n, o) in enumerate(rows):
            x = np.array([[r["old_ret"], r["new_ret"], r["old_succ"], r["new_succ"]] for r in o["rows"]])
            lab = f"{n} vs {o['old_model']} ({o['n_common']} pts)"
            axes[0].plot(x[:, 0], x[:, 1], "o", ms=5, mfc="none", color=f"C{i}", label=lab)
            axes[1].plot(x[:, 2], x[:, 3], "o", ms=5, mfc="none", color=f"C{i}", label=lab)
            lo, hi = min(lo, x[:, :2].min()), max(hi, x[:, :2].max())
        axes[0].plot([lo, hi], [lo, hi], "k-", lw=0.7)
        axes[1].plot([0, 1], [0, 1], "k-", lw=0.7)
        axes[0].set_xlabel("old run: eval return")
        axes[0].set_ylabel("T602 session 0: eval return")
        axes[1].set_xlabel("old run: eval success")
        axes[1].set_ylabel("T602 session 0: eval success")
        axes[0].legend(fontsize=7)
        fig.suptitle("first-session reproduction of the old training runs (same steps, seeds 5000-5049)",
                     fontsize=10)
        fig.tight_layout()
        p = MEDIA / f"{tag}_repro.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        names.append(p.name)
    return names


def anim(M: dict, tag: str, name: str = "rand_s0") -> dict:
    """目前 checkpoint 的 actor（第 k 段末）在 DR 測試情境（種子 1000 起第一個成功者，最多試 20 個）。"""
    import imageio.v2 as imageio
    import torch
    from PIL import Image
    from t201_report import label

    from sixaxis.rlrand import RandPlaceEnv
    from sixaxis.rltrain import SB3Policy

    c = B.Chain.parse(name)
    ck = torch.load(B.T602_DIR / f"{name}_ckpt.pt", weights_only=True)
    W, H = 400, 300
    env = RandPlaceEnv(render_mode="rgb_array", render_size=(W, H))
    model = B._new_model(c.task, env, 0, {}, buffer_size=1)[0]
    model.policy.actor.load_state_dict(ck["actor"])
    pol = SB3Policy(model)
    from sixaxis.rlplace import run_place_episode

    tried = []
    seed = None
    for s in range(1000, 1020):
        r = run_place_episode(env, pol, s)
        tried.append({"seed": s, "success": bool(r["success"])})
        if r["success"]:
            seed = s
            break
    seed = seed if seed is not None else 1000
    obs, _ = env.reset(seed=seed)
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
                label(f1, f"T602 {name} @ {ck['num_timesteps']:,d} steps | DR task {seed} | "
                          f"t={env.k * env.dt_c:.1f}s{st}"),
                label(f2, f"top | box {1e3 * p['L']:.0f}x{1e3 * p['w']:.0f}x{1e3 * p['h']:.0f} mm "
                          f"{p['mass']:.2f} kg mu {p['mu']:.2f}")], axis=1))
        if term or trunc:
            break
    env.close()
    frames += [frames[-1]] * 5
    imageio.mimsave(MEDIA / f"{tag}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((560, 210), Image.LANCZOS) for x in frames]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{tag}.gif", save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    Image.fromarray(frames[len(frames) // 2]).save(MEDIA / f"{tag}_key.png", optimize=True)
    return {"chain": name, "timesteps": int(ck["num_timesteps"]), "seed": seed, "tried": tried,
            "frames": len(frames)}


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--interim" not in argv:
        sys.exit("用法：t602_report.py --interim <TAG> [--anim]（最終評估模式待各鏈到達預算點後加入）")
    tag = argv[argv.index("--interim") + 1]
    M = collect(tag)
    M["figures"] = plots(M, tag)
    if "--anim" in argv:
        M["anim"] = anim(M, tag)
    elif (DATA / f"{tag}.json").exists():  # 只重做資料與圖：沿用既有動畫紀錄
        prev = json.loads((DATA / f"{tag}.json").read_text())
        if "anim" in prev:
            M["anim"] = prev["anim"]
    M["git_head"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                   cwd=ROOT).stdout.strip()
    (DATA / f"{tag}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False))
    print(json.dumps({"projection": M["projection"], "rate": M["rate"],
                      "old": {n: (ch["old"] or {}).get("identical") for n, ch in M["chains"].items() if "old" in ch}},
                     indent=1, ensure_ascii=False))
