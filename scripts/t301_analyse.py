"""T301 分析：由 t301_report.py 的 JSON 算統計（Wilson 區間、McNemar）、畫圖、產生多故障動畫。

PYTHONPATH=. python3 scripts/t301_analyse.py [--nomedia]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import faults as F  # noqa: E402
from sixaxis.rlplace import run_place_episode  # noqa: E402
from sixaxis.stats import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG = "2026-12-05_T301"
PLAB = {"scripted": "scripted FSM", "sac_place_demo_s1": "RL (SAC+demo)"}


def analyse(M):
    res = M["episodes"]
    out = {"matrix": {}, "mcnemar": {}}
    for sc in M["scenarios"]:
        row = {}
        for p in M["policies"]:
            rr = [r for r in res if r["scen"] == sc and r["policy"] == p]
            k, n = sum(r["success"] for r in rr), len(rr)
            fired = [r for r in rr if all(f["fired"] for f in r["faults"])] if sc != "none" else rr
            tf = [r["faults"][0]["t_fire"] for r in rr if r["faults"] and r["faults"][0]["fired"]]
            row[p] = {"n": n, "k": k, "rate": k / n, "ci": wilson(k, n), "fired": len(fired),
                      "succ_given_fired": (sum(r["success"] for r in fired) / len(fired)) if fired else None,
                      "drop": sum(r["drop"] for r in rr), "collision": sum(r["collision"] for r in rr),
                      "tipped": sum(r["tipped"] for r in rr),
                      "t_fire_med": float(np.median(tf)) if tf else None,
                      "t_cycle_mean": float(np.mean([r["t_success"] for r in rr if r["t_success"] is not None]))
                      if k else None,
                      "level_range": [float(min(r["faults"][0]["level"] for r in rr)),
                                      float(max(r["faults"][0]["level"] for r in rr))] if sc != "none" else None}
        out["matrix"][sc] = row
        a = {r["seed"]: r["success"] for r in res if r["scen"] == sc and r["policy"] == M["policies"][0]}
        b = {r["seed"]: r["success"] for r in res if r["scen"] == sc and r["policy"] == M["policies"][1]}
        out["mcnemar"][sc] = C.mcnemar_exact([a[s] for s in sorted(a)], [b[s] for s in sorted(a)])
    # 相對標稱的配對「被故障破壞」比例（標稱成功的情境中，故障後失敗）
    out["broken"] = {}
    for p in M["policies"]:
        nom = {r["seed"]: r["success"] for r in res if r["scen"] == "none" and r["policy"] == p}
        out["broken"][p] = {}
        for sc in M["scenarios"]:
            if sc == "none":
                continue
            ss = {r["seed"]: r["success"] for r in res if r["scen"] == sc and r["policy"] == p}
            base = [s for s in nom if nom[s]]
            out["broken"][p][sc] = {"n_nom_ok": len(base), "broken": sum(not ss[s] for s in base),
                                    "rescued": sum(ss[s] for s in nom if not nom[s])}
    rp = M["repro"]
    out["repro"] = {"n": len(rp), "same": sum(r["same"] for r in rp), "scenario_same": sum(r["scenario_same"] for r in rp)}
    sl = M["slip_sweep"]
    out["slip"] = []
    for f in sorted({r["f_low"] for r in sl}):
        rr = [r for r in sl if r["f_low"] == f]
        k = sum(r["success"] for r in rr)
        out["slip"].append({"f_low": f, "n": len(rr), "k": k, "rate": k / len(rr), "ci": wilson(k, len(rr)),
                            "fired": sum(r["fired"] for r in rr),
                            "az_med": float(np.median([r["az_max"] for r in rr]))})
    out["f_min"] = M["f_min"]
    # 邊界帶內（F_min < F_low）仍失敗者所需的向上加速度 a_z = 2μF/m − g（反推，非量測）
    out["az_needed"] = {f: 2 * 0.8 * f / 0.2 - 9.81 for f in (1.3, 1.4)}
    out["delay_lag"] = M["delay_lag"]
    out["derate"] = M["derate"]
    out["wall_main_s"], out["wall_total_s"] = M["wall_main_s"], M["wall_total_s"]
    return out


def figures(M, A):
    sc = M["scenarios"]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(sc))
    for j, (p, col) in enumerate(zip(M["policies"], ["#2a6fb0", "#d0702a"], strict=True)):
        r = [A["matrix"][s][p]["rate"] * 100 for s in sc]
        ci = np.array([A["matrix"][s][p]["ci"] for s in sc]) * 100
        ax.bar(x + (j - 0.5) * 0.38, r, 0.38, color=col, label=PLAB[p],
               yerr=np.maximum([np.array(r) - ci[:, 0], ci[:, 1] - np.array(r)], 0), capsize=2)
    ax.set_xticks(x, sc, rotation=20)
    ax.set_ylabel("success [%] (Wilson 95 % CI)")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.set_title("T301: place task under injected faults (seeds 1000-1199)")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_matrix.png", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    s = A["slip"]
    f = [r["f_low"] for r in s]
    ci = np.array([r["ci"] for r in s]) * 100
    ax[0].errorbar(f, [r["rate"] * 100 for r in s], yerr=np.maximum([[r["rate"] * 100 - c[0] for r, c in zip(s, ci, strict=True)],
                                                          [c[1] - r["rate"] * 100 for r, c in zip(s, ci, strict=True)]], 0),
                   fmt="o-", capsize=3)
    ax[0].axvline(A["f_min"], color="r", ls="--", label=f"F_min = mg/2μ = {A['f_min']:.2f} N")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("grip force after fault F_low [N]")
    ax[0].set_ylabel("scripted success [%]")
    ax[0].legend(fontsize=8)
    ax[0].set_title("slip fault vs Coulomb limit (40 seeds/level)")
    d = A["delay_lag"]
    ax[1].plot([r["delay"] * 1e3 for r in d], [abs(r["lag"]) * 1e3 for r in d], "o", label="sim |q_ref - q|")
    ax[1].plot([r["delay"] * 1e3 for r in d], [abs(r["theory"]) * 1e3 for r in d], "k--", label="theory |q̇_d| T_d")
    ax[1].set_xlabel("delay T_d [ms]")
    ax[1].set_ylabel("steady ramp lag [mrad]")
    ax[1].legend(fontsize=8)
    ax[1].set_title(f"delay fault: ramp lag (joint {d[-1]['joint'] + 1})")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_theory.png", dpi=100)
    plt.close(fig)


def curves():
    """腳本 FSM、slip(F_low = 0.5 N) 回合的關節角/速度/力矩/誤差曲線。"""
    env, pol = C.make("place", "scripted")
    inj = F.FaultInjector(env, [F.FaultSpec("slip", level=0.5)])
    r = run_place_episode(env, pol, 1000, record=True)
    st = inj.stats()[0]
    inj.close()
    env.close()
    L = r["log"]
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    for i in range(6):
        ax[0].plot(L["t"], L["q"][:, i], label=f"q{i + 1}")
        ax[1].plot(L["t"], L["qd"][:, i])
        ax[2].plot(L["t"], L["tau"][:, i])
    ax[3].plot(L["t"], L["e_goal"] * 1e3, label="‖p_obj − goal‖")
    ax[3].plot(L["t"], (L["obj"][:, 2] - 0.125) * 1e3, label="object height")
    for a in ax:
        a.axvline(st["t_fire"], color="r", ls=":", lw=1)
    ax[0].legend(ncol=6, fontsize=7)
    ax[3].legend(fontsize=8)
    for a, lab in zip(ax, ["q [rad]", "q̇ [rad/s]", "τ [N·m]", "[mm]"], strict=True):
        a.set_ylabel(lab)
    ax[3].set_xlabel("t [s]")
    ax[0].set_title(f"scripted FSM, slip fault F_low = 0.5 N fired at t = {st['t_fire']:.2f} s (seed 1000)")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)
    return {"t_fire": st["t_fire"], "success": r["success"]}


EPIS = [("move", 1001, "move 2-6 cm"), ("slip", 1000, "slip F=0.5 N"), ("noise", 1002, "noise burst 10 mm"),
        ("delay", 1003, "delay 20-60 ms"), ("grip_no_close", 1004, "gripper no-close"),
        ("grip_drop", 1005, "gripper drop")]


def label(img, lines):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for i, (txt, col) in enumerate(lines):
        d.text((6, 4 + 13 * i), txt, fill=col)
    return np.asarray(im)


def anim():
    cols, meta = [], []
    for scen, seed, title in EPIS:
        env, pol = C.make("place", "scripted", render_mode="rgb_array", render_size=(320, 240))
        inj = F.FaultInjector(env, F.catalogue()[scen])
        frames = []
        orig = env.step

        def step(a, frames=frames, title=title, inj=inj, env=env, orig=orig):
            out = orig(a)
            if env.k % 2 == 0:
                st = inj.stats()[0]
                lines = [(f"{title}  t = {env.k * env.dt_c:.1f} s", (20, 20, 20))]
                if st["fired"]:
                    lines.append((f"FAULT @ {st['t_fire']:.2f} s (level {st['level']:.3g})", (200, 30, 30)))
                if out[4].get("success"):
                    lines.append(("placed OK", (20, 120, 40)))
                frames.append(label(env.render(), lines))
            return out

        env.step = step
        r = run_place_episode(env, inj.wrap_policy(pol), seed)
        env.__dict__.pop("step", None)
        inj.close()
        frames += [frames[-1]] * 6
        cols.append(frames)
        meta.append({"scen": scen, "seed": seed, "success": r["success"]})
        env.close()
    n = max(len(c) for c in cols)

    def at(c, k):
        return c[min(k, len(c) - 1)]

    frames = [np.concatenate([np.concatenate([at(cols[i], k) for i in range(3)], axis=1),
                              np.concatenate([at(cols[i], k) for i in range(3, 6)], axis=1)], axis=0)
              for k in range(n)]
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, quality=7)
    small = [np.asarray(Image.fromarray(f).resize((480, 240))) for f in frames[::2]]
    imageio.mimsave(MEDIA / f"{TAG}.gif", small, duration=0.2, loop=0)
    for nm, idx in (("start", 0), ("mid", n // 2), ("end", n - 1)):
        imageio.imwrite(MEDIA / f"{TAG}_{nm}.png", frames[idx])
    return {"frames": n, "episodes": meta}


def side_views():
    """slip 回合觸發後 0.3 s 的兩個視角（正面/側面）。"""
    env, pol = C.make("place", "scripted")
    inj = F.FaultInjector(env, [F.FaultSpec("slip", level=0.5)])
    obs, _ = env.reset(seed=1000)
    pol.reset()
    shot = None
    for _ in range(env.max_steps):
        obs, *_ = env.step(pol(obs))
        st = inj.stats()[0]
        if st["fired"] and env.k * env.dt_c >= st["t_fire"] + 0.3:
            shot = [env.pbr.render(target=(0.45, 0.0, 0.2), distance=1.1, yaw=y, pitch=-15, size=(400, 300))
                    for y in (90, 10)]
            break
    inj.close()
    env.close()
    if shot:
        imageio.imwrite(MEDIA / f"{TAG}_slip_views.png", np.concatenate(shot, axis=1))


def main():
    M = json.loads((DATA / f"{TAG}.json").read_text())
    A = analyse(M)
    figures(M, A)
    if "--nomedia" not in sys.argv:
        A["curves"] = curves()
        A["anim"] = anim()
        side_views()
    (DATA / f"{TAG}_summary.json").write_text(json.dumps(A, indent=1, default=float))
    print(json.dumps({k: A[k] for k in ("repro", "slip", "az_needed")}, default=float)[:8000])


if __name__ == "__main__":
    main()
