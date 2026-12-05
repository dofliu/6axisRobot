"""T208c 分析：由 t208c_report.py 的 JSON 算恢復率（Wilson 區間、McNemar）、升級/靜默失敗、偵測延遲、
恢復時間代價、理論對照（no_close 窗模型、抬高次數、Coulomb 不可恢復），畫圖並產生示範動畫。

PYTHONPATH=. python3 scripts/t208c_analyse.py [--nomedia]
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import faults as F  # noqa: E402
from sixaxis import recovery as R  # noqa: E402
from sixaxis.stats import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG = "2026-12-05_T208c"
MLAB = {"scripted": "scripted FSM", "scripted_rec": "scripted + recovery", "rl": "RL (SAC+demo)",
        "rl_fb": "RL + fallback"}
DETECT = ("grasp_miss", "no_close", "slip", "drop", "no_open", "collision", "stall", "misplaced", "timeout")
Z_B0 = 0.08  # 初始搬運時物件底面離台面高度 = h_carry（物件中心 z_obj0 + 0.08，底面 = 台面 + 0.08）


def _first_detect(r):
    ev = [e for e in r["events"] if e["kind"] in DETECT]
    return ev[0] if ev else None


def analyse(M):
    res = M["episodes"]
    cfg = M["cfg"]
    out = {"matrix": {}, "mcnemar": {}, "overhead": {}}
    nom_t = {(r["method"], r["seed"]): r["t_done"] for r in res if r["scen"] == "none"}
    for sc in M["scenarios"]:
        row = {}
        for m in M["methods"]:
            rr = [r for r in res if r["scen"] == sc and r["method"] == m]
            n, k = len(rr), sum(r["success"] for r in rr)
            fired = [r for r in rr if all(f["fired"] for f in r["faults"])] if sc != "none" else rr
            esc = sum(r["escalated"] for r in rr)
            silent = sum((not r["success"]) and (not r["escalated"]) for r in rr)
            high = [r for r in rr if r["h_release"] and max(r["h_release"]) > 0.02]
            lat = []
            for r in rr:
                d = _first_detect(r)
                if d is not None and r["faults"] and r["faults"][0]["fired"]:
                    lat.append(d["t"] - r["faults"][0]["t_fire"])
            ev = Counter(e["kind"] for r in rr for e in r["events"])
            over = [r["t_done"] - nom_t[(m, r["seed"])] for r in rr
                    if r["success"] and r["t_done"] is not None and nom_t.get((m, r["seed"])) is not None]
            row[m] = {
                "n": n, "k": k, "rate": k / n, "ci": wilson(k, n), "fired": len(fired),
                "succ_given_fired": (sum(r["success"] for r in fired) / len(fired)) if fired else None,
                "escalated": esc, "silent_fail": silent, "high_release": len(high),
                "high_release_success": sum(r["success"] for r in high),
                "h_release_max": max((max(r["h_release"]) for r in high), default=None),
                "drop": sum(r["drop"] for r in rr), "table_collision": sum(r["collision"] for r in rr),
                "fallback": sum(r["fallback"] for r in rr),
                "triggers": dict(Counter(r["trigger"] for r in rr if r["fallback"])),
                "events": dict(ev),
                "reasons": dict(Counter(r["reason"] for r in rr if r["escalated"])),
                "latency_med": float(np.median(lat)) if lat else None,
                "latency_p90": float(np.percentile(lat, 90)) if lat else None, "n_latency": len(lat),
                "t_done_mean": float(np.mean([r["t_done"] for r in rr if r["t_done"] is not None])) if k else None,
                "overhead_med": float(np.median(over)) if over else None,
                "overhead_p90": float(np.percentile(over, 90)) if over else None,
                "obst_fmax_med": float(np.median([r["obst_fmax"] for r in rr])) if sc == "obstacle" else None,
                "obst_hit": sum(r["obst_fmax"] > 1.0 for r in rr) if sc == "obstacle" else None,
            }
            if sc == "none" and m == "scripted_rec":
                tm = np.array([r["trk_max"] for r in rr])
                row[m]["trk_max"] = {"max": float(tm.max()), "p99": float(np.percentile(tm, 99)),
                                     "median": float(np.median(tm)), "e_col": cfg["e_col"]}
        out["matrix"][sc] = row
        for a, b in (("scripted", "scripted_rec"), ("rl", "rl_fb")):
            sa = {r["seed"]: r["success"] for r in res if r["scen"] == sc and r["method"] == a}
            sb = {r["seed"]: r["success"] for r in res if r["scen"] == sc and r["method"] == b}
            out["mcnemar"][f"{sc}:{a}->{b}"] = C.mcnemar_exact([sa[s] for s in sorted(sa)], [sb[s] for s in sorted(sa)])
    # 全部故障情境合計（不含 none）：暫態（可恢復）與永久分開
    agg = {}
    for grp, scs in (("transient", [s for s in M["scenarios"] if s not in ("none", *R.PERMANENT)]),
                     ("permanent", list(R.PERMANENT))):
        agg[grp] = {}
        for m in M["methods"]:
            rr = [r for r in res if r["scen"] in scs and r["method"] == m]
            k = sum(r["success"] for r in rr)
            agg[grp][m] = {"n": len(rr), "k": k, "rate": k / len(rr), "ci": wilson(k, len(rr)),
                           "escalated": sum(r["escalated"] for r in rr),
                           "silent_fail": sum((not r["success"]) and not r["escalated"] for r in rr),
                           "handled": sum(r["success"] or r["escalated"] for r in rr)}
    out["aggregate"] = agg
    out["theory"] = theory(M)
    return out


def theory(M):
    cfg = M["cfg"]
    dt_c = 0.05
    T_chk = (cfg["n_check"] - 1) * dt_c
    t_cl = M["closing"]["t_cl"]
    th = {"T_chk": T_chk, "t_cl": t_cl}
    # (1) no_close 窗模型：每次閉合的失敗與否 vs close_fails
    rows = [r for r in M["episodes"] if r["scen"] == "no_close" and r["method"] == "scripted_rec"] + M["d_sweep"]
    agree = tot = 0
    mism = []
    for r in rows:
        st = r["faults"][0]
        if not st["fired"]:
            continue
        nc = [e["t"] for e in r["events"] if e["kind"] == "no_close"]
        for tc in r["t_closes"]:
            obs = any(tc < t <= tc + T_chk + 1e-6 for t in nc)
            pred = R.close_fails(tc, st["t_fire"], st["t_end"], T_chk, t_cl)
            tot += 1
            agree += obs == pred
            if obs != pred and len(mism) < 10:
                mism.append({"seed": r["seed"], "t_close": tc, "t_fire": st["t_fire"], "t_end": st["t_end"],
                             "obs": obs, "pred": pred})
    th["close_model"] = {"agree": agree, "total": tot, "mismatch": mism}
    # (2) D 掃描：恢復率、升級率、閉合次數
    th["d_sweep"] = []
    for D in sorted({r["D"] for r in M["d_sweep"]}):
        rr = [r for r in M["d_sweep"] if r["D"] == D]
        nfail = [sum(R.close_fails(tc, r["faults"][0]["t_fire"], r["faults"][0]["t_end"], T_chk, t_cl)
                     for tc in r["t_closes"]) for r in rr]
        th["d_sweep"].append({"D": D, "n": len(rr), "success": sum(r["success"] for r in rr),
                              "escalated": sum(r["escalated"] for r in rr),
                              "closes_mean": float(np.mean([len(r["t_closes"]) for r in rr])),
                              "fail_closes_mean": float(np.mean(nfail)),
                              "t_retry": _retry_period(rr)})
    # (3) h 掃描：持握中受阻（collision/stall）次數 vs raises_needed
    th["h_sweep"] = []
    for h in sorted({r["h"] for r in M["h_sweep"]}):
        rr = [r for r in M["h_sweep"] if r["h"] == h]
        nh = [sum(e["kind"] in ("collision", "stall") and e["phase"] in ("lift", "carry", "lower")
                  for e in r["events"]) for r in rr]
        nf = [sum(e["kind"] in ("collision", "stall") and e["phase"] not in ("lift", "carry", "lower")
                  for e in r["events"]) for r in rr]
        th["h_sweep"].append({"h": h, "n": len(rr), "success": sum(r["success"] for r in rr),
                              "escalated": sum(r["escalated"] for r in rr),
                              "pred": R.raises_needed(h, Z_B0, cfg["dh"]),
                              "pred_c5": R.raises_needed(h, Z_B0, cfg["dh"], 0.005),
                              "hold_blocks": dict(Counter(nh)), "free_blocks": dict(Counter(nf)),
                              "obst_hit": sum(r["obst_fmax"] > 1.0 for r in rr),
                              "fmax_med": float(np.median([r["obst_fmax"] for r in rr]))})
    # (4) 永久夾持力下降：Coulomb 預測不可恢復
    th["slip_perm"] = {"F_low": 0.5, "F_min": M["f_min"], "unrecoverable_pred": 0.5 < M["f_min"]}
    # (5) 不受控鬆放高度 → 著地速度
    hs = [max(r["h_release"]) for r in M["episodes"]
          if r["scen"] == "no_open" and r["method"] == "scripted" and r["h_release"]]
    th["no_open_release"] = {"h_med": float(np.median(hs)) if hs else None,
                             "v_impact_med": R.impact_speed(float(np.median(hs))) if hs else None}
    return th


def _retry_period(rr):
    d = [np.diff(r["t_closes"]) for r in rr if len(r["t_closes"]) > 1]
    d = np.concatenate(d) if d else np.array([])
    return float(np.median(d)) if d.size else None


# ---------------------------------------------------------------------- 圖
COL = {"scripted": "#9aa5b1", "scripted_rec": "#1f6feb", "rl": "#f2b880", "rl_fb": "#d9480f"}


def figures(M, A):
    scs = M["scenarios"]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    w = 0.2
    for j, m in enumerate(M["methods"]):
        x = np.arange(len(scs)) + (j - 1.5) * w
        v = [A["matrix"][s][m]["rate"] * 100 for s in scs]
        ci = np.array([A["matrix"][s][m]["ci"] for s in scs]) * 100
        ax.bar(x, v, w, color=COL[m], label=MLAB[m])
        ax.errorbar(x, v, yerr=[np.clip(np.array(v) - ci[:, 0], 0, None), np.clip(ci[:, 1] - np.array(v), 0, None)], fmt="none", ecolor="k", lw=0.7)
    ax.set_xticks(np.arange(len(scs)), scs)
    ax.set_ylabel("success [%] (Wilson 95 % CI)")
    ax.set_ylim(0, 105)
    ax.legend(ncol=4, fontsize=8, loc="lower left")
    ax.set_title("T208c: success under T301 faults (200 test seeds each, 16 s episodes)")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_rates.png", dpi=110)
    plt.close(fig)

    # 結果分解：成功 / 升級（呼叫人員）/ 靜默失敗
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, m in zip(axs, M["methods"], strict=True):
        s = np.array([A["matrix"][sc][m]["k"] for sc in scs])
        e = np.array([sum((not r["success"]) and r["escalated"] for r in M["episodes"]
                          if r["scen"] == sc and r["method"] == m) for sc in scs])
        f = np.array([A["matrix"][sc][m]["silent_fail"] for sc in scs])
        y = np.arange(len(scs))
        ax.barh(y, s, color="#2f9e44", label="success")
        ax.barh(y, e, left=s, color="#f59f00", label="escalated (operator)")
        ax.barh(y, f, left=s + e, color="#c92a2a", label="silent failure")
        ax.set_title(MLAB[m], fontsize=10)
        ax.set_yticks(y, scs)
        ax.set_xlim(0, 200)
        ax.invert_yaxis()
    axs[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_outcomes.png", dpi=110)
    plt.close(fig)

    th = A["theory"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ds = th["d_sweep"]
    D = [d["D"] for d in ds]
    ax[0].plot(D, [100 * d["success"] / d["n"] for d in ds], "o-", label="recovered (success)")
    ax[0].plot(D, [100 * d["escalated"] / d["n"] for d in ds], "s--", label="escalated")
    ax2 = ax[0].twinx()
    ax2.plot(D, [d["fail_closes_mean"] for d in ds], "^:", color="gray", label="failed closes (model)")
    ax2.axhline(M["cfg"]["N_grasp"], color="gray", lw=0.6)
    ax2.set_ylabel("failed closes per episode")
    ax[0].set_xlabel("no-close fault duration D [s]")
    ax[0].set_ylabel("[%]")
    ax[0].legend(fontsize=7, loc="center left")
    ax[0].set_title("re-grasp vs fault duration (20 seeds)")
    hs = th["h_sweep"]
    H = [d["h"] for d in hs]
    mean_blocks = [sum(k * v for k, v in d["hold_blocks"].items()) / d["n"] for d in hs]
    ax[1].plot(np.array(H) * 100, mean_blocks, "o-", label="measured re-plans (carry)")
    ax[1].plot(np.array(H) * 100, [d["pred"] for d in hs], "kx", ms=9, label="k* = ⌈(h − z_b0)/Δh⌉, c = 0")
    ax[1].plot(np.array(H) * 100, [d["pred_c5"] for d in hs], "r+", ms=11, label="k*, clearance c = 5 mm")
    ax[1].set_xlabel("obstacle height h [cm]")
    ax[1].set_ylabel("re-plans per episode")
    ax[1].legend(fontsize=7)
    ax[1].set_title("via-point re-planning vs obstacle height")
    tm = [r["trk_max"] for r in M["episodes"] if r["scen"] == "none" and r["method"] == "scripted_rec"]
    ax[2].hist(np.array(tm) * 1e3, bins=25, color="#1f6feb")
    ax[2].axvline(M["cfg"]["e_col"] * 1e3, color="r", ls="--", label="e_col")
    ax[2].set_xlabel("nominal max tracking error while holding [mrad]")
    ax[2].set_ylabel("episodes")
    ax[2].legend(fontsize=8)
    ax[2].set_title("collision threshold margin (200 nominal)")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_theory.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.6))
    data, labs = [], []
    nom_t = {(r["method"], r["seed"]): r["t_done"] for r in M["episodes"] if r["scen"] == "none"}
    for sc in scs[1:]:
        for m in ("scripted_rec", "rl_fb"):
            over = [r["t_done"] - nom_t[(m, r["seed"])] for r in M["episodes"]
                    if r["scen"] == sc and r["method"] == m and r["success"] and r["t_done"] is not None
                    and nom_t.get((m, r["seed"])) is not None]
            data.append(over if over else [np.nan])
            labs.append(f"{sc}\n{'rec' if m == 'scripted_rec' else 'fb'}")
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(labs) + 1), labs, fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("completion time − same-seed nominal [s]")
    ax.set_title("time cost of recovery (successful episodes)")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_overhead.png", dpi=110)
    plt.close(fig)


def curves():
    """scripted_rec、障礙物 h = 0.12 m（種子 1008）：關節角/速度/力矩/追蹤誤差與事件。"""
    env, _ = C.make("place", "scripted", max_steps=R.MAX_STEPS)
    pol = R.RecoveryPlacePolicy(env)
    r = R.run_recovery_episode(env, pol, 1008, [F.FaultSpec("obstacle", level=0.12)], record=True)
    env.close()
    L = r["log"]
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    for i in range(6):
        ax[0].plot(L["t"], L["q"][:, i], label=f"q{i + 1}")
        ax[1].plot(L["t"], L["qd"][:, i])
        ax[2].plot(L["t"], L["tau"][:, i])
    trk = np.max(np.abs(L["q_ref"] - L["q"]), axis=1)
    ax[3].plot(L["t"], trk * 1e3, label="‖q_ref − q‖∞ [mrad]")
    ax[3].axhline(R.RecoveryConfig().e_col * 1e3, color="r", ls="--", lw=0.8, label="e_col")
    ax[3].plot(L["t"], (L["obj"][:, 2] - 0.125) * 1e3, label="object height above rest [mm]")
    for e in r["events"]:
        for a in ax:
            a.axvline(e["t"], color={"collision": "r", "verified": "g"}.get(e["kind"], "orange"), ls=":", lw=1)
    ax[0].legend(ncol=6, fontsize=7)
    ax[3].legend(fontsize=8)
    for a, lab in zip(ax, ["q [rad]", "q̇ [rad/s]", "τ [N·m]", "[mrad] / [mm]"], strict=True):
        a.set_ylabel(lab)
    ax[3].set_xlabel("t [s]")
    ax[0].set_title("scripted + recovery, 12 cm obstacle (seed 1008): red = collision → back-off + raise")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)
    return {"events": [(e["t"], e["kind"]) for e in r["events"]], "success": r["success"]}


EPIS = [("scripted_rec", "no_close", [F.FaultSpec("gripper", mode="no_close", duration=1.5)], 1001,
         "gripper no-close 1.5 s -> re-grasp"),
        ("scripted_rec", "obstacle", [F.FaultSpec("obstacle", level=0.12)], 1008,
         "unmodelled 12 cm obstacle -> re-plan"),
        ("scripted_rec", "bump", [F.FaultSpec("move", level=0.04, trigger="released")], 1006,
         "bumped after release -> verify, re-place"),
        ("rl_fb", "slip_tr", R.scenarios()["slip_tr"], 1002, "RL + slip 0.5 N -> fallback FSM")]


def label(img, lines):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for i, (txt, col) in enumerate(lines):
        d.text((6, 4 + 13 * i), txt, fill=col)
    return np.asarray(im)


def anim():
    cols, meta = [], []
    for method, scen, specs, seed, title in EPIS:
        if method == "rl_fb":
            import torch

            torch.set_num_threads(2)
            env, rl = C.make("place", "sac_place_demo_s1", max_steps=R.MAX_STEPS, render_mode="rgb_array",
                             render_size=(320, 240))
            pol = R.FallbackPolicy(env, rl)
        else:
            env, _ = C.make("place", "scripted", max_steps=R.MAX_STEPS, render_mode="rgb_array",
                            render_size=(320, 240))
            pol = R.RecoveryPlacePolicy(env)
        frames = []
        orig = env.step

        def step(a, frames=frames, title=title, env=env, orig=orig, pol=pol):
            out = orig(a)
            if env.k % 2 == 0:
                lines = [(f"{title}", (20, 20, 20)), (f"t = {env.k * env.dt_c:.1f} s  phase: {pol.phase}",
                                                      (30, 30, 160))]
                evs = list(getattr(pol, "events", []))
                if hasattr(pol, "rec") and pol.fallback:
                    evs += pol.rec.events
                det = [e for e in evs if e["kind"] not in ("verified",)]
                if det:
                    lines.append((f"last event: {det[-1]['kind']} @ {det[-1]['t']:.2f} s", (200, 30, 30)))
                if out[4].get("success"):
                    lines.append(("placed OK", (20, 120, 40)))
                frames.append(label(env.render(), lines))
            return out

        env.step = step
        r = R.run_recovery_episode(env, pol, seed, specs)
        env.__dict__.pop("step", None)
        # 成功保持 1 s 後截斷（其餘只是停在退離點）
        if r["t_done"] is not None:
            frames = frames[:int((r["t_done"] + 1.0) / 0.1) + 1]
        frames += [frames[-1]] * 6
        cols.append(frames)
        meta.append({"method": method, "scen": scen, "seed": seed, "success": r["success"],
                     "events": [(e["t"], e["kind"]) for e in r["events"]]})
        env.close()
    n = max(len(c) for c in cols)

    def at(c, k):
        return c[min(k, len(c) - 1)]

    frames = [np.concatenate([np.concatenate([at(cols[0], k), at(cols[1], k)], axis=1),
                              np.concatenate([at(cols[2], k), at(cols[3], k)], axis=1)], axis=0)
              for k in range(n)]
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, quality=7)
    small = [np.asarray(Image.fromarray(f).resize((400, 300))) for f in frames[::2]]
    imageio.mimsave(MEDIA / f"{TAG}.gif", small, duration=0.2, loop=0)
    for nm, idx in (("start", 0), ("mid", n // 2), ("end", n - 1)):
        imageio.imwrite(MEDIA / f"{TAG}_{nm}.png", frames[idx])
    return {"frames": n, "episodes": meta}


def side_views():
    """障礙物回合：偵測碰撞並退離的時刻，兩個視角。"""
    env, _ = C.make("place", "scripted", max_steps=R.MAX_STEPS)
    pol = R.RecoveryPlacePolicy(env)
    inj = F.FaultInjector(env, [F.FaultSpec("obstacle", level=0.12)])
    pol.seed = 1008
    obs, _ = env.reset(seed=1008)
    pol.reset()
    shot = None
    for _ in range(env.max_steps):
        obs, *_ = env.step(pol(obs))
        if pol.phase == "backoff":
            shot = [env.pbr.render(target=(0.47, 0.12, 0.2), distance=0.9, yaw=y, pitch=-12, size=(400, 300))
                    for y in (90, 0)]
            break
    inj.close()
    env.close()
    if shot:
        imageio.imwrite(MEDIA / f"{TAG}_collision_views.png", np.concatenate(shot, axis=1))


def main():
    M = json.loads((DATA / f"{TAG}.json").read_text())
    A = analyse(M)
    figures(M, A)
    if "--nomedia" not in sys.argv:
        A["curves"] = curves()
        A["anim"] = anim()
        side_views()
    (DATA / f"{TAG}_summary.json").write_text(json.dumps(A, indent=1, default=float, ensure_ascii=False))
    print(json.dumps(A["aggregate"], default=float))
    print(json.dumps(A["theory"], default=float)[:4000])


if __name__ == "__main__":
    main()
