"""T208b 分析：讀 t208b_report.py 的 JSON → 混淆矩陣/誤報漏報（Wilson 區間）、故障 × 偵測器表、延遲、
ROC（門檻掃描）、理論對照（Coulomb 夾持力、視覺 Rice 模型、觀測器階躍）、圖、訊號曲線與動畫。

PYTHONPATH=.:scripts python3 scripts/t208b_analyse.py          # 分析＋圖＋動畫
PYTHONPATH=.:scripts python3 scripts/t208b_analyse.py --nomedia # 只分析與圖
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
from sixaxis import detect as D  # noqa: E402
from sixaxis.stats import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG = "2026-12-04_T208b"
PLAB = {"scripted": "scripted FSM", "sac_place_demo_s1": "RL SAC+demo"}
F_MIN = 0.2 * 9.81 / (2 * 0.8)


def rate(k, n):
    lo, hi = wilson(k, n) if n else (np.nan, np.nan)
    return {"k": int(k), "n": int(n), "p": (k / n) if n else None, "lo": lo, "hi": hi}


def conf(res, kind):
    c = D.confusion(res, kind)
    d = np.array(c["delay"]) if c["delay"] else np.array([np.nan])
    return {"tp": c["tp"], "fn": c["fn"], "fp": c["fp"], "tn": c["tn"],
            "miss": rate(c["fn"], c["tp"] + c["fn"]), "fa": rate(c["fp"], c["fp"] + c["tn"]),
            "delay_med": float(np.nanmedian(d)), "delay_p95": float(np.nanpercentile(d, 95)) if c["delay"] else None,
            "delay_min": float(np.nanmin(d))}


def roc(res, kind, score, grid, gt_key=None):
    """alarm(x) ⇔ score(r) > x；回傳每個 x 的 (漏報率, 誤報率)。"""
    gk = gt_key or kind
    pos = [score(r) for r in res if r["gt"][gk]]
    neg = [score(r) for r in res if not r["gt"][gk]]
    pos, neg = np.array(pos, float), np.array(neg, float)
    return [{"x": float(x), "miss": float(np.mean(~(pos > x))) if len(pos) else None,
             "fa": float(np.mean(neg > x)) if len(neg) else None} for x in grid]


def analyse(M):
    res = M["results"]
    out = {"n": len(res), "calib": {k: M["calib"][k] for k in ("n", "n_clean", "max_rc", "th", "e_sat",
                                                                 "n_gt_collision", "gt_collision_by_policy",
                                                                 "max_track")}}
    out["overall"] = {k: conf(res, k) for k in D.KINDS}
    out["by_policy"] = {p: {k: conf([r for r in res if r["policy"] == p], k) for k in D.KINDS} for p in PLAB}
    # 故障 × 偵測器：真值率與報警率
    tab = {}
    for p in PLAB:
        for f in D.FAULTS:
            rr = [r for r in res if r["policy"] == p and r["fault"] == f]
            tab[f"{p}|{f}"] = {"n": len(rr), "success": float(np.mean([r["success"] for r in rr])),
                               "gt": {k: int(sum(r["gt"][k] for r in rr)) for k in D.KINDS},
                               "alarm": {k: int(sum(r["alarm"][k] for r in rr)) for k in D.KINDS},
                               "tp": {k: int(sum(r["gt"][k] and r["alarm"][k] for r in rr)) for k in D.KINDS}}
    out["table"] = tab
    # 任務層：回合失敗 vs 報警（T207c 混合策略所需的「失敗偵測」）。兩種報警集合：
    # all＝五類任一；fail＝只用「任務結果」類（grasp/slip/offset；collision/saturation 屬製程異常，不代表任務失敗）
    out["task"] = {}
    # fail_hold＝fail ＋ 回合結束仍閉爪（控制器自知；未放下 → cam 為 None，時間記為回合末 8 s）
    for nm, ks in (("all", D.KINDS), ("fail", ("grasp", "slip", "offset")), ("fail_hold", ("grasp", "slip", "offset"))):
        def al(r, ks=ks, nm=nm):
            return any(r["alarm"][k] for k in ks) or (nm == "fail_hold" and r["cam"] is None)

        def tfirst(r, ks=ks):
            ts = [r["t_alarm"][k] for k in ks if r["t_alarm"][k] is not None]
            return min(ts) if ts else 8.0

        fail = [not r["success"] for r in res]
        a_ = [al(r) for r in res]
        tp = sum(f and a for f, a in zip(fail, a_, strict=True))
        fn = sum(f and not a for f, a in zip(fail, a_, strict=True))
        fp = sum((not f) and a for f, a in zip(fail, a_, strict=True))
        tn = sum((not f) and not a for f, a in zip(fail, a_, strict=True))
        tf = [tfirst(r) for r, f, a in zip(res, fail, a_, strict=True) if f and a]
        T = {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "miss": rate(fn, tp + fn), "fa": rate(fp, fp + tn),
             "t_first_med": float(np.median(tf)), "t_first_p95": float(np.percentile(tf, 95)),
             "frac_before_end": float(np.mean(np.array(tf) < 7.9)), "by_policy": {}}
        for p in PLAB:
            rr = [r for r in res if r["policy"] == p]
            f_ = [not r["success"] for r in rr]
            b_ = [al(r) for r in rr]
            T["by_policy"][p] = {
                "miss": rate(sum(x and not y for x, y in zip(f_, b_, strict=True)), sum(f_)),
                "fa": rate(sum(y and not x for x, y in zip(f_, b_, strict=True)), len(f_) - sum(f_)),
                "fa_nominal": rate(sum(al(r) and r["success"] for r in rr if r["fault"] == "none"),
                                   sum(r["success"] for r in rr if r["fault"] == "none"))}
        out["task"][nm] = T
    # 碰撞誤報拆解：同回合是否有次要真值 obj_contact
    fps = [r for r in res if r["alarm"]["collision"] and not r["gt"]["collision"]]
    out["collision_fp"] = {"n": len(fps), "with_obj_contact": sum(r["obj_contact"] is not None for r in fps),
                           "by_fault": {f: sum(r["fault"] == f for r in fps) for f in D.FAULTS},
                           "by_policy": {p: sum(r["policy"] == p for r in fps) for p in PLAB}}
    # 滑落真值拆解：漏報中多少回合任務仍成功（夾持中位移 > 5 mm 但沒掉，良性）
    out["slip_split"] = {}
    for p in PLAB:
        rr = [r for r in res if r["policy"] == p and r["gt"]["slip"]]
        ms = [r for r in rr if not r["alarm"]["slip"]]
        ff = [r for r in rr if not r["success"]]
        out["slip_split"][p] = {"gt": len(rr), "miss": len(ms), "miss_success": sum(r["success"] for r in ms),
                                "gt_fail": len(ff), "gt_fail_detected": sum(r["alarm"]["slip"] for r in ff)}
    # 漏報清單（每類最多 8 筆）
    out["misses"] = {k: [{"policy": r["policy"], "fault": r["fault"], "seed": r["seed"], "level": r["level"],
                          "alarms": [a for a, v in r["alarm"].items() if v]}
                         for r in res if r["gt"][k] and not r["alarm"][k]][:8] for k in D.KINDS}
    out["false_alarms"] = {k: [{"policy": r["policy"], "fault": r["fault"], "seed": r["seed"], "level": r["level"],
                                "gt": [a for a, v in r["gt"].items() if v]}
                               for r in res if r["alarm"][k] and not r["gt"][k]][:8] for k in D.KINDS}
    # ROC
    out["roc"] = {
        "collision": roc(res, "collision", lambda r: r["rho_col"], np.r_[0.25, 0.5, 0.75, 1.0, 1.5, 2, 3, 5, 10]),
        "saturation": roc(res, "saturation", lambda r: r["sat_run"] - 1e-9,
                          [0.0, 0.002, 0.006, 0.01, 0.02, 0.05, 0.1, 0.2]),
        "offset": roc([r for r in res if r["cam"] is not None and "e_xy" in r["cam"]], "offset",
                      lambda r: r["cam"]["e_xy"], [0.01, 0.015, 0.018, 0.02, 0.022, 0.025, 0.03]),
        "grasp": roc([r for r in res if r["w_dec"]], "grasp", lambda r: -min(r["w_dec"]),
                     [-0.049, -0.048, -0.047, -0.046, -0.045, -0.04, -0.03]),
        "slip_load": roc(res, "slip", lambda r: r["rho_load"], [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
        "slip_width": roc(res, "slip", lambda r: -r["dw_min"] if np.isfinite(r["dw_min"]) else -1.0,
                          [0.001, 0.002, 0.003, 0.005, 0.01, 0.02]),
    }
    # 理論對照 1：夾持力下降 vs 滑落（Coulomb F_min）
    sl = [r for r in res if r["fault"] == "slip" and r["fault_fired"]]
    pred = [r["level"] < F_MIN for r in sl]
    obs_ = [r["gt"]["slip"] for r in sl]
    out["slip_theory"] = {"n": len(sl), "F_min": F_MIN,
                          "agree": int(sum(a == b for a, b in zip(pred, obs_, strict=True))),
                          "disagree": [{"policy": r["policy"], "seed": r["seed"], "F": r["level"], "slip": r["gt"]["slip"]}
                                       for r, a, b in zip(sl, pred, obs_, strict=True) if a != b],
                          "F_max_slipped": max([r["level"] for r in sl if r["gt"]["slip"]], default=None),
                          "F_min_held": min([r["level"] for r in sl if not r["gt"]["slip"]], default=None)}
    # 理論對照 2：視覺量測誤差 σ_v 與 Rice 模型
    cam = [r for r in res if r["cam"] is not None and "xy" in r["cam"]
           and np.linalg.norm(np.array(r["cam"]["xy"]) - np.array(r["xy_true"])) < 0.02]
    err = np.array([np.array(r["cam"]["xy"]) - np.array(r["xy_true"]) for r in cam])
    sig = float(np.sqrt(np.mean(err**2)))
    bias = err.mean(axis=0)
    e_true = np.array([np.linalg.norm(np.array(r["xy_true"]) - np.array(r["goal"])) for r in cam])
    al = np.array([r["cam"]["e_xy"] > 0.02 for r in cam])
    bins = np.array([0, 0.01, 0.015, 0.018, 0.019, 0.02, 0.021, 0.022, 0.025, 0.03, 0.05])
    rows = []
    for a, b in zip(bins[:-1], bins[1:], strict=True):
        m = (e_true >= a) & (e_true < b)
        if m.sum():
            rows.append({"lo": float(a), "hi": float(b), "n": int(m.sum()), "emp": float(al[m].mean()),
                         "theory": float(np.mean([D.p_alarm_vision(e, 0.02, sig) for e in e_true[m]]))})
    out["vision"] = {"n": len(cam), "sigma_xy": sig, "bias": bias.tolist(),
                     "rmse_mm": float(1e3 * np.sqrt(np.mean(np.sum(err**2, axis=1)))),
                     "max_mm": float(1e3 * np.max(np.linalg.norm(err, axis=1))), "bins": rows,
                     "n_not_found": sum(r["cam"] is not None and "xy" not in r["cam"] for r in res)}
    out["observer_step"] = [{k: o[k] for k in ("F", "joint", "th", "t_cross", "t_theory", "err_max", "peak")}
                            for o in M["observer_step"]]
    out["wall_s"] = M["wall_s"]
    return out


# ---------------------------------------------------------------------- 圖
def figures(M, A):
    MEDIA.mkdir(parents=True, exist_ok=True)
    res = M["results"]
    # 圖 1：誤報/漏報（依策略）
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    xs = np.arange(len(D.KINDS))
    for j, (p, col) in enumerate(zip(PLAB, ("#333333", "#c0392b"), strict=True)):
        for a, key, ttl in ((ax[0], "miss", "miss rate (FN / positives)"),
                            (ax[1], "fa", "false-alarm rate (FP / negatives)")):
            v = [A["by_policy"][p][k][key] for k in D.KINDS]
            y = np.array([x["p"] if x["p"] is not None else np.nan for x in v])
            lo = np.array([x["lo"] for x in v])
            hi = np.array([x["hi"] for x in v])
            a.bar(xs + (j - 0.5) * 0.38, y, 0.36, color=col, label=PLAB[p],
                  yerr=[np.clip(np.nan_to_num(y - lo), 0, None), np.clip(np.nan_to_num(hi - y), 0, None)], capsize=3)
            for xi, x in zip(xs, v, strict=True):
                a.text(xi + (j - 0.5) * 0.38, (x["p"] or 0) + 0.02, f"{x['k']}/{x['n']}", ha="center", fontsize=6.5,
                       rotation=90, va="bottom")
            a.set_title(ttl, fontsize=10)
    for a in ax:
        a.set_xticks(xs, D.KINDS)
        a.set_ylim(0, 1.05)
        a.grid(axis="y", alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("T208b detectors vs ground truth — 2 policies x 6 conditions x 200 seeds (95% Wilson)", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_rates.png", dpi=110)
    plt.close(fig)

    # 圖 2：ROC
    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    names = {"collision": "collision: threshold scale s", "saturation": "saturation: debounce T_db [s]",
             "offset": "offset: vision tol [m]", "grasp": "grasp: -w threshold [m]",
             "slip_load": "slip (load): Delta/(mg) threshold", "slip_width": "slip (width): drop [m]"}
    chosen = {"collision": 1.0, "saturation": 0.02 - 1e-9, "offset": 0.02, "grasp": -0.045, "slip_load": 0.5,
              "slip_width": 0.003}
    for a, (k, ttl) in zip(ax.ravel(), names.items(), strict=True):
        R = A["roc"][k]
        fa = [r["fa"] for r in R]
        mi = [r["miss"] for r in R]
        a.plot(fa, mi, "o-", color="#1f6fb4")
        for r in R:
            a.annotate(f"{r['x']:g}", (r["fa"], r["miss"]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        c = min(R, key=lambda r: abs(r["x"] - chosen[k]))
        a.plot([c["fa"]], [c["miss"]], "s", ms=10, mfc="none", mec="#c0392b", mew=2)
        a.set_xlabel("false-alarm rate")
        a.set_ylabel("miss rate")
        a.set_title(ttl, fontsize=9)
        a.set_xlim(-0.02, 1.02)
        a.set_ylim(-0.02, 1.02)
        a.grid(alpha=0.3)
    fig.suptitle("T208b threshold sweeps (red square = setting used)", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_roc.png", dpi=110)
    plt.close(fig)

    # 圖 3：理論對照
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    sl = [r for r in res if r["fault"] == "slip" and r["fault_fired"]]
    for p, mk in zip(PLAB, ("o", "^"), strict=True):
        rr = [r for r in sl if r["policy"] == p]
        ax[0].scatter([r["level"] for r in rr], [r["gt"]["slip"] + (0.04 if p != "scripted" else 0) for r in rr],
                      marker=mk, s=14, alpha=0.6, label=PLAB[p])
    ax[0].axvline(F_MIN, color="k", ls="--", label=f"F_min = mg/(2mu) = {F_MIN:.2f} N")
    ax[0].set_xscale("log")
    ax[0].set_yticks([0, 1], ["held", "slipped"])
    ax[0].set_xlabel("grip force after fault F_low [N]")
    ax[0].legend(fontsize=7)
    ax[0].set_title("Coulomb grip limit vs simulated slip", fontsize=9)
    V = A["vision"]
    mid = [(b["lo"] + b["hi"]) / 2 * 1e3 for b in V["bins"]]
    ax[1].plot(mid, [b["emp"] for b in V["bins"]], "o", label="measured alarm rate")
    e = np.linspace(0, 0.05, 300)
    ax[1].plot(e * 1e3, [D.p_alarm_vision(x, 0.02, V["sigma_xy"]) for x in e], "-",
               label=f"Rice model sigma = {V['sigma_xy'] * 1e3:.2f} mm")
    ax[1].axvline(20, color="k", ls=":")
    ax[1].set_xlabel("true placement error e_xy [mm]")
    ax[1].set_ylabel("P(offset alarm)")
    ax[1].legend(fontsize=7)
    ax[1].set_title("vision offset check", fontsize=9)
    for o in M["observer_step"]:
        ax[2].plot(np.array(o["t"]) * 1e3, o["r_j"], "-", lw=1.5, label=f"r, F = {o['F']:g} N")
        ax[2].plot(np.array(o["t"]) * 1e3, o["pred_j"], "k:", lw=1)
    ax[2].set_xlim(-50, 600)
    ax[2].set_xlabel("time after force onset [ms]")
    ax[2].set_ylabel("residual joint 2 [N m]")
    ax[2].set_title("momentum observer step (dotted: J^T F low-passed, K_O = 25/s)", fontsize=9)
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_theory.png", dpi=110)
    plt.close(fig)

    # 圖 4：偵測延遲
    fig, ax = plt.subplots(1, 1, figsize=(7, 3.5))
    data = [[r["t_alarm"][k] - r["t_gt"][k] for r in res if r["gt"][k] and r["alarm"][k]] for k in D.KINDS]
    ax.boxplot([np.array(d) * 1e3 if d else [np.nan] for d in data], showfliers=True)
    ax.set_xticks(range(1, len(D.KINDS) + 1), D.KINDS)
    ax.set_ylabel("detection delay t_alarm - t_truth [ms]")
    ax.set_yscale("symlog", linthresh=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("detection delay of true positives", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_delay.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------- 訊號曲線與動畫
EPIS = [("scripted", "obstacle", 1003, "unmodelled obstacle"), ("scripted", "slip", 1000, "grip force drop"),
        ("scripted", "perception", 1002, "perception bias 31 mm"), ("scripted", "bump", 1002, "part bumped")]


def signals(M):
    """障礙物碰撞回合：關節角/速度/力矩、觀測器殘差 vs 門檻、指開口。"""
    th = np.array(M["calib"]["th"])
    env, pol = C.make("place", "scripted")
    cfg = D.DetectorConfig(th=th)
    mon = D.FailureMonitor(env, cfg)
    gt = D.GroundTruth(env, cfg, e_sat=M["calib"]["e_sat"])
    f = D.Fault(env, "obstacle")
    rec = []

    def on_step(e, m, g):
        q, qd = e.pbr.get_state()
        rec.append((m.t, *q, *qd, *np.asarray(e._last_tau if hasattr(e, "_last_tau") else np.zeros(6)),
                    float(np.mean(e.g.finger_pos()))))

    orig = env.pbr.apply_torques

    def cap(tau):
        env._last_tau = np.asarray(tau, float)
        return orig(tau)

    env.pbr.apply_torques = cap
    r = D.run_detect_episode(env, pol, 1003, f, mon, gt, record=True, on_step=on_step)
    env.pbr.apply_torques = orig
    tr = np.array(mon.trace)
    R = np.array(rec)
    t = R[:, 0]
    fig, ax = plt.subplots(5, 1, figsize=(9, 11), sharex=True)
    for i in range(6):
        ax[0].plot(t, R[:, 1 + i], label=f"q{i + 1}")
        ax[1].plot(t, R[:, 7 + i])
        ax[2].plot(t, R[:, 13 + i])
        ax[3].plot(tr[:, 0], np.abs(tr[:, 7 + i]) / th[i])
    ax[4].plot(t, 0.08 - 2 * R[:, 19], "k")
    ax[0].set_ylabel("q [rad]")
    ax[0].legend(ncol=6, fontsize=7)
    ax[1].set_ylabel("qdot [rad/s]")
    ax[2].set_ylabel("tau [N m]")
    ax[3].set_ylabel("|r_i - tau_pay,i| / th_i")
    ax[3].axhline(1.0, color="r", ls="--")
    ax[3].set_yscale("log")
    ax[4].set_ylabel("finger gap w [m]")
    ax[4].set_xlabel("t [s]")
    for k, col in (("collision", "r"), ("slip", "m"), ("saturation", "orange")):
        if r["t_alarm"][k] is not None:
            for a in ax:
                a.axvline(r["t_alarm"][k], color=col, ls=":", lw=1)
        if r["t_gt"][k] is not None:
            ax[3].axvline(r["t_gt"][k], color=col, ls="-", lw=0.8, alpha=0.5)
    ax[0].set_title(f"scripted FSM, obstacle h = {r['level'] * 1e3:.0f} mm, seed 1003: "
                    f"truth contact t = {r['t_gt']['collision']:.3f} s, alarm t = {r['t_alarm']['collision']:.3f} s",
                    fontsize=9)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)
    f.close()
    mon.detach()
    env.close()
    return {"seed": 1003, "t_gt": r["t_gt"], "t_alarm": r["t_alarm"], "level": r["level"]}


def label(img, lines):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for i, (txt, col) in enumerate(lines):
        d.text((6, 4 + 13 * i), txt, fill=col)
    return np.asarray(im)


def anim(M):
    th = np.array(M["calib"]["th"])
    cols = []
    for pname, fault, seed, title in EPIS:
        env, pol = C.make("place", pname, render_mode="rgb_array", render_size=(400, 300))
        cfg = D.DetectorConfig(th=th)
        mon = D.FailureMonitor(env, cfg)
        gt = D.GroundTruth(env, cfg, e_sat=M["calib"]["e_sat"])
        f = D.Fault(env, fault)
        frames = []

        def on_step(e, m, g, frames=frames, title=title):
            if len(frames) % 1 == 0 and int(round(m.t / e.dt_c)) % 2 == 0:
                lines = [(f"{title}  t = {m.t:.2f} s", (20, 20, 20))]
                for a in m.alarms:
                    lines.append((f"ALARM {a.kind} @ {a.t:.2f} s", (200, 30, 30)))
                for k, v in g.events.items():
                    if k in D.KINDS:
                        lines.append((f"truth {k} @ {v['t']:.2f} s", (30, 90, 200)))
                frames.append(label(e.render(), lines))

        r = D.run_detect_episode(env, pol, seed, f, mon, gt, on_step=on_step)
        last = frames[-1]
        extra = [("vision check: " + ("OFFSET ALARM" if r["alarm"]["offset"] else "placed OK")
                  + (f"  e = {r['cam']['e_xy'] * 1e3:.1f} mm" if r["cam"] and "e_xy" in r["cam"] else ""),
                  (200, 30, 30) if r["alarm"]["offset"] else (20, 120, 40))]
        frames += [label(last, extra)] * 8
        cols.append(frames)
        f.close()
        mon.detach()
        env.close()
    n = max(len(c) for c in cols)

    def at(c, k):
        return c[min(k, len(c) - 1)]

    frames = [np.concatenate([np.concatenate([at(cols[0], k), at(cols[1], k)], axis=1),
                              np.concatenate([at(cols[2], k), at(cols[3], k)], axis=1)], axis=0) for k in range(n)]
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, quality=7)
    small = [np.asarray(Image.fromarray(f).resize((400, 300))) for f in frames[::2]]
    imageio.mimsave(MEDIA / f"{TAG}.gif", small, duration=0.2, loop=0)
    for nm, idx in (("start", 0), ("mid", n // 2), ("end", n - 1)):
        imageio.imwrite(MEDIA / f"{TAG}_{nm}.png", frames[idx])
    return {"frames": n}


def main():
    M = json.loads((DATA / f"{TAG}.json").read_text())
    A = analyse(M)
    figures(M, A)
    if "--nomedia" not in sys.argv:
        A["signals"] = signals(M)
        A["anim"] = anim(M)
    (DATA / f"{TAG}_summary.json").write_text(json.dumps(A, indent=1, default=float))
    print(json.dumps({k: A[k] for k in ("overall", "task", "collision_fp", "slip_theory")}, default=float)[:6000])


if __name__ == "__main__":
    sys.exit(main())
