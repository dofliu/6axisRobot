"""F005 圖表與動畫：T208d 推移注入器落點的靜態體間隙檢查（舊注入器 vs F005）。

1. `--anim`：T208d move seed 61、51（QA 2026-12-09 新保留種子僅有的兩個失敗）各跑舊注入器（f005=False）與 F005，
   整回合照常模擬（不加地面，與評估逐位元相同），只渲染推移前 1 s 到後 9 s；兩臂並排、兩個視角。
   同時記錄被推移物件與最近鄰物的速度/位置（真值，量測用）、F005 臂的關節角/速度/力矩/追蹤誤差。
   → docs/media/<TAG>.mp4/.gif、關鍵畫面 PNG、`_eject.png`（被推移物件速度）、`_joint_curves.png`；
   紀錄 data/<TAG>_demo.json（含與評估快取的完工時間比對）。
2. `--plots`：讀 data/<TAG>.json 畫幾何驗證（解析 vs PyBullet、圓角律）、舊注入器落點間隙分布、配對結果、相機合併普查。

用法：PYTHONPATH=.:scripts python3 scripts/f005_media.py --anim --plots
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np  # noqa: E402
from f001_media import _label, _title  # noqa: E402
from PIL import Image  # noqa: E402

TAG = "2026-12-10_F005"
MEDIA = Path("docs/media")
DATA = Path("data")
SIZE = (400, 300)
SEEDS = (61, 51)
MODE_EN = {False: "OLD injector (T208d-F004)", True: "F005: static-clearance check"}
MODE = {False: "舊注入器（T208d～F004）", True: "F005：落點靜態體間隙檢查"}
OUT_COL = {"success": "#2b8a3e", "escalated": "#f08c00", "halted": "#868e96", "silent": "#e03131"}


def _views(s, xy, size=SIZE):
    x, y = xy
    v0 = s.sim.render(target=(x, y, 0.12), eye=(x - 0.30, y - 0.36, 0.42), size=size, fov=50, yaw=0)
    v1 = s.sim.render(target=(x, y, 0.12), eye=(x + 0.02, y + 0.001, 0.62), size=size, fov=40, yaw=0)
    return v0, v1


def episode(a):
    """整回合模擬（評估同設定＝run_guard_cell 預設）；推移前 1 s 到後 9 s 渲染、記錄。"""
    seed, f5 = a
    import pybullet as pb

    from sixaxis.guard import GuardCell, GuardConfig, scenarios
    from sixaxis.taskcell import CellConfig

    ev = json.loads((DATA / "f005_runs" / f"t208d_move_s{seed}_nNone_f{int(f5)}.json").read_text())
    flt = next(f for f in ev["faults"] if f.get("fired"))
    t_f = flt["t_fire"]
    win = (t_f - 1.0, t_f + 9.0)
    xy = ((flt["from"][0] + 0.48) / 2, (flt["from"][1] + 0.11) / 2)  # 推移起點與治具之間
    cfg = CellConfig(policy="bt", seed=seed, T_m=15.0, t_limit=300.0, low_release=True, pretouch=True,
                     release_fix=True, ban_fix=True, seg_fix=False, contact_fix=False)
    cell = GuardCell(ccfg=cfg, gcfg=GuardConfig(guard=True, recount=True, jam_detect=True),
                     inject=tuple(scenarios(seed)["move"]), inject_static=f5)
    s = cell.s
    cid = s.cid
    red = min((it for it in cell.items if it.cls == flt["cls"]),
              key=lambda it: np.hypot(it.xy0[0] - flt["from"][0], it.xy0[1] - flt["from"][1]))
    frames, rec = [], {k: [] for k in ("t", "v", "xy", "nb_xy", "q", "qd", "tau", "err")}
    S = {"last": -1.0, "k": 0, "tau": [0.0] * 6, "nb": None}
    ot = s._arm_torque

    def tau_rec():
        tau = ot()
        S["tau"] = tau.tolist()
        return tau

    s._arm_torque = tau_rec
    pre0 = s.wc.pre_step

    def pre():
        pre0()
        S["k"] += 1
        if S["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(S["tau"])
            rec["err"].append(float(np.max(np.abs(s._q_cmd - q))))
            rec["t"].append(s.t)
            p = pb.getBasePositionAndOrientation(red.body, physicsClientId=cid)[0]
            v = pb.getBaseVelocity(red.body, physicsClientId=cid)[0]
            rec["v"].append(float(np.linalg.norm(v)))
            rec["xy"].append([p[0], p[1], p[2]])
            if S["nb"] is None and s.t > t_f:  # 推移後最近的其他物件
                S["nb"] = min((it for it in cell.items if it is not red),
                              key=lambda it: np.hypot(*(np.array(pb.getBasePositionAndOrientation(
                                  it.body, physicsClientId=cid)[0][:2]) - np.array(p[:2]))))
            nb = S["nb"]
            rec["nb_xy"].append(list(pb.getBasePositionAndOrientation(nb.body, physicsClientId=cid)[0])
                                if nb is not None else None)
        if win[0] <= s.t <= win[1] and s.t - S["last"] >= 0.1 - 1e-9:
            S["last"] = s.t
            v0, v1 = _views(s, xy)
            if s.t < t_f:
                txt, col = "final descent: object about to be pushed", (150, 190, 255)
            else:
                fs = cell.inj.stats()[0]
                vv = rec["v"][-1] if rec["v"] else 0.0
                if fs["static_clear_mm"] is not None and fs["static_clear_mm"] < 0:
                    txt, col = (f"landing INSIDE fixture {fs['static_clear_mm']:.1f} mm -> |v| {vv:.2f} m/s",
                                (255, 120, 120))
                else:
                    txt, col = (f"landing clear of fixture {fs['static_clear_mm']:.1f} mm, |v| {vv:.2f} m/s",
                                (120, 220, 140))
            frames.append(np.hstack([_label(v0, MODE_EN[f5], f"seed {seed}  t = {s.t:5.1f} s"),
                                     _label(v1, txt[:58], "", col)]))

    s.wc.pre_step = pre
    m = cell.run()
    final = np.hstack(_views(s, xy, (560, 420)))
    cell.close()
    out = {"seed": seed, "f005": f5, "outcome": m["outcome"], "makespan": m["makespan"],
           "same_as_eval": m["makespan"] == ev["makespan"] and m["outcome"] == ev["outcome"],
           "fault": {k: v for k, v in m["faults"][0].items() if not isinstance(v, (list, dict)) or k in ("to", "from")},
           "operator": [o["why"] for o in m["operator"]], "alarms": [x["kind"] for x in m["alarms"]],
           "t_fire": t_f, "v_max_after": float(max((v for t, v in zip(rec["t"], rec["v"], strict=True)
                                                    if t_f <= t <= t_f + 1.0), default=0.0)),
           "rec": rec}
    return frames, final, out


def _pair(a, b, head):
    n = max(len(a), len(b))
    return [np.vstack([head, np.vstack([a[min(i, len(a) - 1)], b[min(i, len(b) - 1)]])]) for i in range(n)]


def animate():
    MEDIA.mkdir(exist_ok=True, parents=True)
    jobs = [(sd, f5) for sd in SEEDS for f5 in (False, True)]
    with Pool(4) as p:
        res = dict(zip(jobs, p.map(episode, jobs), strict=True))
    W = 2 * SIZE[0]
    parts, demo = [], {}
    for sd in SEEDS:
        o, n = res[(sd, False)], res[(sd, True)]
        head = _title(f"T208d move seed {sd}: top = OLD injector -> {o[2]['outcome']}   |   "
                      f"bottom = F005 -> {n[2]['outcome']}", W)
        part = _pair(o[0], n[0], head)
        parts.append(part)
        k = 13  # 視窗起點＝推移前 1.0 s、每 0.1 s 一張 → 推移後 ≈ 0.3 s
        Image.fromarray(part[min(k, len(part) - 1)]).save(MEDIA / f"{TAG}_key_s{sd}_eject.png", optimize=True)
        Image.fromarray(part[-1]).save(MEDIA / f"{TAG}_key_s{sd}_after.png", optimize=True)
        for f5 in (False, True):
            Image.fromarray(res[(sd, f5)][1]).save(MEDIA / f"{TAG}_key_s{sd}_{'new' if f5 else 'old'}_end.png",
                                                   optimize=True)
            demo[f"s{sd}_{'new' if f5 else 'old'}"] = {k2: v for k2, v in res[(sd, f5)][2].items() if k2 != "rec"}
    frames = parts[0] + [parts[0][-1]] * 10 + parts[1] + [parts[1][-1]] * 10
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    h, w = frames[0].shape[:2]
    gif = [Image.fromarray(x).resize((w // 2, h // 2), Image.LANCZOS) for x in frames[::3]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=300, loop=0, optimize=True)

    # 被推移物件速度、與鄰物距離
    fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex="col")
    for j, sd in enumerate(SEEDS):
        for f5, col in ((False, "#e03131"), (True, "#1971c2")):
            r = res[(sd, f5)][2]
            t = np.array(r["rec"]["t"]) - r["t_fire"]
            sel = (t >= -1.0) & (t <= 6.0)
            ax[0, j].plot(t[sel], np.array(r["rec"]["v"])[sel], color=col, lw=1.2,
                          label=f"{MODE[f5]}（峰值 {r['v_max_after']:.2f} m/s）")
            xyz = np.array(r["rec"]["xy"])
            nb = r["rec"]["nb_xy"]
            d = [np.hypot(a[0] - b[0], a[1] - b[1]) * 1e3 if b is not None else np.nan for a, b in zip(xyz, nb,
                                                                                                    strict=True)]
            ax[1, j].plot(t[sel], np.array(d)[sel], color=col, lw=1.2, label=MODE[f5])
        ax[0, j].set_title(f"seed {sd}：被推移的 {res[(sd, True)][2]['fault']['cls']} 物件")
        ax[0, j].set_ylabel("|v| [m/s]")
        ax[0, j].legend(fontsize=8)
        ax[1, j].set_ylabel("與推移後最近鄰物的中心距 [mm]")
        ax[1, j].set_xlabel("推移後時間 [s]")
        ax[1, j].legend(fontsize=8)
    fig.suptitle("F005：舊注入器把物件瞬移進治具後擋板 → 接觸求解彈出（注入假象）；F005 落點不重疊")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_eject.png", dpi=110)
    plt.close(fig)

    # 關節曲線（F005 臂，seed 61）
    r = res[(SEEDS[0], True)][2]["rec"]
    t = np.array(r["t"])
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    q, qd, tau = np.array(r["q"]), np.array(r["qd"]), np.array(r["tau"])
    for k in range(6):
        ax[0].plot(t, np.degrees(q[:, k]), lw=1, label=f"J{k + 1}")
        ax[1].plot(t, np.degrees(qd[:, k]), lw=1)
        ax[2].plot(t, tau[:, k], lw=1)
    ax[3].plot(t, np.degrees(np.array(r["err"])), color="k", lw=0.8)
    ax[0].legend(ncol=6, fontsize=8)
    for a, lab in zip(ax, ("關節角 [deg]", "關節速度 [deg/s]", "力矩 [N·m]", "max|q_cmd − q| [deg]"), strict=True):
        a.set_ylabel(lab)
        a.axvline(res[(SEEDS[0], True)][2]["t_fire"], color="#f08c00", lw=0.8, ls="--")
    ax[3].set_xlabel("模擬時間 [s]（橘虛線＝推移注入）")
    fig.suptitle(f"F005 臂 T208d move seed {SEEDS[0]}：關節角/速度/力矩/追蹤誤差（整回合）")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1, default=float))
    print("frames", len(frames), {k: (v["outcome"], v["same_as_eval"], round(v["v_max_after"], 3))
                                  for k, v in demo.items()})


# ====================================================================== 圖表
def plots():
    D = json.loads((DATA / f"{TAG}.json").read_text())
    G = D["geom"]
    rows = G["rows"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    x = [r["ana_mm"] for r in rows if r["pb_mm"] is not None and r["ana_mm"] is not None]
    y = [r["pb_mm"] for r in rows if r["pb_mm"] is not None and r["ana_mm"] is not None]
    ax[0].plot([-25, 35], [-25, 35], color="#adb5bd", lw=0.8)
    ax[0].scatter(x, y, s=16, color="#1971c2")
    ax[0].axvline(0, color="#e03131", lw=0.8, ls=":")
    ax[0].axhline(0, color="#e03131", lw=0.8, ls=":")
    ax[0].set_xlabel("解析間隙（尖角，injectgeom）[mm]")
    ax[0].set_ylabel("PyBullet getClosestPoints（QA）[mm]")
    ax[0].set_title(f"QA 重建 95 個推移落點中 ≤ 30 mm 者（{len(x)} 個）")
    ax[1].hist(G["diff_pb_minus_ana"], bins=20, color="#495057")
    ax[1].set_xlabel("PyBullet − 解析 [mm]")
    ax[1].set_title("差值 ≥ 0：Bullet 碰撞邊界圓角（判定偏保守）")
    R = G["rounding"]
    yd = sorted({r["yaw_deg"] for r in R})
    ax[2].plot(yd, [next(r["diff_mm"] for r in R if r["yaw_deg"] == a and r["gap_set_mm"] > 0) for a in yd], "o",
               label="受控：間隙 +10 mm")
    ax[2].plot(yd, [next(r["diff_mm"] for r in R if r["yaw_deg"] == a and r["gap_set_mm"] < 0) for a in yd], "x",
               ms=9, label="受控：穿透 5 mm")
    yy = np.linspace(0, 45, 100)
    ax[2].plot(yy, np.abs(np.cos(np.radians(yy))) + np.abs(np.sin(np.radians(yy))) - 1, color="#e03131",
               lw=1, label="m(|cos ψ|+|sin ψ|−1)，m = 1 mm")
    ax[2].set_xlabel("方塊 yaw ψ [deg]（頂點朝擋板）")
    ax[2].set_ylabel("PyBullet − 解析 [mm]")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_geom.png", dpi=110)
    plt.close(fig)

    C = D["cells"]
    fired = [r for r in C["rows"] if r["new"]["fired"]]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    lc = np.array([r["new"]["legacy_clear_mm"] for r in fired if r["new"]["legacy_clear_mm"] is not None])
    nc = np.array([r["new"]["static_clear_mm"] for r in fired if r["new"]["static_clear_mm"] is not None])
    qa = np.array([r["ana_mm"] for r in rows if r["ana_mm"] is not None])
    bins = np.arange(-25, 100, 5)
    ax[0].hist([qa, lc], bins=bins, color=["#adb5bd", "#e03131"],
               label=[f"QA 重建（既有報告＋QA 種子，{len(qa)}）", f"本項舊規則落點（{len(lc)}）"])
    ax[0].hist(nc, bins=bins, histtype="step", color="#1971c2", lw=1.5, label=f"F005 實際落點（{len(nc)}）")
    ax[0].axvline(0, color="k", lw=0.8, ls="--")
    ax[0].set_xlabel("落點與靜態體的最小俯視間隙 [mm]（< 0＝穿透；∞ 不畫）")
    ax[0].set_ylabel("推移次數")
    ax[0].legend(fontsize=8)
    ax[0].set_title("推移落點靜態間隙")
    groups = [("T208d 45–66", "t208d_45_66"), ("T208d 67–100", "t208d_67_100"), ("T304", "t304")]
    for i, (lab, k) in enumerate(groups):
        g = C[k]
        lo, hi = g["wilson"]
        p = g["success"] / g["n"]
        ax[1].bar(i, p * 100, color="#1971c2")
        ax[1].errorbar(i, p * 100, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="k", capsize=4)
        ax[1].text(i, 3, f"{g['success']}/{g['n']}", ha="center", color="w")
    ax[1].set_xticks(range(len(groups)), [g[0] for g in groups])
    ax[1].set_ylabel("成功率 [%]（Wilson 95 %）")
    ax[1].set_ylim(0, 105)
    ax[1].set_title("F005 預設下的推移回合成功率")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_clearance.png", dpi=110)
    plt.close(fig)

    cam = D["camera"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    cats = [("clean", "無注入假象"), ("items", "注入當下與鄰物重疊"), ("no_fire", "未發作")]
    for i, (k, lab) in enumerate(cats):
        a = cam["by_artifact"][k]
        if a["episodes"]:
            ax[0].bar(i, 100 * a["with_merge"] / a["episodes"], color="#f08c00")
            ax[0].text(i, 1, f"{a['with_merge']}/{a['episodes']} 回合\n{a['merged_captures']}/{a['captures']} 張",
                       ha="center", fontsize=8)
    ax[0].set_xticks(range(len(cats)), [c[1] for c in cats])
    ax[0].set_ylabel("出現合併偵測的回合比例 [%]")
    ax[0].set_title("T208d/T304 推移回合（F005 落點）的取料區相機合併普查")
    gaps = [g for e in cam["cells"] for p in e["pairs"].values() for g in p["gap_mm"]]
    gaps_s = [g for e in cam["shift"] for p in e["pairs"].values() for g in p["gap_mm"]]
    if gaps or gaps_s:
        ax[1].hist([gaps, gaps_s], bins=np.arange(-2, 16, 1.0), color=["#f08c00", "#7048e8"],
                   label=[f"推移回合（{len(gaps)} 張）", f"T305b 班次輸送帶相機（{len(gaps_s)} 張）"])
        ax[1].legend(fontsize=8)
    ax[1].set_xlabel("合併的兩件俯視輪廓間隙 [mm]（解析）")
    ax[1].set_ylabel("影像張數")
    ax[1].set_title("合併偵測發生時兩件的實際間隙")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_camera.png", dpi=110)
    plt.close(fig)
    print("plots done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.anim:
        animate()
    if a.plots:
        plots()
