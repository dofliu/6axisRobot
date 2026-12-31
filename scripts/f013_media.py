"""F013 圖表與動畫。

1. `--anim`：試驗台重現（紅件邊緣離護欄內面 0.3 mm），三種設定各 75 s：修正前／只有退離與清點修正／全部修正。
   每種設定兩個視角（工作站、輸送帶護欄近景）→ docs/media/<TAG>.mp4/.gif、`_key_*.png`、`_joint_curves.png`。
2. `--plots`：讀 docs/test-reports/data/<TAG>.json → `_geometry.png`（指墊與護欄的剖面）、`_bench.png`、`_shift.png`。

PYTHONPATH=.:scripts python3 scripts/f013_media.py --anim --plots
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import f013_report as F  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from f001_media import _label, _title  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TAG, MEDIA = F.TAG, Path("docs/media")
SIZE, DT, T = (400, 270), 0.4, 75.0
VIEWS = ({"target": (0.44, 0.30, 0.16), "eye": (1.02, 0.95, 0.62), "fov": 45}, {"target": (0.475, 0.54, 0.135), "eye": (0.70, 0.74, 0.27), "fov": 28})
EN = {"old": "before (T607)", "retreat": "retreat only", "fix": "F013 (all)"}
ZH = {"old": "修正前", "retreat": "只有退離與清點修正", "fix": "全部修正（預設）"}
CZ = {"red": "紅方塊", "green": "綠圓柱", "blue": "藍長方柱"}
COL = {"ok": "#2a9d6f", "none": "#c9ced6", "dead": "#eda100", "bad": "#d1383d", "recov": "#2a78d6"}
JC = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948"]


def episode(mode: str):
    from sixaxis import scene as S
    from sixaxis.shiftfault import belt_cell

    c = belt_cell([("red", (S.STOP_X - 0.019 - 0.025, S.BELT_Y1 - 0.025 - 0.0003), 0.0)], T_shift=T, rrt_time=0.3, contact_fix=mode != "old")
    if mode == "retreat":
        F.old_cands(c)
    s, frames, rec, st = c.s, [], {k: [] for k in ("t", "q", "qd", "tau", "err", "z")}, {"last": -1.0, "k": 0, "tau": None}
    ot, pre0 = s._arm_torque, s.wc.pre_step

    def tau_rec():
        st["tau"] = ot()
        return st["tau"]

    def pre():
        pre0()
        st["k"] += 1
        if st["k"] % 10 == 0 and st["tau"] is not None:
            q, qd = s.sim.get_state()
            for k, v in zip(rec, (c.t, q, qd, st["tau"], np.max(np.abs(s._q_cmd - q)), s.g.tcp_pos()[2]), strict=True):
                rec[k].append(np.array(v).tolist())
        if c.t - st["last"] >= DT - 1e-9:
            st["last"] = c.t
            a, op = [x["kind"] for x in c.alarms], [x["why"] for x in c.operator]
            sub = f"operator: {op[-1]}" if op else (f"alarm: {a[-1]}" if a else "")
            col = (255, 120, 110) if op else ((255, 200, 90) if a else (150, 190, 255))
            v = [s.sim.render(size=SIZE, yaw=0, **w) for w in VIEWS]
            frames.append((float(c.t), np.vstack([_label(v[0], EN[mode], f"t = {c.t:4.1f} s"), _label(v[1], "rail close-up", sub, col)])))

    s._arm_torque, s.wc.pre_step = tau_rec, pre
    try:
        m = c.run()
        info = {"errors": [(x["tag"], x.get("error")) for x in c.motion_log if x.get("error")], "calls": [(round(x["t"], 1), x["why"]) for x in c.operator],
                "alarms": [(round(x["t"], 1), x["kind"]) for x in c.alarms], "scrapped": m["scrapped"], "sorted": m["sorted"]}
    finally:
        c.close()
    return frames, rec, info


def animate():
    with Pool(3) as p:
        R = dict(zip(F.MODES, p.map(episode, F.MODES), strict=True))
    n = max(len(R[m][0]) for m in F.MODES)
    head = _title("F013: red part 0.3 mm from the conveyor rail; the gripper pinches the rail, then the arm is stuck low (left) or retreats (middle)", 3 * SIZE[0])
    fr = [np.vstack([head, np.hstack([R[m][0][min(i, len(R[m][0]) - 1)][1] for m in F.MODES])]) for i in range(n)]
    imageio.mimsave(MEDIA / f"{TAG}.mp4", fr, fps=10, macro_block_size=2, quality=7)
    small = [Image.fromarray(f).resize((840, int(f.shape[0] * 840 / f.shape[1])), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=96) for f in fr[::3]]
    small[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=small[1:], duration=300, loop=0, optimize=True)
    old = R["old"]
    zt = np.array(old[1]["t"])
    tc = next((t for t, k in old[2]["alarms"] if k == "pick_fail"), 10.0)
    for nm, t in (("pinch", tc - 0.4), ("after", tc + 12.0)):
        i = int(np.argmin([abs(f[0] - t) for f in old[0]]))
        Image.fromarray(fr[min(i, len(fr) - 1)]).save(MEDIA / f"{TAG}_key_{nm}.png", optimize=True)
    fig, ax = plt.subplots(5, 2, figsize=(12, 11), sharex=True, constrained_layout=True)
    for j, m in enumerate(("old", "retreat")):
        r = {k: np.array(v) for k, v in R[m][1].items()}
        for k in range(6):
            ax[0, j].plot(r["t"], np.degrees(r["q"][:, k]), color=JC[k], lw=1.2, label=f"J{k + 1}")
            ax[1, j].plot(r["t"], np.degrees(r["qd"][:, k]), color=JC[k], lw=1.0)
            ax[2, j].plot(r["t"], r["tau"][:, k], color=JC[k], lw=1.0)
        ax[3, j].plot(r["t"], np.degrees(r["err"]), color="#333", lw=1.0)
        ax[4, j].plot(r["t"], r["z"], color="#333", lw=1.4)
        for t, k in R[m][2]["calls"]:
            for a in ax[:, j]:
                a.axvline(t, color=COL["bad"], lw=0.9, ls="--")
            ax[4, j].text(t, 0.52, f" {k}", color="#333", fontsize=8)
        ax[0, j].set_title(ZH[m])
        ax[4, j].set_ylim(0, 0.6)
        ax[4, j].set_xlabel("時間 [s]")
    ax[0, 0].legend(ncol=6, fontsize=8, frameon=False)
    for a, y in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]", "馬達力矩 [N·m]", "最大追蹤誤差 [deg]", "TCP 高度 [m]"), strict=True):
        a.set_ylabel(y)
    for a in ax.flat:
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("紅件離護欄 0.3 mm：修正前手臂停在護欄旁；加上退離後回到高處（紅虛線＝呼叫人員）")
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=110)
    out = {m: {**R[m][2], "z_end": R[m][1]["z"][-1], "n_frames": len(R[m][0]), "t_low_z": float(zt[-1])} for m in F.MODES}
    F.dump("demo", out)
    print(json.dumps(out, ensure_ascii=False))


# ---------------------------------------------------------------------- 圖
def geometry():
    """護欄附近的 y–z 剖面：指墊全開與閉合後的位置（尺寸由程式常數取得）。"""
    from sixaxis import scene as S
    from sixaxis.gripper import PAD_L, PAD_T, W0
    from sixaxis.sorting import GRIP_MARGIN, grasp_offset

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True, sharey=True)
    y1, zt, h = 1e3 * S.BELT_Y1, 1e3 * S.BENCH_TOP, 50.0
    zc = h / 2 + 1e3 * grasp_offset(h / 1e3)  # TCP 離帶面高度
    for a, (gap, closed, ttl) in zip(ax, ((0.3, False, "張開下降：指墊落在護欄外側，離護欄剛好超過 4 mm 餘裕"), (0.3, True, "閉合：指墊把護欄壓向零件，抬升時碰撞"),
                                          (2.0, False, "離護欄 2 mm：餘裕不足 4 mm，舊檢查就會排除")), strict=True):
        yc = y1 - gap - 25.0
        a.add_patch(Rectangle((yc - 25, 0), 50, h, fc="#e34948", ec="none", alpha=0.85))
        a.add_patch(Rectangle((y1, 0), 10, 20, fc="#8a929c", ec="none"))
        a.add_patch(Rectangle((y1 - 90, -6), 90, 6, fc="#3a3f46", ec="none"))
        for sgn in (1, -1):
            w = 1e3 * W0 if not closed else (25 + gap + 10 + 1e3 * PAD_T / 2 if sgn > 0 else 25 + 1e3 * PAD_T / 2)
            a.add_patch(Rectangle((yc + sgn * w - 1e3 * PAD_T / 2, zc - 1e3 * PAD_L / 2), 1e3 * PAD_T, 1e3 * PAD_L, fc="#2a78d6", ec="none", alpha=0.85))
        a.set_title(ttl, fontsize=10)
        a.set_xlabel("y [mm]（輸送帶寬度方向）")
        a.set_xlim(y1 - 80, y1 + 40)
        a.set_ylim(-8, 74)
        a.set_aspect("equal")
        a.spines[["top", "right"]].set_visible(False)
        if not closed:
            in_y = yc + 1e3 * W0 - 1e3 * PAD_T / 2
            a.annotate(f"指墊內面 − 護欄外面\n= {in_y - y1 - 10:.1f} mm", (y1 + 10, 24), (y1 - 6, 59), fontsize=9, ha="left")
    ax[0].set_ylabel("離帶面高度 [mm]")
    fig.legend(handles=[Patch(color="#e34948", label="紅件（50 mm）"), Patch(color="#8a929c", label="護欄（厚 10、高 20 mm）"), Patch(color="#2a78d6", label="指墊（厚 10 mm）")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(MEDIA / f"{TAG}_geometry.png", dpi=120)
    print("margin", GRIP_MARGIN, "z", zt)


def code(r: dict) -> str:
    if "part_lost" in r["calls"]:
        return "bad"
    if any(e[1] == "COLLISION" for e in r["errors"]):
        return "recov"
    if r["done"]:
        return "ok"
    return "dead" if "grasp_deadlock" in r["calls"] else "none"


def bench_plot(D):
    B = {(r["mode"], r["cls"], r["side"], r["gap"]): r for r in D["bench"]}
    names = {"ok": "完成分類／補料", "recov": "碰到護欄後退離，沒有誤報", "bad": "碰到護欄，誤報遺失", "dead": "判定不能抓，請人員移開", "none": "未處理"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9), constrained_layout=True, sharey=True)
    rows = [(c, s) for c in ("red", "green", "blue") for s in (1, -1)]
    seen = set()
    for a, m in zip(ax, F.MODES, strict=True):
        for i, (c, s) in enumerate(rows):
            for j, g in enumerate(D["gaps"]):
                k = code(B[m, c, s, g])
                seen.add(k)
                a.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc=COL[k], ec="none"))
                if k in ("bad", "recov"):
                    a.text(j + 0.5, i + 0.5, "×" if k == "bad" else "↑", ha="center", va="center", color="white", fontsize=11)
        a.set_xlim(0, len(D["gaps"]))
        a.set_ylim(len(rows), 0)
        a.set_xticks(np.arange(len(D["gaps"])) + 0.5, [f"{g:g}" for g in D["gaps"]], fontsize=8)
        a.set_yticks(np.arange(len(rows)) + 0.5, [f"{CZ[c]}・{'外側' if s > 0 else '內側'}護欄" for c, s in rows])
        a.tick_params(length=0)
        a.spines[:].set_visible(False)
        a.set_title(ZH[m], fontsize=11)
        a.set_xlabel("零件邊緣離護欄的距離 [mm]")
    fig.legend(handles=[Patch(color=COL[k], label=names[k]) for k in names if k in seen], loc="outside lower center", ncol=5, frameon=False)
    fig.savefig(MEDIA / f"{TAG}_bench.png", dpi=120)


def shift_plot():
    o, n = json.loads((F.OLD / "C_both_s2.json").read_text()), F.load("cell_C_both_s2")
    fig, ax = plt.subplots(2, 1, figsize=(12, 5.4), constrained_layout=True, sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    for r, c, lb in ((o, "#8a929c", "修正前（T607）"), (n, "#2a78d6", "修正後")):
        t = np.sort([x["t1"] - r["t0"] for x in r["skill_log"] if x["ok"] and x["action"] in ("sort", "unload") and x["t1"] - r["t0"] <= r["T_shift"]])
        ax[0].step(np.r_[0, t], np.arange(len(t) + 1), where="post", color=c, lw=2, label=f"{lb}：{len(t)} 件")
    ax[0].set_ylabel("累積產出 [件]")
    ax[0].legend(frameon=False)
    for i, (r, c) in enumerate(((o, "#8a929c"), (n, "#2a78d6"))):
        for x in r["iv_log"]:
            ax[1].barh(i, x["t1"] - x["t_call"], left=x["t_call"] - r["t0"], color=c, height=0.45)
        for x in r["operator"]:
            ax[1].plot(x["t"] - r["t0"], i, marker="v", color="#d1383d" if x["why"] in ("part_lost", "pick_failed") else "#555", ms=6)
    ax[1].set_yticks([0, 1], ["修正前", "修正後"])
    ax[1].set_ylim(1.6, -0.6)
    ax[1].set_xlabel("班次時間 [s]（橫條＝人員介入期間；三角＝呼叫人員，紅色＝零件遺失或取料失敗）")
    for a in ax:
        a.grid(alpha=0.25, axis="x")
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("原事件班次（每小時 20 次故障、每 4 箱換箱、站位外移 0.25 m，種子 2）")
    fig.savefig(MEDIA / f"{TAG}_shift.png", dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    MEDIA.mkdir(exist_ok=True, parents=True)
    if a.anim:
        animate()
    if a.plots:
        D = json.loads(F.OUT.read_text())
        geometry()
        bench_plot(D)
        shift_plot()


if __name__ == "__main__":
    main()
