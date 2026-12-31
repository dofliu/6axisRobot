"""T305b 圖表與動畫。

1. `--anim`：兩段示範（故障率 60 次/小時，展示用，非評估條件；T_a = 15 s、T_m = 30 s）多視角離屏渲染，
   串接為 docs/media/<TAG>.mp4/.gif：
   * A：seed 1、150 s——輸送帶推移 ×3（F002 預觸停止→重拍重抓）、no_open 暫態（原地等張開）、補料抬升掉落（料盤再定位）；
   * B：seed 2、245 s——永久 no_close（6 次閉合失敗→夾爪故障升級）→ 人員介入 180 s（畫面每 4 s 一張）→ 重置後續跑、
     暫態 no_close/no_open、推移。
   另存關鍵畫面 PNG、B 段關節角/速度/力矩/追蹤誤差曲線與甘特圖；示範 KPI 存 data/<TAG>_demo.json。
2. `--plots`：讀 data/<TAG>.json（`scripts/t305b_report.py`）畫累積成品（含介入區間）、KPI、故障時間軸、
   損失模型 vs 量測、自動恢復耗時。

用法：PYTHONPATH=.:scripts python3 scripts/t305b_media.py --anim --plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

TAG = "2026-12-09_T305b"
MEDIA = Path("docs/media")
DATA = Path("data")
SK_COL = {"load": "#1971c2", "unload": "#4dabf7", "sort": "#f08c00", "refill": "#e03131", "wait": "#ced4da",
          "intervene": "#495057"}
# 條件與故障種類：分類色依固定順序（dataviz 參考色票 1–5，已驗證 CVD/亮度帶；文字另附標籤）
COND_COL = {"nominal": "#257de0", "r10": "#f47230", "r20": "#00b894"}
COND_LAB = {"nominal": "標稱（無故障）", "r10": "λ_f = 10 次/h", "r20": "λ_f = 20 次/h"}
KIND_COL = {"no_close_tr": "#257de0", "no_close_perm": "#f47230", "no_open_tr": "#00b894", "drop": "#f2a600",
            "move": "#ee7fac"}
RES_MARK = {"auto": "o", "operator": "X", "absorbed": "s"}
FRAME_DT, FRAME_DT_INT = 0.5, 4.0


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


# ====================================================================== 動畫
def clip(seed: int, rate: float, T: float, title: str, rec_curves: bool = False):
    from sixaxis.shift import PALLET_N, ShiftConfig
    from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

    font, fs = _font(13), _font(11)
    SIZE = (400, 300)
    frames, ftimes, events_shown = [], [], []
    rec = {"t": [], "q": [], "qd": [], "tau": [], "err": []}
    st = {"last": -1.0, "phase": "", "tau": [0.0] * 6, "k": 0, "cur": None, "t_cur": 0.0, "int": None}
    cell = ShiftFaultCell(scfg=ShiftConfig(seed=seed, T_a=15.0, T_shift=T, ban_fix=False, seg_fix=False, contact_fix=False, deadlock_fix=False), fcfg=FaultConfig(rate_h=rate),
                          render=True)
    s = cell.s
    orig_torque = s._arm_torque

    def tau_rec():
        tau = orig_torque()
        st["tau"] = tau.tolist()
        return tau

    s._arm_torque = tau_rec

    def lab(img, left, right, col=(150, 190, 255)):
        im_ = Image.fromarray(img)
        d_ = ImageDraw.Draw(im_)
        d_.rectangle([0, 0, im_.width, 24], fill=(20, 24, 32))
        d_.text((8, 4), left, fill=(235, 238, 242), font=font)
        d_.text((im_.width - 8 - d_.textlength(right, font=font), 4), right, fill=col, font=font)
        if st["int"] is not None:
            left_s = st["int"] - s.t
            d_.rectangle([0, im_.height - 30, im_.width, im_.height], fill=(150, 30, 30))
            d_.text((8, im_.height - 24), f"OPERATOR INTERVENTION  (robot stopped, {max(left_s, 0):5.0f} s left)",
                    fill=(255, 240, 240), font=font)
        return np.asarray(im_)

    def event_log(t):
        ev = []
        for f in cell.inj.states:
            if f.fired and f.t_fire <= t:
                ev.append((f.t_fire, f"FAULT {f.spec.label}", (255, 140, 120)))
        for a in cell.alarms:
            ev.append((a["t"], f"alarm {a['kind']}", (255, 210, 120)))
        for r in cell.recoveries:
            ev.append((r["t"], f"recovered: {r['kind']}", (150, 220, 150)))
        for o in cell.operator:
            ev.append((o["t"], f"CALL operator: {o['why']}", (255, 120, 120)))
        for r in cell.interventions:
            ev.append((cell.t0 + r["t1"], f"resume after {r['D']:.0f} s", (150, 200, 255)))
        ev.sort(key=lambda x: x[0])
        # 連續的同類警報合併（重閉合 6 次等）
        out = []
        for e in ev:
            if out and out[-1][1].split(" x")[0] == e[1]:
                n = int(out[-1][1].split(" x")[1]) + 1 if " x" in out[-1][1] else 2
                out[-1] = (e[0], f"{e[1]} x{n}", e[2])
            else:
                out.append(e)
        return out[-7:]

    def panel(t):
        im = Image.new("RGB", (300, 300), (24, 28, 36))
        d = ImageDraw.Draw(im)
        state, t_rem = cell.machine_state()
        d.text((10, 6), f"T305b faults {rate:.0f}/h (demo)", fill=(255, 220, 120), font=font)
        d.text((10, 28), f"machine: {state}", fill=(230, 232, 236), font=fs)
        if state in ("BUSY", "STARTING"):
            d.text((160, 28), f"t_rem {t_rem:5.1f} s", fill=(230, 232, 236), font=fs)
        pal = f"pallet {cell.pallet_n}/{PALLET_N}"
        d.text((10, 46), pal, fill=(230, 232, 236), font=fs)
        d.text((160, 46), f"belt queue: {len(cell._belt_boxes())}", fill=(230, 232, 236), font=fs)
        fin = sum(1 for x in cell.done_log if x["where"] == "pallet")
        srt = sum(1 for x in cell.done_log if x["where"] in ("binA", "binB"))
        d.text((10, 66), f"finished {fin}   sorted {srt}", fill=(150, 220, 150), font=font)
        tt = t - cell.t0
        down = sum(min(r["t1"], tt) - r["t0"] for r in cell.interventions if r["t0"] < tt)
        if st["int"] is not None:
            down += s.t - st["t_int0"]
        A = 1 - down / tt if tt > 1 else 1.0
        d.text((10, 86), f"interventions {len(cell.interventions) + (st['int'] is not None)}"
                         f"   downtime {down:5.0f} s   A {A:5.3f}", fill=(230, 232, 236), font=fs)
        d.text((10, 104), "skill:", fill=(180, 185, 195), font=fs)
        d.text((60, 104), st["phase"][:30], fill=(150, 220, 150), font=fs)
        d.text((10, 126), "event log:", fill=(180, 185, 195), font=fs)
        for i, (te, txt, col) in enumerate(event_log(t)):
            d.text((10, 144 + 16 * i), f"{te - cell.t0:6.1f}  {txt}"[:44], fill=col, font=fs)
        return np.asarray(im)

    def grab():
        t = s.t
        v0 = s.sim.render(target=(0.30, 0.25, 0.12), eye=(1.15, 1.10, 0.95), size=SIZE, fov=45, yaw=40)
        v1 = s.sim.render(target=(0.30, 0.15, 0.10), eye=(-0.60, -0.10, 1.25), size=SIZE, fov=60, yaw=-150)
        frames.append(np.hstack([lab(v0, title, f"t = {t - cell.t0:5.1f} s"),
                                 lab(v1, "belt / machine / pallet / bins", st["phase"][:24]), panel(t)]))
        ftimes.append(t - cell.t0)
        events_shown.append(len(cell.alarms) + len(cell.operator))

    wc_pre = s.wc.pre_step

    def pre():
        wc_pre()
        st["k"] += 1
        if rec_curves and st["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            rec["t"].append(s.t - cell.t0)
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(st["tau"])
            rec["err"].append(float(np.max(np.abs(s._q_cmd - q))))
        dt = FRAME_DT_INT if st["int"] is not None else FRAME_DT
        if s.t - st["last"] >= dt - 1e-9:
            st["last"] = s.t
            grab()

    s.wc.pre_step = pre
    for nm in ("sk_load", "sk_unload", "sk_sort", "sk_refill", "sk_wait", "sk_intervene"):
        f = getattr(cell, nm)

        def wrap(*a, _f=f, _nm=nm, **k):
            st["phase"] = _nm.replace("sk_", "do_")
            st["cur"], st["t_cur"] = _nm.replace("sk_", ""), s.t
            if _nm == "sk_intervene":
                calls = cell.operator[cell._op_seen:]
                causes = [c["why"] for c in calls] or ["gripper_fault"]
                st["int"] = s.t + cell.fcfg.operator.duration(causes)
                st["t_int0"] = s.t
            try:
                return _f(*a, **k)
            finally:
                st["cur"] = None
                st["int"] = None

        setattr(cell, nm, wrap)
    m = cell.run()
    for _ in range(6):
        grab()
    skills = [{"action": r["action"], "t0": r["t0"] - cell.t0, "t1": r["t1"] - cell.t0, "ok": r["ok"]}
              for r in cell.skill_log]
    cyc = [(e["t"] - cell.t0, e["event"]) for e in cell.m.events if e["event"] in ("CYCLE_START", "CYCLE_DONE")]
    cell.close()
    return {"frames": frames, "ftimes": np.array(ftimes), "rec": rec, "skills": skills, "cyc": cyc, "m": m,
            "T": T, "seed": seed, "rate": rate}


def title_card(text, sub, n=20):
    im = Image.new("RGB", (1100, 300), (18, 22, 30))
    d = ImageDraw.Draw(im)
    d.text((40, 110), text, fill=(255, 220, 120), font=_font(26))
    d.text((40, 160), sub, fill=(220, 224, 230), font=_font(15))
    a = np.asarray(im)
    return [a] * n


def animate():
    A = clip(1, 60.0, 150.0, "A: belt push / no_open / drop")
    B = clip(2, 60.0, 245.0, "B: permanent no_close -> operator", rec_curves=True)
    frames = (title_card("T305b demo A (seed 1, 60 faults/h)",
                         "belt pushes -> pre-touch stop & re-grasp; no_open wait; drop -> tray relocate")
              + A["frames"]
              + title_card("T305b demo B (seed 2, 60 faults/h)",
                           "permanent no_close -> gripper_fault -> operator MTTR 180 s (1 frame / 4 s) -> resume")
              + B["frames"])
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=15, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((550, 150), Image.LANCZOS) for x in frames[::6]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=250, loop=0, optimize=True)

    def at(c, t):
        return c["frames"][int(min(len(c["frames"]) - 1, np.searchsorted(c["ftimes"], t)))]

    def fired(c, label):
        return [f for f in c["m"]["faults"] if f["label"] == label and f["fired"]]

    t0A, t0B = A["m"]["t0"], B["m"]["t0"]
    keys = {}
    mv = fired(A, "move")
    if mv:
        keys["key_push"] = (A, mv[0]["t_fire"] - t0A + 0.6)
    dr = fired(A, "drop")
    if dr:
        keys["key_drop"] = (A, dr[0]["t_fire"] - t0A + 0.8)
    iv = B["m"]["interventions"]
    if iv:
        keys["key_intervention"] = (B, iv[0]["t0"] + 60.0)
        keys["key_resume"] = (B, iv[0]["t1"] + 3.0)
    for nm, (c, tt) in keys.items():
        Image.fromarray(at(c, tt)).save(MEDIA / f"{TAG}_{nm}.png", optimize=True)
    # B 段關節曲線
    rec = B["rec"]
    t = np.array(rec["t"])
    fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for k, (key, yl) in enumerate((("q", "q [rad]"), ("qd", "q̇ [rad/s]"), ("tau", "τ [N·m]"))):
        Y = np.array(rec[key])
        for j in range(6):
            ax[k].plot(t, Y[:, j], lw=0.6, label=f"J{j + 1}")
        ax[k].set_ylabel(yl)
        ax[k].grid(alpha=0.3)
    ax[3].semilogy(t, np.maximum(np.array(rec["err"]) * 1e3, 1e-4), lw=0.6, color="k")
    ax[3].set_ylabel("max |q_cmd − q| [mrad]")
    ax[3].grid(alpha=0.3)
    ax[0].legend(ncol=6, fontsize=8, loc="upper right")
    for r in B["skills"]:
        for a in ax:
            a.axvspan(r["t0"], r["t1"], color=SK_COL.get(r["action"], "#888"), alpha=0.12, lw=0)
    for f in B["m"]["faults"]:
        if f["fired"]:
            for a in ax:
                a.axvline(f["t_fire"] - t0B, color=KIND_COL[f["label"]], lw=1.2, ls="--")
    ax[3].set_xlabel("t [s]（底色 = 技能，深灰 = 人員介入；虛線 = 故障發作）")
    fig.suptitle("T305b 示範 B（seed 2、60 次/h）關節角／速度／力矩／追蹤誤差：永久 no_close → 人員介入 → 續跑")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)
    # B 段甘特圖
    fig, ax = plt.subplots(figsize=(11, 2.8))
    sts = [x for x, e in B["cyc"] if e == "CYCLE_START"]
    dns = [x for x, e in B["cyc"] if e == "CYCLE_DONE"]
    for a, b in zip(sts, dns + [B["T"]] * (len(sts) - len(dns)), strict=False):
        ax.barh(1, b - a, left=a, color="#2f9e44", height=0.6)
    for r in B["skills"]:
        ax.barh(0, r["t1"] - r["t0"], left=r["t0"], color=SK_COL.get(r["action"], "#888"), height=0.6,
                edgecolor="none" if r["ok"] else "k")
    for f in B["m"]["faults"]:
        if f["fired"]:
            ax.plot(f["t_fire"] - t0B, 1.6, marker="v", ms=9, color=KIND_COL[f["label"]], mec="k", mew=0.5)
    ax.set_yticks([0, 1, 1.6], ["手臂技能", "主軸加工", "故障發作"])
    ax.set_xlabel("t [s]")
    ax.set_xlim(0, max(B["T"], max(r["t1"] for r in B["skills"])))
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SK_COL.values()]
    hk = [plt.Line2D([], [], marker="v", ls="", color=c, mec="k", ms=8) for c in KIND_COL.values()]
    ax.legend(hs + hk, list(SK_COL) + list(KIND_COL), ncol=6, fontsize=7, loc="upper right",
              bbox_to_anchor=(1, 1.55))
    ax.set_title("T305b 示範 B 甘特圖（黑框 = 技能失敗；深灰 = 人員介入，機台加工完後等待）", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_gantt.png", dpi=110)
    plt.close(fig)
    demo = {}
    for nm, c in (("A", A), ("B", B)):
        m = c["m"]
        demo[nm] = {k: m[k] for k in ("finished", "sorted", "scrapped", "n_interventions", "downtime",
                                      "availability", "alarms", "operator", "recoveries", "interventions",
                                      "faults", "audit_bad", "final_audit", "errors", "t0", "t_end")}
        demo[nm].update(seed=c["seed"], rate=c["rate"], T=c["T"], n_frames=len(c["frames"]), skills=c["skills"])
    from sixaxis.robot import SixAxisRobot

    demo["B"]["max_err_mrad"] = float(np.max(rec["err"]) * 1e3)
    demo["B"]["max_tau_ratio"] = float(np.max(np.abs(np.array(rec["tau"])) / np.asarray(SixAxisRobot().tau_max)))
    demo["keys"] = {k: v[1] for k, v in keys.items()}
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(demo, default=float))
    print("demo", {nm: {k: demo[nm][k] for k in ("finished", "sorted", "n_interventions", "downtime", "n_frames")}
                   for nm in ("A", "B")}, demo["B"]["max_err_mrad"], demo["B"]["max_tau_ratio"])


# ====================================================================== 圖
def plots():
    res = json.loads((DATA / f"{TAG}.json").read_text())
    runs = {(r["cond"], r["seed"]): r for r in res["runs"]}
    summ = res["summary"]
    seeds = sorted({r["seed"] for r in res["runs"]})
    T = res["T_shift"]
    # 1. 累積成品
    fig, axs = plt.subplots(1, len(seeds), figsize=(4.2 * len(seeds), 3.6), sharey=True)
    for ax, sd in zip(np.atleast_1d(axs), seeds, strict=True):
        for cond in ("nominal", "r10", "r20"):
            r = runs.get((cond, sd))
            if r is None:
                continue
            ft = sorted(r["fin_times"])
            ax.step([0] + ft + [T], list(range(len(ft) + 1)) + [len(ft)], where="post", lw=2,
                    color=COND_COL[cond], label=f"{COND_LAB[cond]}（{len(ft)}）")
            for iv in r.get("interventions", []):
                y = {"r10": -1.2, "r20": -2.4}[cond]
                ax.plot([iv["t0"], min(iv["t1"], T)], [y, y], lw=5, color=COND_COL[cond], solid_capstyle="butt")
        ax.set_title(f"seed {sd}", fontsize=10)
        ax.set_xlabel("t [s]")
        ax.set_xlim(0, T)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    np.atleast_1d(axs)[0].set_ylabel("累積成品（碼垛）數")
    fig.suptitle("T305b 累積成品：標稱 vs 故障率 10／20 次/h（底部粗線 = 人員介入停機區間）", fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_cumulative.png", dpi=110)
    plt.close(fig)
    # 2. KPI（每種子點 + 平均）
    conds = [c for c in ("nominal", "r10", "r20") if c in summ["conds"]]
    kp = [("finished", "成品數"), ("availability", "可用率 A"), ("n_interventions", "人員介入次數"),
          ("downtime", "停機時間 [s]")]
    fig, axs = plt.subplots(1, len(kp), figsize=(13, 3.4))
    for ax, (k, yl) in zip(axs, kp, strict=True):
        for i, c in enumerate(conds):
            v = [p[k] for p in summ["conds"][c]["per_seed"]]
            ax.bar(i, np.mean(v), color=COND_COL[c], width=0.6, alpha=0.85)
            ax.plot([i] * len(v), v, "o", color="k", ms=4)
            ax.text(i, np.mean(v), f"{np.mean(v):.3g}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(conds)), [COND_LAB[c].replace("（無故障）", "") for c in conds], fontsize=8)
        ax.set_ylabel(yl)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("T305b 班次 KPI（長條 = 3 種子平均，黑點 = 各種子）", fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_kpi.png", dpi=110)
    plt.close(fig)
    # 3. 故障時間軸
    rows = [(c, sd) for c in ("r10", "r20") for sd in seeds if (c, sd) in runs]
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(rows) + 1.6))
    for i, (c, sd) in enumerate(rows):
        r = runs[(c, sd)]
        per = next(p for p in summ["conds"][c]["per_seed"] if p["seed"] == sd)
        for iv in r.get("interventions", []):
            ax.barh(i, min(iv["t1"], T) - iv["t0"], left=iv["t0"], color="#adb5bd", height=0.7)
        for a in per["attrib"]:
            ax.plot(a["t_fire"], i, marker=RES_MARK[a["result"]], color=KIND_COL[a["label"]], ms=9, mec="k",
                    mew=0.6, ls="")
        for a in r["fault_sched"]:
            ax.plot(a["t"], i + 0.38, marker="|", color="#495057", ms=6)
    ax.set_yticks(range(len(rows)), [f"{c} seed {sd}" for c, sd in rows])
    ax.set_xlim(0, T)
    ax.set_xlabel("t [s]（細刻度 = 故障到達、標記 = 發作；灰帶 = 人員介入停機）")
    hk = [plt.Line2D([], [], marker="o", ls="", color=col, mec="k", ms=8, label=k) for k, col in KIND_COL.items()]
    hr = [plt.Line2D([], [], marker=mk, ls="", color="w", mec="k", ms=8, label=f"結果：{k}")
          for k, mk in RES_MARK.items()]
    ax.legend(handles=hk + hr, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    ax.set_title("T305b 故障時間軸（顏色 = 種類、形狀 = 結果：o 自動恢復、X 人員介入、□ 無影響）", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_timeline.png", dpi=110)
    plt.close(fig)
    # 4. 損失模型 vs 量測
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    lim = 1.0
    for c in ("r10", "r20"):
        if c not in summ["conds"]:
            continue
        for p in summ["conds"][c]["per_seed"]:
            if p.get("d_finished") is None or not p["loss_model"]:
                continue
            x, y = p["loss_model"]["dN_pred"], p["d_finished"]
            lim = max(lim, x, y)
            ax.plot(x, y, "o", color=COND_COL[c], ms=9, mec="k", mew=0.5)
            ax.annotate(f"s{p['seed']}", (x, y), textcoords="offset points", xytext=(6, -3), fontsize=8)
    ax.plot([-1, lim + 1], [-1, lim + 1], color="#868e96", lw=1, ls="--", label="y = x")
    hs = [plt.Line2D([], [], marker="o", ls="", color=COND_COL[c], mec="k", label=COND_LAB[c]) for c in ("r10", "r20")]
    ax.legend(handles=hs + [plt.Line2D([], [], color="#868e96", ls="--", label="y = x")], fontsize=8)
    ax.set_xlabel("預測成品損失 Σ max(0, D_i − r_i)/T_c")
    ax.set_ylabel("量測成品損失（同種子標稱 − 故障）")
    ax.set_xlim(-1, lim + 1)
    ax.set_ylim(-1, lim + 1)
    ax.grid(alpha=0.3)
    ax.set_title("停機損失模型 vs 量測", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_loss.png", dpi=110)
    plt.close(fig)
    # 5. 自動恢復耗時（受影響技能 − 標稱平均）依種類
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    kinds = list(KIND_COL)
    for c in ("r10", "r20"):
        if c not in summ["conds"]:
            continue
        for p in summ["conds"][c]["per_seed"]:
            for a in p["attrib"]:
                if a["result"] != "auto" or a.get("extra") is None:
                    continue
                x = kinds.index(a["label"]) + (-0.12 if c == "r10" else 0.12)
                ax.plot(x, a["extra"], ls="", color=KIND_COL[a["label"]], mec="k",
                        mew=0.5, ms=7, marker="o" if c == "r10" else "D")
    ax.axhline(0, color="#868e96", lw=1)
    ax.set_xticks(range(len(kinds)), kinds)
    ax.set_ylabel("同一動作各次嘗試耗時和 − 標稱平均 [s]")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color="w", mec="k", label="λ_f = 10"),
                       plt.Line2D([], [], marker="D", ls="", color="w", mec="k", label="λ_f = 20")], fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("T305b 自動恢復的手臂時間代價（受影響動作到第一次成功；依故障種類）", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_recovery.png", dpi=110)
    plt.close(fig)
    print("plots done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.anim:
        animate()
    if a.plots:
        plots()


if __name__ == "__main__":
    main()
