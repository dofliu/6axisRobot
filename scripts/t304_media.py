"""T304 圖表與動畫。

1. `--anim`：Roadmap 範例指令「把紅色物件放到料箱 A，然後幫 CNC 上料 3 件」（seed 1）多視角離屏渲染 →
   docs/media/<TAG>.mp4/.gif、關鍵畫面 PNG、關節角/速度/力矩/追蹤誤差曲線、data/<TAG>_demo.json。
2. `--plots`：讀 data/<TAG>_{lang,exec,faults}.json（`scripts/t304_report.py`）畫解析正確率、執行結果、甘特圖。

用法：PYTHONPATH=. python3 scripts/t304_media.py --anim --plots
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

TAG = "2026-12-07_T304"
MEDIA = Path("docs/media")
DATA = Path("data")
DEMO = "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件"
SK_COL = {"load": "#1971c2", "unload": "#4dabf7", "sort": "#f08c00", "refill": "#e03131", "wait": "#ced4da"}
CJK = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"


def _font(sz):
    try:
        return ImageFont.truetype(CJK, sz)
    except OSError:
        return ImageFont.load_default()


# ====================================================================== 動畫
def animate():
    from sixaxis.guard import GuardConfig
    from sixaxis.ordercell import OrderCell
    from sixaxis.orders import task_text
    from sixaxis.taskcell import CellConfig

    font, fs, fb = _font(13), _font(12), _font(15)
    SIZE = (400, 300)
    frames, ftimes = [], []
    rec = {"t": [], "q": [], "qd": [], "tau": [], "err": []}
    st = {"last": -1.0, "phase": "", "tau": [0.0] * 6, "k": 0, "cur": None}
    cell = OrderCell(
        ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, n_tray=3, t_limit=600.0, low_release=False, pretouch=False, release_fix=False, seg_fix=False, contact_fix=False),  # F001 前行為（重現媒體）
        gcfg=GuardConfig(recount=False, jam_detect=False),  # F001 前行為（重現媒體）
        program=DEMO,
        render=True,
    )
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
        return np.asarray(im_)

    def panel(t):
        im = Image.new("RGB", (340, 300), (24, 28, 36))
        d = ImageDraw.Draw(im)
        d.text((10, 5), "高階指令（T304）", fill=(255, 220, 120), font=fb)
        head, tail = DEMO.split("，", 1)
        d.text((10, 26), head + "，", fill=(235, 238, 242), font=fs)
        d.text((10, 42), tail, fill=(235, 238, 242), font=fs)
        y = 64
        if cell.plan is not None:
            for k, sp in enumerate(cell.plan.stages):
                cur = k == cell.stage_idx and cell.sp is not None
                done = k < cell.stage_idx or (cell.sp is None and cell.stage_idx >= k)
                mark = "▶" if cur else ("√" if done else "·")
                col = (150, 220, 150) if cur else ((160, 165, 175) if done else (220, 222, 226))
                txt = "；".join(task_text(x) for x in sp.tasks)
                d.text((10, y), f"{mark} 階段 {k + 1}：{txt}", fill=col, font=fs)
                sk = "、".join(f"{a}×{n}" for a, n in sp.skills.items())
                d.text((26, y + 15), f"技能 {sk}", fill=(170, 175, 185), font=fs)
                y += 34
        state, t_rem = cell.machine_state()
        q = cell._quota() if cell.sp is not None else None
        d.text(
            (10, y + 2),
            f"機台 {state}" + (f"  剩 {t_rem:4.1f} s" if state in ("BUSY", "STARTING") else ""),
            fill=(230, 232, 236),
            font=fs,
        )
        if q:
            mv = sum(q["move"].values())
            d.text(
                (10, y + 18),
                f"剩餘配額：搬運 {mv}、上料 {q['load']}、下料 {q['unload']}",
                fill=(230, 232, 236),
                font=fs,
            )
        d.text((10, y + 34), f"目前技能：{st['cur'] or '—'}", fill=(150, 220, 150), font=fs)
        # 甘特（全程）
        y0, T = 238, 125.0

        def X(tt):
            return 10 + min(tt, T) / T * 320

        d.text((10, y0 - 16), "時間軸 0–125 s：加工機 / 手臂", fill=(180, 185, 195), font=fs)
        ev = cell.m.events
        sts = [e["t"] for e in ev if e["event"] == "CYCLE_START"]
        dns = [e["t"] for e in ev if e["event"] == "CYCLE_DONE"] + ([t] if cell.m.cycle is not None else [])
        for a, b in zip(sts, dns, strict=False):
            d.rectangle([X(a), y0, X(b), y0 + 12], fill=(47, 158, 68))
        for r in cell.skill_log + (
            [{"action": st["cur"], "t0": st["t_cur"], "t1": t}] if st.get("cur") else []
        ):
            d.rectangle([X(r["t0"]), y0 + 18, X(r["t1"]), y0 + 30], fill=SK_COL.get(r["action"], "#888888"))
        for sl in cell.stage_log:
            d.line([X(sl["t1"]), y0 - 2, X(sl["t1"]), y0 + 32], fill=(255, 220, 120), width=1)
        d.line([X(t), y0 - 4, X(t), y0 + 34], fill=(255, 255, 255), width=1)
        for i, (k, c) in enumerate(SK_COL.items()):
            d.rectangle([10 + 66 * i, y0 + 40, 20 + 66 * i, y0 + 50], fill=c)
            d.text((24 + 66 * i, y0 + 37), k, fill=(200, 202, 206), font=fs)
        return np.asarray(im)

    def grab():
        t = s.t
        v0 = s.sim.render(target=(0.20, 0.0, 0.15), eye=(1.15, 0.85, 1.05), size=SIZE, fov=50, yaw=30)
        v1 = s.sim.render(target=(0.22, 0.05, 0.10), eye=(-0.55, -0.05, 1.30), size=SIZE, fov=60, yaw=-150)
        frames.append(
            np.hstack(
                [
                    lab(v0, "T304 高階指令 → 技能序列", f"t = {t:5.1f} s"),
                    lab(v1, "加工機 / 取料區 / 料箱", st["phase"][:24]),
                    panel(t),
                ]
            )
        )
        ftimes.append(t)

    wc_pre = s.wc.pre_step

    def pre():
        wc_pre()
        st["k"] += 1
        if st["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            rec["t"].append(s.t)
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(st["tau"])
            rec["err"].append(float(np.max(np.abs(s._q_cmd - q))))
        if s.t - st["last"] >= 0.25 - 1e-9:
            st["last"] = s.t
            grab()

    s.wc.pre_step = pre
    for nm in ("sk_load", "sk_unload", "sk_sort", "sk_refill", "sk_wait"):
        f = getattr(cell, nm)

        def wrap(*a, _f=f, _nm=nm, **k):
            st["phase"] = _nm.replace("sk_", "do_")
            st["cur"], st["t_cur"] = _nm.replace("sk_", ""), s.t
            try:
                return _f(*a, **k)
            finally:
                st["cur"] = None

        setattr(cell, nm, wrap)
    m = cell.run()
    for _ in range(10):
        grab()
    cell.close()
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=12, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((570, 150), Image.LANCZOS) for x in frames[::4]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(
        MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=333, loop=0, optimize=True
    )
    ft = np.array(ftimes)

    def at(t):
        return int(min(len(frames) - 1, np.searchsorted(ft, t)))

    sk = [r for r in m["skills"] if r["action"] != "wait"]
    keys = {
        "key_bin": sk[0]["t0"] + 6.0,
        "key_load": next(r for r in sk if r["action"] == "load")["t0"] + 4.0,
        "key_unload": next(r for r in sk if r["action"] == "unload")["t0"] + 5.0,
        "key_end": 1e9,
    }
    for nm, tt in keys.items():
        Image.fromarray(frames[at(tt)]).save(MEDIA / f"{TAG}_{nm}.png", optimize=True)
    t = np.array(rec["t"])
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for k, (key, yl) in enumerate((("q", "q [rad]"), ("qd", "q̇ [rad/s]"), ("tau", "τ [N·m]"))):
        Y = np.array(rec[key])
        for j in range(6):
            ax[k].plot(t, Y[:, j], lw=0.8, label=f"J{j + 1}")
        ax[k].set_ylabel(yl)
        ax[k].grid(alpha=0.3)
    ax[3].semilogy(t, np.maximum(np.array(rec["err"]) * 1e3, 1e-4), lw=0.8, color="k")
    ax[3].set_ylabel("max |q_cmd − q| [mrad]")
    ax[3].grid(alpha=0.3)
    ax[0].legend(ncol=6, fontsize=8, loc="upper right")
    for r in m["skills"]:
        c = SK_COL.get(r["action"], "#888")
        for a in ax:
            a.axvspan(r["t0"], r["t1"], color=c, alpha=0.12, lw=0)
    for sl in m["stage_log"][:-1]:
        for a in ax:
            a.axvline(sl["t1"], color="#e67700", lw=1.2, ls="--")
    ax[3].set_xlabel("t [s]（底色 = 技能：橘 搬運入箱／藍 上料／淺藍 下料／灰 等待；橘虛線 = 階段 1→2）")
    fig.suptitle(f"T304 示範「{DEMO}」（seed 1）關節角／速度／力矩／追蹤誤差")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=110)
    plt.close(fig)
    demo = {
        k: m[k]
        for k in (
            "outcome",
            "goal_ok",
            "decomp_ok",
            "order_ok",
            "makespan",
            "stage_time",
            "final",
            "expected",
            "skills_done",
            "prog",
            "plan",
            "inv_check",
            "n_ticks",
            "disturbed",
        )
    }
    demo.update(
        n_frames=len(frames),
        max_err_mrad=float(np.max(rec["err"]) * 1e3),
        max_tau=[float(x) for x in np.max(np.abs(np.array(rec["tau"])), axis=0)],
        decisions=[sl["decisions"] for sl in m["stage_log"]],
        skills=[
            {k: r.get(k) for k in ("action", "stage", "ok", "t0", "t1", "src", "machine0")}
            for r in m["skills"]
        ],
    )
    with open(DATA / f"{TAG}_demo.json", "w") as f:
        json.dump(demo, f, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("anim", len(frames), m["outcome"], m["makespan"])


# ====================================================================== 圖表
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def plot_lang():
    L = json.loads((DATA / f"{TAG}_lang.json").read_text())
    rows = []
    h = L["hand"]
    rows.append(("手寫正例 中文", *h["pos"]["zh"]))
    rows.append(("手寫正例 英文", *h["pos"]["en"]))
    rows.append(("手寫負例（錯誤碼）", h["neg"].get("ok", 0), h["n_neg"]))
    for key, nm in (("gen", "生成說法"), ("pert", "書寫擾動")):
        for lang in ("zh", "en"):
            rows.append((f"{nm} {'中文' if lang == 'zh' else '英文'}", *L[key]["acc"][lang]))
    rows.append(("正規說法往返 中", L["canonical"]["zh"], L["canonical"]["n"]))
    rows.append(("正規說法往返 英", L["canonical"]["en"], L["canonical"]["n"]))
    rows.append(("JSON 形式等價", L["json"]["ok"], L["json"]["n"]))
    rows.append(("生成負例（碼＋子句）", L["neg"].get("ok", 0), L["neg"]["n"]))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(rows))[::-1]
    for yi, (nm, k, n) in zip(y, rows, strict=True):
        lo, hi = wilson(k, n)
        ax[0].barh(yi, 100 * k / n, color="#2b8a3e" if k == n else "#e67700", height=0.6)
        ax[0].errorbar(
            100 * k / n, yi, xerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], color="k", capsize=3
        )
        ax[0].text(100.6, yi, f"{k}/{n}  [{100 * lo:.2f}, {100 * hi:.2f}]", va="center", fontsize=8)
    ax[0].set_yticks(y, [r[0] for r in rows], fontsize=9)
    ax[0].set_xlim(80, 116)
    ax[0].set_xticks(range(80, 101, 5))
    ax[0].set_xlabel("正確率 [%]（誤差棒 = Wilson 95 % 區間）")
    ax[0].set_title("語言層：解析正確率")
    codes = ["SYNTAX", "UNKNOWN_OBJECT", "INVALID_DEST", "RANGE", "MISSING", "AMBIGUOUS"]
    got = codes + ["ACCEPT"]
    M = np.zeros((len(codes), len(got)))
    for key, n in L["neg"]["conf"].items():
        _, rest = key.split("|")
        a, b = rest.split("->")
        M[codes.index(a), got.index(b)] += n
    ax[1].imshow(M, cmap="Greens")
    for i in range(len(codes)):
        for j in range(len(got)):
            ax[1].text(
                j,
                i,
                int(M[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color="w" if M[i, j] > M.max() / 2 else "k",
            )
    ax[1].set_xticks(range(len(got)), got, rotation=35, ha="right", fontsize=8)
    ax[1].set_yticks(range(len(codes)), codes, fontsize=8)
    ax[1].set_xlabel("解析器回報")
    ax[1].set_ylabel("插入的錯誤類型")
    ax[1].set_title(f"生成負例混淆矩陣（n = {L['neg']['n']}，誤接受 {L['neg'].get('accept', 0)}）")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_lang.png", dpi=110)
    plt.close(fig)


def plot_exec():
    E = json.loads((DATA / f"{TAG}_exec.json").read_text())["results"]
    nom = [m for m in E if m["kind"] == "nominal" and m["outcome"] != "rejected"]
    names = sorted({m["name"] for m in nom})
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for i, nm in enumerate(names):
        r = [m for m in nom if m["name"] == nm]
        st = np.array([m["stage_time"] for m in r])
        bottom = 0
        for k in range(st.shape[1]):
            ax[0].bar(
                i,
                st[:, k].mean(),
                bottom=bottom,
                color=["#1971c2", "#f08c00", "#2b8a3e"][k % 3],
                edgecolor="w",
                width=0.65,
                label=f"階段 {k + 1}" if i == 0 or (k == 1 and nm == "P1") else None,
            )
            bottom += st[:, k].mean()
        T = np.array([m["makespan"] for m in r])
        ax[0].errorbar(i, T.mean(), yerr=T.std(ddof=1), color="k", capsize=3)
        ax[0].text(
            i,
            T.mean() + T.std(ddof=1) + 3,
            f"{sum(m['success'] for m in r)}/{len(r)}",
            ha="center",
            fontsize=8,
        )
    ax[0].set_xticks(range(len(names)), names)
    ax[0].set_ylabel("完工時間 [s]（平均 ± SD，堆疊 = 各階段）")
    ax[0].set_title("標稱執行：9 程式 × 12 種子（數字 = 成功/執行；BLOCKED 拒絕不計）")
    ax[0].legend(fontsize=8)
    for j, (a, b, col) in enumerate((("P3", "P4", "#2b8a3e"), ("P7", "P9", "#ae3ec9"))):
        ta = {m["seed"]: m["makespan"] for m in nom if m["name"] == a}
        tb = {m["seed"]: m["makespan"] for m in nom if m["name"] == b}
        s = sorted(set(ta) & set(tb))
        for x in s:
            ax[1].plot([2 * j, 2 * j + 1], [ta[x], tb[x]], color=col, alpha=0.5, marker="o", ms=3)
    ax[1].set_xticks(
        [0, 1, 2, 3],
        [
            "P3 並行\n加工2∥分類藍",
            "P4 依序\n加工2→分類藍",
            "P7 並行\n分類全部∥加工4",
            "P9 依序\n加工4→分類全部",
        ],
        fontsize=8,
    )
    ax[1].set_ylabel("完工時間 [s]（每線 = 同一種子）")
    ax[1].set_title("「同時」vs「然後」：同任務、不同階段結構")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_exec.png", dpi=110)
    plt.close(fig)
    # 甘特：seed 1 的 P3/P4/P7/P9
    fig, ax = plt.subplots(figsize=(12, 3.6))
    for i, nm in enumerate(("P3", "P4", "P7", "P9")):
        m = next(x for x in nom if x["name"] == nm and x["seed"] == 1)
        for r in m["skills"]:
            ax.barh(i, r["t1"] - r["t0"], left=r["t0"], color=SK_COL.get(r["action"], "#888"), height=0.6)
        for sl in m["stage_log"][:-1]:
            ax.plot([sl["t1"]] * 2, [i - 0.4, i + 0.4], color="k", lw=2)
        ax.text(m["makespan"] + 1, i, f"{m['makespan']:.0f} s", va="center", fontsize=8)
    ax.set_yticks(range(4), ["P3 並行", "P4 依序", "P7 並行", "P9 依序"])
    ax.invert_yaxis()
    ax.set_xlabel("t [s]（黑線 = 階段邊界；藍 上料、淺藍 下料、橘 搬運/分類、灰 等待加工）")
    ax.set_title("技能時間軸（seed 1）：並行階段在加工期間插入分類")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_gantt.png", dpi=110)
    plt.close(fig)


def plot_faults():
    fp = DATA / f"{TAG}_faults.json"
    if not fp.exists():
        return
    F = json.loads(fp.read_text())["results"]
    cats = [(nm, fk) for nm in ("P1", "P7") for fk in ("no_close_tr", "drop", "no_open_tr", "move")]
    oc = ("success", "escalated", "silent", "halted")
    col = {"success": "#2b8a3e", "escalated": "#e67700", "silent": "#c92a2a", "halted": "#868e96"}
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, (nm, fk) in enumerate(cats):
        r = [m for m in F if m["name"] == nm and m["fault"] == fk]
        left = 0
        for o in oc:
            n = sum(m["outcome"] == o for m in r)
            if n:
                ax.barh(
                    i,
                    n / len(r) * 100,
                    left=left,
                    color=col[o],
                    label=o if i == 0 or o != "success" else None,
                )
                ax.text(left + n / len(r) * 50, i, str(n), ha="center", va="center", fontsize=8, color="w")
            left += n / len(r) * 100
    ax.set_yticks(range(len(cats)), [f"{nm} {fk}" for nm, fk in cats])
    ax.invert_yaxis()
    ax.set_xlabel("回合比例 [%]（數字 = 回合數；每回合一個故障、觸發序號逐一掃過）")
    h, lb = ax.get_legend_handles_labels()
    uniq = dict(zip(lb, h, strict=False))
    ax.legend(uniq.values(), uniq.keys(), fontsize=8, loc="lower right")
    ax.set_title("高階指令下的 T208d 故障恢復")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_faults.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.anim:
        animate()
    if a.plots:
        plot_lang()
        plot_exec()
        plot_faults()


if __name__ == "__main__":
    main()
