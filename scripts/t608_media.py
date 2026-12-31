"""T608 圖表與動畫。

PYTHONPATH=.:scripts python3 scripts/t608_media.py --anim    # 被擋下的語句 → 接受的語句在工作站執行（離屏渲染）＋關節曲線
PYTHONPATH=.:scripts python3 scripts/t608_media.py --plots   # 讀報告 JSON 畫圖
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import t608_report as T  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
MEDIA = Path("docs/media")
CJK = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
SK_COL = {"load": "#1971c2", "unload": "#4dabf7", "sort": "#f08c00", "refill": "#e03131", "wait": "#868e96"}
C_OK, C_BAD, C_TXT, C_DIM, C_HEAD = (150, 220, 150), (255, 140, 120), (235, 238, 242), (165, 170, 180), (255, 220, 120)
W_P, H = 470, 340


def _font(sz):
    try:
        return ImageFont.truetype(CJK, sz)
    except OSError:
        return ImageFont.load_default()


FB, F, FS = _font(16), _font(14), _font(12)


def wrap(d, text, font, width):
    out, cur = [], ""
    for tok in (list(text) if any(ord(c) > 0x2E80 for c in text) else [w + " " for w in text.split(" ")]):
        if cur and d.textlength(cur + tok, font=font) > width:
            out.append(cur)
            cur = tok
        else:
            cur += tok
    return [*out, cur]


def stage_lines(prog):
    from sixaxis.orders import task_text

    return [f"階段 {k + 1}：" + "＋".join(task_text(t) for t in st) for k, st in enumerate(prog["stages"])]


def steps_panel(text: str, r, n_show: int) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
    """右側面板：原句 → 文法 → LLM 提案 → 字面證據 → 結論，依序出現 n_show 項。"""
    im = Image.new("RGB", (W_P, H), (24, 28, 36))
    d = ImageDraw.Draw(im)
    d.text((10, 6), "操作員", fill=C_HEAD, font=FB)
    y = 28
    for ln in wrap(d, text, F, W_P - 20)[:3]:
        d.text((10, y), ln, fill=C_TXT, font=F)
        y += 18
    y += 4
    from t608_write_md import ISSUE

    ev = "、".join(dict.fromkeys(ISSUE.get(i, ISSUE.get(i.split(":")[0], i)) for i in r.issues)) if r.issues else "通過：件數、類別、料箱、順序字樣都對得上"
    prog = r.program or r.proposal
    items = [("1 受控語言文法", "讀不懂 → 交給語言模型", C_DIM),
             ("2 語言模型的草案", stage_lines(prog) if prog else [r.message], C_TXT),
             ("3 草案與原句對照", ev, C_BAD if r.issues else C_OK),
             ("4 結論", "拒絕：手臂不動，請操作員改說法" if not r.ok else "複誦並由操作員確認 → 執行", C_OK if r.ok else C_BAD)]
    for i, (h, body, col) in enumerate(items[:n_show]):
        d.text((10, y), h, fill=C_HEAD, font=FS)
        y += 15
        for b in body if isinstance(body, list) else [body]:
            for ln in wrap(d, b, FS, W_P - 36)[:3]:
                d.text((22, y), ln, fill=col, font=FS)
                y += 15
        y += 3
        del i
    return im, d, y


def lab(img, left, right):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 24], fill=(20, 24, 32))
    d.text((8, 4), left, fill=C_TXT, font=F)
    d.text((im.width - 8 - d.textlength(right, font=F), 4), right, fill=(150, 190, 255), font=F)
    return np.asarray(im)


def animate(bad_ids, good_id, seed):
    from sixaxis.guard import GuardConfig
    from sixaxis.llmfront import CachedBackend, translate
    from sixaxis.ordercell import OrderCell
    from sixaxis.taskcell import CellConfig

    b = CachedBackend(T.cache_path(T.PRIMARY))
    rows = {r["id"]: r for r in T.load_set("test")}
    good = rows[good_id]
    r = translate(good["text"], b)
    assert r.ok and r.source == "llm" and T.compare(r.program, good["gold"]) == "exact"
    cell = OrderCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=15.0, n_tray=3, t_limit=600.0), gcfg=GuardConfig(),
                     program=r.program, render=True)
    s, frames, ft = cell.s, [], []
    rec = {"t": [], "q": [], "qd": [], "tau": [], "err": []}
    st = {"last": -1.0, "k": 0, "tau": [0.0] * 6, "cur": None, "t_cur": 0.0}
    orig = s._arm_torque

    def tau_rec():
        tau = orig()
        st["tau"] = tau.tolist()
        return tau

    s._arm_torque = tau_rec

    def views():
        v0 = s.sim.render(target=(0.20, 0.0, 0.15), eye=(1.15, 0.85, 1.05), size=(400, H), fov=50, yaw=30)
        v1 = s.sim.render(target=(0.22, 0.05, 0.10), eye=(-0.55, -0.05, 1.30), size=(300, H), fov=60, yaw=-150)
        return v0, v1

    def put(v, right, txt, n=1):
        fr = np.hstack([lab(v[0], "T608a 自由語句 → 檢查 → 執行", txt), lab(v[1], "取料區／料箱", ""), np.asarray(right)])
        frames.extend([fr] * n)
        ft.extend([s.t] * n)

    v = views()
    for i in bad_ids:
        q = translate(rows[i]["text"], b)
        assert not q.ok and q.code == "EVIDENCE"
        for k in range(5):
            put(v, steps_panel(rows[i]["text"], q, k)[0], "手臂靜止", 10 if k < 4 else 26)
    for k in range(5):
        put(v, steps_panel(good["text"], r, k)[0], "手臂靜止", 10 if k < 4 else 18)
    n_intro = len(frames)

    def run_panel(t):
        im = Image.new("RGB", (W_P, H), (24, 28, 36))
        d = ImageDraw.Draw(im)
        d.text((10, 6), "執行（T304 工作站，檢查與監控不變）", fill=C_HEAD, font=FB)
        y = 28
        for ln in wrap(d, good["text"], FS, W_P - 20)[:3]:
            d.text((10, y), ln, fill=C_DIM, font=FS)
            y += 15
        y += 4
        if cell.plan is not None:
            for k, _sp in enumerate(cell.plan.stages):
                cur = k == cell.stage_idx and cell.sp is not None
                done = k < cell.stage_idx or (cell.sp is None and cell.stage_idx >= k)
                for ln in wrap(d, ("▶ " if cur else ("√ " if done else "· ")) + stage_lines(r.program)[k], F, W_P - 20):
                    d.text((10, y), ln, fill=C_OK if cur else (C_DIM if done else C_TXT), font=F)
                    y += 18
        state, t_rem = cell.machine_state()
        d.text((10, y + 4), f"機台 {state}" + (f"  剩 {t_rem:4.1f} s" if state in ("BUSY", "STARTING") else ""), fill=C_TXT, font=FS)
        d.text((10, y + 20), f"目前技能：{st['cur'] or '—'}", fill=C_OK, font=FS)
        y0, Tm = 272, st.get("T", 70.0)

        def X(tt):
            return 10 + min(tt, Tm) / Tm * (W_P - 20)

        d.text((10, y0 - 17), f"時間軸 0–{Tm:.0f} s：加工機／手臂", fill=C_DIM, font=FS)
        ev = cell.m.events
        a_ = [e["t"] for e in ev if e["event"] == "CYCLE_START"]
        b_ = [e["t"] for e in ev if e["event"] == "CYCLE_DONE"] + ([t] if cell.m.cycle is not None else [])
        for x0, x1 in zip(a_, b_, strict=False):
            d.rectangle([X(x0), y0, X(x1), y0 + 12], fill=(47, 158, 68))
        for q in cell.skill_log + ([{"action": st["cur"], "t0": st["t_cur"], "t1": t}] if st["cur"] else []):
            d.rectangle([X(q["t0"]), y0 + 16, X(q["t1"]), y0 + 28], fill=SK_COL.get(q["action"], "#888888"))
        d.line([X(t), y0 - 4, X(t), y0 + 32], fill=(255, 255, 255), width=1)
        for i, (k, c) in enumerate(SK_COL.items()):
            d.rectangle([10 + 80 * i, y0 + 40, 20 + 80 * i, y0 + 50], fill=c)
            d.text((24 + 80 * i, y0 + 38), k, fill=C_TXT, font=FS)
        return im

    wc_pre = s.wc.pre_step

    def pre():
        wc_pre()
        st["k"] += 1
        if st["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            for k, x in (("t", s.t), ("q", q.tolist()), ("qd", qd.tolist()), ("tau", st["tau"]),
                         ("err", float(np.max(np.abs(s._q_cmd - q))))):
                rec[k].append(x)
        if s.t - st["last"] >= 0.3 - 1e-9:
            st["last"] = s.t
            put(views(), run_panel(s.t), f"t = {s.t:5.1f} s")

    s.wc.pre_step = pre
    for nm in ("sk_load", "sk_unload", "sk_sort", "sk_refill", "sk_wait"):
        def w(*a, _f=getattr(cell, nm), _nm=nm, **k):
            st["cur"], st["t_cur"] = _nm[3:], s.t
            try:
                return _f(*a, **k)
            finally:
                st["cur"] = None

        setattr(cell, nm, w)
    m = cell.run()
    put(views(), run_panel(s.t), f"完成 {s.t:.1f} s", 24)
    cell.close()
    print("anim", len(frames), m["outcome"], m["makespan"], "goal", m["goal_ok"])
    TAG = T.TAG
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=12, macro_block_size=2, quality=5)
    gif = [Image.fromarray(x).resize((760, int(760 * H / frames[0].shape[1])), Image.LANCZOS)
           for x in frames[:n_intro:6] + frames[n_intro::9]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=400, loop=0, optimize=True)
    n1 = 66 * len(bad_ids)
    keys = {"key_reject": n1 - 1, "key_accept": n_intro - 1, "key_run": n_intro + (len(frames) - n_intro) // 2, "key_end": -1}
    for nm, i in keys.items():
        Image.fromarray(frames[i]).quantize(colors=128).save(MEDIA / f"{TAG}_{nm}.png", optimize=True)
    t = np.array(rec["t"])
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for k, (key, yl) in enumerate((("q", "關節角 [rad]"), ("qd", "關節速度 [rad/s]"), ("tau", "力矩 [N·m]"))):
        Y = np.array(rec[key])
        for j in range(6):
            ax[k].plot(t, Y[:, j], lw=0.8, label=f"J{j + 1}")
        ax[k].set_ylabel(yl)
    ax[3].semilogy(t, np.maximum(np.array(rec["err"]) * 1e3, 1e-4), lw=0.8, color="k")
    ax[3].set_ylabel("最大追蹤誤差 [mrad]")
    ax[3].set_xlabel("時間 [s]（底色＝技能：橘 搬運入箱／藍 上料／淺藍 下料／紅 補料／灰 等待）")
    ax[0].legend(ncol=6, fontsize=8, loc="upper right")
    for a in ax:
        a.grid(alpha=0.3)
        for q in m["skills"]:
            a.axvspan(q["t0"], q["t1"], color=SK_COL.get(q["action"], "#888"), alpha=0.12, lw=0)
    fig.suptitle(f"T608 示範 {good_id}（種子 {seed}）：關節角、速度、力矩與追蹤誤差")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)
    demo = {"bad": list(bad_ids), "good": good_id, "seed": seed, "outcome": m["outcome"], "goal_ok": m["goal_ok"],
            "makespan": m["makespan"], "max_err_mrad": float(np.max(rec["err"]) * 1e3),
            "max_tau": [float(x) for x in np.max(np.abs(np.array(rec["tau"])), axis=0)], "n_frames": len(frames)}
    Path("data/t608_demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1), encoding="utf-8")


# ====================================================================== 圖表
INK, MUTE, GRID = "#191919", "#666666", "#e4e4e4"
RES = (("exact", "完全正確", "#257de0", "white"), ("order", "只有順序錯", "#f2a600", INK), ("content", "內容錯", "#ec4647", "white"),
       ("reject", "被拒絕", "#c9ccd1", INK))


def _clean(ax):
    for k in ("top", "right", "left"):
        ax.spines[k].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=MUTE, labelcolor=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.8)


def plot_outcome(D):
    """正例：四種結果的句數（分段橫條）；負例：每條拒絕規則被接受的句數。"""
    import t608_write_md as W

    R = D["models"][D["primary"]]["rates"]["test"]
    rows = [("只用 T304 文法", D["grammar"]["test"]), ("只用 LLM", R["LLM"]), ("LLM＋字面證據", R["LLM+證據"]), ("完整流程", R["完整"])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for i, (_, r) in enumerate(rows):
        x = 0
        for k, lab_, c, ink in RES:
            if r[k]:
                a.barh(i, r[k], left=x, color=c, height=0.56, edgecolor="white", lw=2)
                if r[k] >= 4:
                    a.text(x + r[k] / 2, i, str(r[k]), ha="center", va="center", color=ink, fontsize=10)
            x += r[k]
    a.set_yticks(range(len(rows)), [n for n, _ in rows])
    a.invert_yaxis()
    a.set_xlim(0, rows[0][1]["n_pos"])
    a.set_xlabel(f"句數（{rows[0][1]['n_pos']} 句可執行的自由語句）", color=MUTE)
    a.set_title("可執行的語句：轉換結果", loc="left", fontsize=12, color=INK)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in RES]
    a.legend(h, [x[1] for x in RES], ncol=4, frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    _clean(a)
    a.grid(False)
    N = D["neg_by_rule"]
    y = np.arange(len(N))
    b.barh(y - 0.19, [v["llm"] for v in N.values()], height=0.34, color="#f47230", label="只用 LLM")
    b.barh(y + 0.19, [v["full"] for v in N.values()], height=0.34, color="#257de0", label="完整流程")
    for i, v in enumerate(N.values()):
        b.text(v["llm"] + 0.12, i - 0.19, str(v["llm"]), va="center", fontsize=9, color=MUTE)
        b.text(v["full"] + 0.12, i + 0.19, str(v["full"]), va="center", fontsize=9, color=MUTE)
    b.set_yticks(y, [f"{W.RULE[int(k)]}" for k in N])
    b.invert_yaxis()
    b.set_xlim(0, 12.8)
    b.set_xlabel("被接受的句數（每種 12 句，都應該拒絕）", color=MUTE)
    b.set_title("應拒絕的語句：錯誤接受", loc="left", fontsize=12, color=INK)
    b.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    _clean(b)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{T.TAG}_outcome.png", dpi=130)
    plt.close(fig)


def plot_mutation(D):
    m = [(n, D["mutation"][k]) for k, n in T.MUTATIONS.items()]
    m.sort(key=lambda x: -x[1]["caught"] / x[1]["n"])
    fig, a = plt.subplots(figsize=(8.6, 4.8))
    for i, (_, v) in enumerate(m):
        p = 100 * v["caught"] / v["n"]
        a.barh(i, p, height=0.52, color="#257de0")
        a.plot(v["ci"], [i, i], color=INK, lw=1.2)
        a.text(max(p, v["ci"][1]) + 1.5, i, f"{v['caught']}/{v['n']}", va="center", fontsize=9, color=MUTE)
    a.set_yticks(range(len(m)), [n for n, _ in m])
    a.invert_yaxis()
    a.set_xlim(0, 113)
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_xlabel("被字面證據檢查擋下的比例 [%]（黑線＝95 % Wilson 區間）", color=MUTE)
    a.set_title("正確程式只改錯一處時，檢查能不能發現", loc="left", fontsize=12, color=INK)
    _clean(a)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{T.TAG}_mutation.png", dpi=130)
    plt.close(fig)


def plot_models(D):
    """不同大小的模型在同一半測試集：正例正確率與內容錯誤的接受數（兩張圖，不用雙軸）。"""
    ms = D["model_scaling"]
    lab_ = [x["label"] for x in ms]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
    y = np.arange(len(ms))
    for a, key, title, unit in ((ax[0], "exact_pct", "正例完全正確 [%]", ""), (ax[1], "wrong", "內容錯誤的接受 [句]", "")):
        for d, cfg, c in ((-0.19, "LLM", "#f47230"), (0.19, "完整", "#257de0")):
            v = [x[cfg][key] for x in ms]
            a.barh(y + d, v, height=0.34, color=c, label="只用 LLM" if cfg == "LLM" else "完整流程")
            for i, q in enumerate(v):
                a.text(q + (1.2 if key == "exact_pct" else 0.012 * (1 + max(x["LLM"]["wrong"] for x in ms))), i + d, f"{q:.0f}{unit}", va="center", fontsize=9, color=MUTE)
        a.set_title(title, loc="left", fontsize=11, color=INK)
    ax[1].set_xlim(0, max(x["LLM"]["wrong"] for x in ms) * 1.18 + 1)
    ax[0].set_xlim(0, 108)
    v = [x["latency"] for x in ms]
    ax[2].barh(y, v, height=0.4, color="#8a8f98")
    for i, q in enumerate(v):
        ax[2].text(q + max(v) * 0.02, i, f"{q:.1f}", va="center", fontsize=9, color=MUTE)
    ax[2].set_xlim(0, max(v) * 1.18)
    ax[2].set_title("每句時間中位數 [s]（4 核 CPU）", loc="left", fontsize=11, color=INK)
    for a in ax:
        a.set_yticks(y, lab_ if a is ax[0] else [""] * len(y))
        a.invert_yaxis()
        _clean(a)
    ax[0].legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(MEDIA / f"{T.TAG}_models.png", dpi=130)
    plt.close(fig)


def plot_pipeline():
    fig, a = plt.subplots(figsize=(12.5, 3.1))
    a.set_xlim(0, 125)
    a.set_ylim(0, 31)
    a.axis("off")
    B = [(1, "自由語句", "中文或英文", "#f1f3f5"), (18.6, "T304 文法", "讀得懂就直接用", "#dbe9fb"), (36.2, "LLM", "提出程式草案", "#fde5d8"),
         (53.8, "格式與範圍", "契約＋T304 驗證", "#dbe9fb"), (71.4, "字面證據", "草案與原句互相對照", "#dbe9fb"), (89, "操作員確認", "看複誦的程式", "#e6f4ea"),
         (106.6, "T304 工作站", "庫存與幾何預檢→執行", "#f1f3f5")]
    for x, h, t, c in B:
        a.add_patch(plt.Rectangle((x, 14), 15.6, 11, facecolor=c, edgecolor="#b9bec6", lw=1))
        a.text(x + 7.8, 21.2, h, ha="center", va="center", fontsize=11, color=INK)
        a.text(x + 7.8, 16.9, t, ha="center", va="center", fontsize=8, color=MUTE)
    ar = {"arrowstyle": "-|>", "color": "#666666", "lw": 1.2}
    for i in range(len(B) - 1):
        a.annotate("", (B[i + 1][0], 19.5), (B[i][0] + 15.6, 19.5), arrowprops=ar)
    a.plot([26.4, 26.4, 114.4], [25, 27.6, 27.6], color="#666666", lw=1.2)
    a.annotate("", (114.4, 25), (114.4, 27.9), arrowprops=ar)
    a.text(70, 29.8, "文法讀得懂：不經過 LLM，也不需要確認", ha="center", va="center", fontsize=9, color=MUTE)
    for x in (26.4, 44, 61.6, 79.2, 96.8, 114.4):
        a.annotate("", (x, 7), (x, 14), arrowprops=ar | {"color": "#ec4647"})
    a.text(70.4, 4.6, "任何一步不通過 → 拒絕並說明原因，手臂不動", ha="center", va="center", fontsize=10, color="#b3261e")
    fig.savefig(MEDIA / f"{T.TAG}_pipeline.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plots():
    D = json.loads(T.OUT.read_text(encoding="utf-8"))
    plot_pipeline()
    plot_outcome(D)
    plot_mutation(D)
    plot_models(D)
    print("plots done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--bad", default="")
    ap.add_argument("--good", default="")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.anim:
        animate([x for x in a.bad.split(",") if x], a.good, a.seed)
    if a.plots:
        plots()


if __name__ == "__main__":
    main()
