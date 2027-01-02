"""T603 圖表與動畫（讀 docs/test-reports/data/<TAG>.json；動畫另需 data/t603_runs/snap 或 models/t603）。

圖 1 `_base.png`：起點策略直接移植到修正後環境，六種觀測條件的成功率（三條鏈的點與平均）。
圖 2 `_info.png`：閉合前「估測已失準」能不能由觀測看出——各組觀測的 AUC。
圖 3 `_curve.png`：接續訓練各時間點的成功率（相機條件與無感知誤差條件），有／無時效與動作歷史。
動畫：同一情境，左＝有時效與動作歷史、右＝對照；上＝場景，下＝相機影像（黃＝估測、青＝真值）與時效。
  情境＝相機條件段末策略「第一個左成右敗」與「第一個左敗右成」，不代表比例。

PYTHONPATH=.:scripts python3 scripts/t603_media.py [--plots]
"""

from __future__ import annotations

import json
import sys

import matplotlib
import t603_report as S

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
MEDIA = S.F.ROOT / "docs" / "media"
AUG, BASE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
NAME = {"aug": "加時效與動作歷史", "base": "對照（觀測不變）"}
COND = {"clean": "無感知誤差（真值）", "gt": "真值＋2 mm／2° 雜訊", "noocc": "誤差模型，不遮擋", "model0": "誤差模型（有遮擋）",
        "cam": "渲染相機", "model10": "誤差模型＋0–10 mm 偏差"}
W, H = 360, 270


def style(a, axis="both"):
    a.grid(alpha=0.25, axis=axis, lw=0.6)
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)


def fig_base(M):
    R = M["base"]["rate"]
    fig, a = plt.subplots(figsize=(8.6, 3.6), constrained_layout=True)
    for i, c in enumerate(COND):
        v = R[c]["values"]
        y = len(COND) - 1 - i
        a.plot([min(v), max(v)], [y, y], color="#c9ced6", lw=2, zorder=1)
        for s, x in enumerate(v):
            a.plot(x, y, marker="o^s"[s], ms=8, color=MUTED, mec="white", mew=1.2, ls="none", zorder=2, label=f"鏈 {s}" if i == 0 else None)
        a.plot(R[c]["mean"], y, marker="|", ms=20, mew=3, color=AUG, ls="none", zorder=3, label="平均" if i == 0 else None)
        a.text(1.005, y, f"{R[c]['mean']:.3f}", va="center", fontsize=10, color=INK, transform=a.get_yaxis_transform())
    a.set_yticks(range(len(COND))[::-1], list(COND.values()))
    a.set_xlabel("成功率（驗證集 200 情境）")
    a.set_xlim(0.4, 1.0)
    a.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    style(a, "x")
    fig.savefig(MEDIA / f"{S.TAG}_base.png", dpi=130)
    plt.close(fig)


def fig_info(M):
    Q = M["info"]["auc"]
    lab = {"step": "只看經過時間", "age": "只看時效", "base": "原觀測（42 維）", "base+age": "原觀測＋時效", "base+act": "原觀測＋動作歷史", "all": "全部（63 維）"}
    fig, a = plt.subplots(figsize=(8.6, 3.3), constrained_layout=True)
    for i, (k, nm) in enumerate(lab.items()):
        y, e = len(lab) - 1 - i, Q[k]
        a.plot(e["ci"], [y, y], color=AUG, lw=2, solid_capstyle="round")
        a.plot(e["auc"], y, "o", ms=9, color=AUG, mec="white", mew=1.5)
        a.text(1.005, y, f"{e['auc']:.3f}", va="center", fontsize=10, color=INK, transform=a.get_yaxis_transform())
    a.axvline(0.5, color=INK, lw=1, ls=":")
    a.text(0.503, len(lab) - 0.45, "猜測", fontsize=9, color=MUTED)
    a.set_yticks(range(len(lab))[::-1], list(lab.values()))
    a.set_xlim(0.45, 1.0)
    a.set_ylim(-0.6, len(lab) - 0.1)
    a.set_xlabel("辨識「估測誤差 > 5 mm」的 AUC（點）與 95 % 區間（線），情境分組交叉驗證")
    style(a, "x")
    fig.savefig(MEDIA / f"{S.TAG}_info.png", dpi=130)
    plt.close(fig)


def fig_curve(M):
    T, seeds = M["trained"]["rate"], M["now"]
    fig, ax = plt.subplots(2, len(seeds), figsize=(5.6 * len(seeds), 6.6), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for i, (c, ttl) in enumerate((("cam", "相機條件"), ("clean", "無感知誤差"))):
        for j, s in enumerate(seeds):
            a, k = ax[i, j], str(s)
            st = M["base"]["rate"][c]["values"][M["pairs"][k]]
            a.axhline(st, color=MUTED, lw=1.5, ls="--", label="起點（未續訓）")
            for arm, col, mk in (("aug", AUG, "o"), ("base", BASE, "s")):
                y = T[c][arm][k]
                a.plot(np.array(M["late"]) / 1e3, y, color=col, lw=2, marker=mk, ms=8, mec="white", mew=1.2, label=NAME[arm])
            if c == "clean" and "posthoc" in M:
                a.plot(np.array(M["late"]) / 1e3, M["posthoc"]["rate_clean_age"][k], color=AUG, lw=2, ls=":", marker="o", ms=8, mfc="white", mew=1.8,
                       label="加時效與動作歷史，時效改取自相機")
            a.set_title(f"{ttl}，種子 {s}：後段平均 {np.mean(T[c]['aug'][k]):.3f} 對 {np.mean(T[c]['base'][k]):.3f}", fontsize=10.5)
            style(a)
            a.set_xticks(np.array(M["late"]) / 1e3)
    for a in ax[1]:
        a.set_xlabel("接續訓練步數 [千步]")
    for a in ax[:, 0]:
        a.set_ylabel("成功率（驗證集 200 情境）")
    ax[0, 0].set_ylim(0, 1)
    ax[0, 0].legend(frameon=False, loc="upper left", ncol=3, fontsize=9)
    h, lb = ax[1, 0].get_legend_handles_labels()
    ax[1, 0].legend([x for x, t in zip(h, lb, strict=True) if "改取自" in t], [t for t in lb if "改取自" in t], frameon=False, loc="upper left", fontsize=9)
    fig.savefig(MEDIA / f"{S.TAG}_curve.png", dpi=120)
    plt.close(fig)


def episode(arm: str, s: int, seed: int, run: str | None = None) -> tuple[dict, list, dict]:
    """策略（預設段末）在相機條件重播一個情境：(指標, 畫面, 逐步紀錄)。"""
    import t302_media as M2
    from PIL import Image

    env = S.H.make_cond("cam", S.DT.TRAIN_KW)
    pol = S.load_policy(env, run or f"{arm}_t{S.LATE[-1]}", s)
    fr, log = [], {k: [] for k in ("t", "q", "qd", "tau", "exy", "age")}

    def grab(tag=""):
        exy = 1e3 * float(np.hypot(*(env.obs_m["po"] - env.last["po"])[:2]))
        sc = env.pbr.render(target=(0.45, 0.0, 0.2), eye=(1.25, -0.85, 0.95), size=(W, H), supersample=1, fov=42, yaw=-30)
        cam = np.asarray(Image.fromarray(M2.cam_panel(env.hook.cam, env, env.hook, W, f"age {env.ages[-1]:4.2f} s  err {exy:5.1f} mm{tag}")))
        fr.append(np.concatenate([sc, cam], axis=0))

    orig = env.step

    def step(a):
        out = orig(a)
        q, qd = env.pbr.get_state()
        for k, v in zip(log, (env.k * env.dt_c, q, qd, out[4]["tau"], 1e3 * float(np.hypot(*(env.obs_m["po"] - env.last["po"])[:2])), env.ages[-1]), strict=True):
            log[k].append(v)
        if env.k % 2 == 0:
            grab()
        return out

    env.step = step
    r = S.H.run_hist_episode(env, pol, seed)
    grab("  " + ("SUCCESS" if r["success"] else "FAIL"))
    env.close()
    return r, fr, {k: np.array(v) for k, v in log.items()}


def anim(M) -> dict:
    import imageio.v2 as imageio
    import t602_pair_anim as PA
    from PIL import Image
    from t201_report import label

    s = M["now"][0]
    rows = {arm: S.expand(M["rows"][f"val/cam/{arm}_t{S.LATE[-1]}_s{s}"]) for arm in S.ARMS}
    bits = {arm: "".join(str(int(r["success"])) for r in v) for arm, v in rows.items()}
    seeds = PA.pick(bits["base"], bits["aug"], S.SETS["val"])
    rate = {arm: np.mean([r["success"] for r in rows[arm]]) for arm in rows}
    E, frames = {}, []
    for sd in seeds:
        for arm in ("aug", "base"):
            E[sd, arm] = episode(arm, s, sd)
            if E[sd, arm][0]["success"] != rows[arm][sd - S.SETS["val"][0]]["success"]:
                raise RuntimeError(f"重播與評估不同：{arm} {sd}")
        n = max(len(E[sd, a][1]) for a in S.ARMS)
        for i in range(n):
            frames.append(np.concatenate([label(E[sd, a][1][min(i, len(E[sd, a][1]) - 1)], f"{nm}: {rate[a]:.3f} on 200 | scenario {sd}")
                                          for a, nm in (("aug", "with age+actions"), ("base", "control"))], axis=1))
        frames += [frames[-1]] * 8
    imageio.mimsave(MEDIA / f"{S.TAG}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((x.shape[1] * 3 // 5, x.shape[0] * 3 // 5), Image.LANCZOS) for x in frames[::3]]
    pal = [x.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for x in gif]
    pal[0].save(MEDIA / f"{S.TAG}.gif", save_all=True, append_images=pal[1:], duration=300, loop=0, optimize=True)
    n0 = max(len(E[seeds[0], a][1]) for a in S.ARMS)
    Image.fromarray(frames[n0 - 1]).save(MEDIA / f"{S.TAG}_key.png", optimize=True)
    fig, ax = plt.subplots(5, 2, figsize=(12, 10.5), sharex=True, sharey="row")
    for j, arm in enumerate(("aug", "base")):
        r, _, L = E[seeds[0], arm]
        for i, y in enumerate((np.degrees(L["q"]), np.degrees(L["qd"]), L["tau"], L["exy"], L["age"])):
            ax[i, j].plot(L["t"], y, lw=1.2, color=INK if i > 2 else None)
            style(ax[i, j])
        ax[0, j].set_title(f"{NAME[arm]}（種子 {s}），情境 {seeds[0]}：{'成功' if r['success'] else '失敗'}", fontsize=10.5)
        ax[4, j].set_xlabel("時間 [s]")
    for a, lab in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]", "關節力矩 [N·m]", "估測水平誤差 [mm]", "估測時效 [s]"), strict=True):
        a.set_ylabel(lab)
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], ncol=6, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{S.TAG}_joint_curves.png", dpi=90)
    plt.close(fig)
    return {"seed_model": s, "scenarios": seeds, "frames": len(frames), "rate": rate,
            "episodes": [{"scenario": sd, "arm": arm, "success": e[0]["success"], "acc_mm": e[0]["acc_mm"], "eclose_xy": e[0].get("eclose_xy"),
                          "age_max": float(e[2]["age"].max()), "exy_max": float(e[2]["exy"].max())} for (sd, arm), e in E.items()]}


if __name__ == "__main__":
    p = S.DATA / f"{S.TAG}.json"
    M = json.loads(p.read_text())
    fig_base(M)
    fig_info(M)
    if "trained" in M:
        fig_curve(M)
        if "--plots" not in sys.argv:
            M["anim"] = anim(M)
            print(json.dumps(M["anim"], ensure_ascii=False, default=float))
            p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
