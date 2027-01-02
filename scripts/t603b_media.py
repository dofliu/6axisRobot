"""T603b 圖表與動畫（讀 docs/test-reports/data/<TAG_B>.json；動畫另需 models/t603 與 models/f008c）。

圖 1 `_pairs.png`：四對訓練逐對的 aug − base（相機條件）與合併估計；右＝扣掉無感知誤差條件後的差（A2 修正版）。
圖 2 `_rates.png`：每一對的起點、對照、加新觀測的成功率；左＝驗證集後段平均、右＝測試集最佳存檔。
圖 3 `_fail.png`：測試集相機條件的失敗型態。
動畫：同一測試情境，左＝起點直接移植、中＝對照（最佳存檔）、右＝加新觀測（最佳存檔）；上＝場景、下＝相機影像（黃＝估測、青＝真值）。
  情境依規則挑「第一個起點成、加新觀測敗」與「第一個起點敗、加新觀測成」，不代表比例。

PYTHONPATH=.:scripts python3 scripts/t603b_media.py [--plots]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import t603_media as T
import t603_report as S

plt, MEDIA, AUG, BASE, INK, MUTED = T.plt, T.MEDIA, T.AUG, T.BASE, T.INK, T.MUTED
NAME = {"start": "起點（直接移植，未續訓）", "base": "對照（續訓，觀測不變）", "aug": "續訓＋時效與動作歷史"}
FAIL = (("success", "成功", "#d5d9df"), ("fail_frozen", "閉合時估測已失準", "#6a4ce2"), ("fail_noclose", "從未閉合", "#f2a600"), ("fail_other", "估測正常但失敗", "#00b894"))
SEED = 2  # 動畫的訓練種子：本次新訓練的第一對


def forest(a, d: dict, labels: list[str]):
    """逐對的點與情境群集區間；最下兩列＝四對平均（情境群集區間、以對為單位的 t 區間）。"""
    n = len(d["pair"])
    for i, p in enumerate(d["pair"]):
        y = n + 1.6 - i
        a.plot([p["lo"], p["hi"]], [y, y], color=AUG, lw=2, solid_capstyle="round")
        a.plot(p["diff"], y, "o", ms=9, color=AUG, mec="white", mew=1.5)
    m = d["pooled"]["diff"]
    for y, (lo, hi) in ((1, (d["pooled"]["lo"], d["pooled"]["hi"])), (0, d["between"]["ci"])):
        a.plot([lo, hi], [y, y], color=INK, lw=2, solid_capstyle="round", clip_on=True)
        a.plot(m, y, "D", ms=8, color=INK, mec="white", mew=1.5)
    a.axvline(0, color=MUTED, lw=1)
    a.axhline(1.8, color="#d5d9df", lw=0.8)
    a.set_yticks([n + 1.6 - i for i in range(n)] + [1, 0], labels + ["平均（區間只含情境抽樣）", "平均（區間含種子間差異）"])
    a.set_ylim(-0.6, n + 2.2)
    T.style(a, "x")


def fig_pairs(M):
    ps = M["now"]
    lab = [f"訓練種子 {s}（起點鏈 {M['pairs'][str(s)]}）" for s in ps]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True, sharex=True, constrained_layout=True)
    forest(ax[0], M["trained"]["diff"]["cam"], lab)
    forest(ax[1], M["posthoc"]["did_age"], lab)
    ax[0].set_title("相機條件：加新觀測 − 對照", fontsize=11, loc="left")
    ax[1].set_title("再減去無感知誤差條件的同一個差（A2 修正版）", fontsize=11, loc="left")
    for a in ax:
        a.set_xlabel("成功率差（後段四個時間點平均，驗證集 200 情境）")
    fig.savefig(MEDIA / f"{S.TAG_B}_pairs.png", dpi=130)
    plt.close(fig)


def fig_rates(M):
    ps, late, te = M["now"], M["trained"]["rate"]["cam"], M["test_set"]["rate"]
    st = M["base"]["rate"]["cam"]["values"]
    ch = [M["pairs"][str(s)] for s in ps]
    D = (("驗證集：60 000–96 000 步四個存檔的平均", [st[c] for c in ch], {a: [np.mean(late[a][str(s)]) for s in ps] for a in S.ARMS}),
         ("測試集：固定評估集挑選的最佳存檔", [te["start"][str(c)] for c in ch], {a: [te[a][str(s)] for s in ps] for a in S.ARMS}))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.5), sharey=True, sharex=True, constrained_layout=True)
    for a, (ttl, s0, arm) in zip(ax, D, strict=True):
        for i in range(len(ps)):
            y = len(ps) - 1 - i
            v = [s0[i], arm["aug"][i], arm["base"][i]]
            a.plot([min(v), max(v)], [y, y], color="#d5d9df", lw=2, zorder=1)
            a.plot(v[0], y, marker="|", ms=20, mew=3, color=INK, ls="none", zorder=2, label=NAME["start"] if i == 0 else None)
            a.plot(v[2], y, marker="s", ms=9, color=BASE, mec="white", mew=1.4, ls="none", zorder=3, label=NAME["base"] if i == 0 else None)
            a.plot(v[1], y, marker="o", ms=9, color=AUG, mec="white", mew=1.4, ls="none", zorder=4, label=NAME["aug"] if i == 0 else None)
        a.set_title(ttl, fontsize=11, loc="left")
        a.set_xlabel("相機條件的成功率")
        T.style(a, "x")
    ax[0].set_yticks(range(len(ps))[::-1], [f"訓練種子 {s}（起點鏈 {c}）" for s, c in zip(ps, ch, strict=True)])
    ax[0].set_xlim(0, 1)
    ax[0].set_ylim(-0.5, len(ps) - 0.5)
    h, lb = ax[0].get_legend_handles_labels()
    fig.legend(h, lb, frameon=False, ncol=3, loc="outside upper center", fontsize=10)
    fig.savefig(MEDIA / f"{S.TAG_B}_rates.png", dpi=130)
    plt.close(fig)


def fig_fail(M):
    F = M["test_set"]["failure"]
    fig, a = plt.subplots(figsize=(10.5, 2.9), constrained_layout=True)
    for i, (k, nm) in enumerate(NAME.items()):
        x, y = 0.0, len(NAME) - 1 - i
        for key, lab, col in FAIL:
            w = 100 * F[k][key]
            a.barh(y, w, left=x, height=0.52, color=col, edgecolor="white", lw=2, label=lab if i == 0 else None)
            if w >= 4:
                a.text(x + w / 2, y, f"{w:.1f}", ha="center", va="center", fontsize=10, color="white" if col == "#6a4ce2" else INK)
            x += w
    a.set_yticks(range(len(NAME))[::-1], [f"{nm}\n{F[k]['n']} 回合" for k, nm in NAME.items()])
    a.set_xlim(0, 100)
    a.set_xlabel("占全部回合的比例 [%]（測試集，相機條件；< 4 % 不標數字，見報告的表）")
    a.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    T.style(a, "x")
    fig.savefig(MEDIA / f"{S.TAG_B}_fail.png", dpi=130)
    plt.close(fig)


def anim(M) -> dict:
    import imageio.v2 as imageio
    import t602_pair_anim as PA
    from PIL import Image
    from t201_report import label

    runs = {"start": ("start", S.PAIRS[SEED]), "base": ("base_best", SEED), "aug": ("aug_best", SEED)}
    eng = {"start": "start policy (not retrained)", "base": "retrained, control", "aug": "retrained, age+actions"}
    bits = {k: M["rows"][f"test/cam/{r}_s{s}"]["success"] for k, (r, s) in runs.items()}
    rate = {k: b.count("1") / len(b) for k, b in bits.items()}
    scen = PA.pick(bits["aug"], bits["start"], S.SETS["test"])
    E, frames = {}, []
    for sd in scen:
        for k, (r, s) in runs.items():
            E[sd, k] = T.episode("aug" if k == "aug" else "base", s, sd, run=r)
            if int(E[sd, k][0]["success"]) != int(bits[k][sd - S.SETS["test"][0]]):
                raise RuntimeError(f"重播與評估不同：{k} {sd}")
        n = max(len(E[sd, k][1]) for k in runs)
        for i in range(n):
            frames.append(np.concatenate([label(E[sd, k][1][min(i, len(E[sd, k][1]) - 1)], f"{eng[k]}: {rate[k]:.3f} | scenario {sd}") for k in runs], axis=1))
        frames += [frames[-1]] * 8
    imageio.mimsave(MEDIA / f"{S.TAG_B}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((x.shape[1] // 2, x.shape[0] // 2), Image.LANCZOS) for x in frames[::4]]
    pal = [x.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for x in gif]
    pal[0].save(MEDIA / f"{S.TAG_B}.gif", save_all=True, append_images=pal[1:], duration=400, loop=0, optimize=True)
    n0 = max(len(E[scen[0], k][1]) for k in runs)
    Image.fromarray(frames[n0 - 1]).save(MEDIA / f"{S.TAG_B}_key.png", optimize=True)
    fig, ax = plt.subplots(5, 3, figsize=(14, 10), sharex=True, sharey="row")
    for j, k in enumerate(runs):
        r, _, L = E[scen[0], k]
        for i, y in enumerate((np.degrees(L["q"]), np.degrees(L["qd"]), L["tau"], L["exy"], L["age"])):
            ax[i, j].plot(L["t"], y, lw=1.2, color=INK if i > 2 else None)
            T.style(ax[i, j])
        ax[0, j].set_title(f"{NAME[k]}，情境 {scen[0]}：{'成功' if r['success'] else '失敗'}", fontsize=10.5)
        ax[4, j].set_xlabel("時間 [s]")
    for a, lab in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]", "關節力矩 [N·m]", "估測水平誤差 [mm]", "估測時效 [s]"), strict=True):
        a.set_ylabel(lab)
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], ncol=6, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{S.TAG_B}_joint_curves.png", dpi=80)
    plt.close(fig)
    return {"seed_model": SEED, "scenarios": scen, "frames": len(frames), "rate": rate,
            "episodes": [{"scenario": sd, "run": k, "success": e[0]["success"], "acc_mm": e[0]["acc_mm"], "eclose_xy": e[0].get("eclose_xy"),
                          "collision": e[0].get("collision"), "t_end": float(e[2]["t"][-1]), "age_max": float(e[2]["age"].max()), "exy_max": float(e[2]["exy"].max())}
                         for (sd, k), e in E.items()]}


if __name__ == "__main__":
    p = S.DATA / f"{S.TAG_B}.json"
    M = json.loads(p.read_text())
    fig_pairs(M)
    fig_rates(M)
    fig_fail(M)
    if "--plots" not in sys.argv:
        M["anim"] = anim(M)
        print(json.dumps(M["anim"], ensure_ascii=False, default=float))
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
