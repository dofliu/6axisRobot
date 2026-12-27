"""F009 圖與動畫（資料：scripts/f009_segment.py 的 JSON）。

圖 1 各鏈的學習曲線（評估集 50 回合）與段內驗證集成功率（200 情境，Wilson 95 %），橫軸為離段起點的步數；
圖 2 起點、續訓後、段內平均、段末與各差值的區間。
動畫：兩組都有的鏈（併入先前執行時只取本次新增對照的鏈）中段末差距最大者，段末的 v1（左）與 v3（右），
同一批驗證情境中第一個「左敗右成」與第一個「左成右敗」。

F009_CACHE=<暫存目錄> PYTHONPATH=.:scripts python3 scripts/f009_media.py [--tag <TAG>] [--plots]
"""

from __future__ import annotations

import json
import sys

import f008c_media as M8
import f009_segment as S
import matplotlib.pyplot as plt
import numpy as np
import t602_pair_anim as PA

F, COL, NAME, MK, INK, MUTED = S.F, M8.COL, M8.NAME, M8.MK, M8.INK, M8.MUTED


def rel(chain: str, t) -> np.ndarray:
    """全域步數 → 離段起點的千步數。"""
    return (np.asarray(t, float) - S.BOUNDS[chain][0]) / 1e3


def curves(M: dict) -> str:
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True, sharex=True)
    logs = S.start_logs()
    for a, c in zip(ax, S.CHAINS, strict=True):
        t0 = S.BOUNDS[c][0]
        pre = [e for e in logs[c]["curve"] if t0 - 70_000 <= e["timesteps"] <= t0]
        a.plot(rel(c, [e["timesteps"] for e in pre]), [e["success_rate"] for e in pre], color=MUTED, lw=1.2,
               label="上一段（v1，兩組共同起點），評估集 50 回合")
        a.axvline(0, color=MUTED, lw=0.8)
        a.axvline(32, color=MUTED, lw=1.0, ls="--", label="place 的 8× 預算點離段起點的步數")
        a.axhline(M["val"]["start"][c][S.START]["rate"], color=INK, ls=":", lw=1.2, label="起點的驗證集成功率")
        for g in ("v1", "v3"):
            if c not in M["val"].get(g, {}):
                continue
            cv = M["train"][g][c]["curve"]
            a.plot(rel(c, [p["timesteps"] for p in cv]), [p["success_rate"] for p in cv], color=COL[g], lw=1.0, alpha=0.45,
                   label=f"{NAME[g]}，評估集 50 回合")
            at = (*S.POINTS, S.END)
            e = [M["val"][g][c][p] for p in at]
            y, w = np.array([x["rate"] for x in e]), np.array([x["wilson"] for x in e])
            a.errorbar(rel(c, [S.AT[c][p] for p in at]) + {"v1": -1, "v3": 1}[g], y, yerr=[y - w[:, 0], w[:, 1] - y], color=COL[g],
                       marker=MK[g], ms=7, lw=2, capsize=2.5, elinewidth=1, label=f"{NAME[g]}，驗證集 200 情境")
        a.set_title(f"{c}（起點 {t0:,d} 步）" + ("" if c in M["val"].get("v1", {}) else "：v1 待 F009b"), fontsize=10)
        a.set_xlabel("離段起點的訓練步數（千步）")
        M8.style(a)
    ax[0].set_ylabel("成功率")
    ax[0].set_ylim(0, 1)
    h, lab = max((a.get_legend_handles_labels() for a in ax), key=lambda x: len(x[1]))
    fig.legend(h, lab, ncol=3, loc="lower center", fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    return M8.save(fig, M, "curves")


def effect(M: dict) -> str:
    C, V = M["compare"], M["val"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.0))
    value = {"start": lambda g, c: V["start"][c][S.START]["rate"], "dip": lambda g, c: F.matrix(V, g, c, S.DIP).mean(),
             "A": lambda g, c: C["A"][g][c], "end": lambda g, c: V[g][c][S.END]["rate"]}
    lab = ("起點", "續訓後\n（P1、P2 平均）", "段內 5 點\n平均", "段末")
    for i, (k, f) in enumerate(value.items()):
        for g in ("v3", "v1"):
            for j, c in enumerate(S.CHAINS):
                if c in V.get(g, {}) and not (k == "start" and g == "v1"):
                    ax[0].plot(i + 0.16 * (j - 1) + {"v1": -0.04, "v3": 0.04}[g] * (k != "start"), f(g, c), "os^"[j], ms=8, mew=1.8,
                               color=INK if k == "start" else COL[g], mfc="none" if g == "v1" else None)
    ax[0].set_xticks(range(4), lab)
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel("驗證集成功率")
    ax[0].set_title("○□△＝place_s0／s1／s2；黑＝起點、藍實心＝v3、橘空心＝v1", fontsize=10)
    rows = []
    for g in ("v3", "v1"):
        D = C["dip"].get(g)
        if D:
            rows += [(f"續訓後 − 起點：{g} {c}", e, COL[g]) for c, e in D["per_chain"].items()]
            if len(D["per_chain"]) > 1:
                rows.append((f"續訓後 − 起點：{g} 合併", D["pooled"], COL[g]))
    if "segment" in C:
        rows += [(f"段內平均 v3 − v1：{c}", e, INK) for c, e in C["segment"]["per_chain"].items()]
        if len(C["chains_both"]) > 1:
            rows.append(("段內平均 v3 − v1：合併", C["segment"]["pooled"], INK))
        for name, k in (("P2（8× 位置）v3 − v1", "at_8x"), ("段末 v3 − v1", "end")):
            rows.append((f"{name}：{'合併' if len(C['chains_both']) > 1 else C['chains_both'][0]}", C[k]["pooled"], INK))
    for y, (_, e, col) in enumerate(rows):
        ax[1].errorbar(e["diff"], -y, xerr=[[e["diff"] - e["lo"]], [e["hi"] - e["diff"]]], fmt="o", ms=7, color=col, capsize=3, lw=1.8)
    ax[1].axvline(0, color=INK, lw=0.8)
    ax[1].set_yticks([-y for y in range(len(rows))], [r[0] for r in rows], fontsize=9)
    ax[1].set_xlabel("成功率差（95 % 區間）")
    for a in ax:
        M8.style(a)
    ax[1].grid(alpha=0.25, axis="x")
    fig.tight_layout()
    return M8.save(fig, M, "effect")


def anim(M: dict) -> dict:
    end = {c: [M["val"][g][c][S.END] for g in ("v1", "v3")] for c in M8.new_chains(M)}
    chain = max(end, key=lambda c: abs(end[c][1]["rate"] - end[c][0]["rate"]))
    succ, rates = ([e[k] for e in end[chain]] for k in ("succ", "rate"))
    names = ["v1 (buffer cleared)", "v3 (40k carried over)"]
    seeds = PA.pick(*succ, S.VAL_SEEDS)
    eps = PA.episodes("place", [S.actor_state(f"{g}_{S.END}", chain) for g in ("v1", "v3")], seeds, succ, S.VAL_SEEDS[0])
    n = PA.write_media(M["tag"], chain, names, rates, seeds, eps)
    return {"chain": chain, "names": names, "rates": rates, "seeds": seeds, "frames": n, "episodes": PA.episode_rows(names, eps)}


if __name__ == "__main__":
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else S.TAG
    p = S.DATA / f"{tag}.json"
    M = json.loads(p.read_text())
    M["figures"] = [curves(M), effect(M)]
    if "--plots" not in sys.argv:
        M["anim"] = anim(M)
        print(json.dumps(M["anim"], indent=1, ensure_ascii=False))
    p.write_text(json.dumps(M, indent=1, ensure_ascii=False))
