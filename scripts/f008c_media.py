"""F008c 圖與動畫（資料：scripts/f008c_segment.py 的 JSON）。

圖 1 各鏈的學習曲線（評估集 50 回合）與段內驗證集成功率（200 情境，Wilson 95 %）；圖 2 段內平均與續訓後下降。
動畫：兩組都有的鏈（併入先前執行時，只取本次新增對照的鏈，避免重複同一段動畫）中段末差距最大者，966 000 步的 v1（左）與 v3（右），同一批驗證情境中第一個「左敗右成」與第一個「左成右敗」。

F008C_CACHE=<暫存目錄> PYTHONPATH=.:scripts python3 scripts/f008c_media.py [--tag <TAG>] [--plots]
"""

from __future__ import annotations

import json
import sys

import f008c_segment as F
import matplotlib.pyplot as plt
import numpy as np
import t602_pair_anim as PA

COL = {"v1": "#eb6834", "v3": "#2a78d6"}
INK, MUTED = "#191919", "#777777"
NAME = {"v1": "v1（清空緩衝）", "v3": "v3（接回最近 40 000 筆）"}
MK = {"v1": "o", "v3": "s"}


def style(a) -> None:
    a.grid(alpha=0.25, axis="y")
    a.spines[["top", "right"]].set_visible(False)


def curves(M: dict) -> str:
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.0), sharey=True)
    for a, c in zip(ax, F.CHAINS, strict=True):
        L = json.loads(F.git_file(F.REF, f"models/t602/{c}_log.json"))["curve"]
        pre = [(e["timesteps"] / 1e3, e["success_rate"]) for e in L if 740_000 <= e["timesteps"] <= F.T0]
        a.plot(*zip(*pre, strict=True), color=MUTED, lw=1.2, label="上一段（v1，兩組共同起點）")
        s = M["val"]["start"][c][str(F.T0)]
        a.axhline(s["rate"], color=INK, ls=":", lw=1.2, label="起點的驗證集成功率")
        a.axvline(F.T0 / 1e3, color=MUTED, lw=0.8)
        for g in ("v1", "v3"):
            if c not in M["val"].get(g, {}):
                continue
            cv = M["train"][g][c]["curve"]
            a.plot([p["timesteps"] / 1e3 for p in cv], [p["success_rate"] for p in cv], color=COL[g], lw=1.0, alpha=0.45,
                   label=f"{NAME[g]}，評估集 50 回合")
            t = [*F.POINTS, F.T1]
            e = [M["val"][g][c][str(x)] for x in t]
            y = np.array([x["rate"] for x in e])
            w = np.array([x["wilson"] for x in e])
            dx = {"v1": -1.2, "v3": 1.2}[g]
            a.errorbar(np.array(t) / 1e3 + dx, y, yerr=[y - w[:, 0], w[:, 1] - y], color=COL[g], marker=MK[g], ms=7, lw=2,
                       capsize=2.5, elinewidth=1, label=f"{NAME[g]}，驗證集 200 情境")
        a.set_title(c + ("" if c in M["val"].get("v1", {}) else "（v1 同一段由 T602 第七輪提供）"), fontsize=10)
        a.set_xlabel("訓練步數（千步）")
        style(a)
    ax[0].set_ylabel("成功率")
    ax[0].set_ylim(0, 1)
    h, lab = max((a.get_legend_handles_labels() for a in ax), key=lambda x: len(x[1]))
    fig.legend(h, lab, ncol=3, loc="lower center", fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return save(fig, M, "curves")


def effect(M: dict) -> str:
    C = M["compare"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    rows = [("start", "起點"), ("dip", "840–860k\n平均"), ("A", "段內 7 點\n平均"), ("end", "段末\n966k")]
    for i, (k, _) in enumerate(rows):
        for g in ("v1", "v3"):
            for j, c in enumerate(F.CHAINS):
                if c not in M["val"].get(g, {}):
                    continue
                y = {"start": lambda: M["val"]["start"][c][str(F.T0)]["rate"], "dip": lambda: F.matrix(M["val"], g, c, F.DIP).mean(),
                     "A": lambda: C["A"][g][c], "end": lambda: M["val"][g][c][str(F.T1)]["rate"]}[k]()
                if k == "start" and g == "v1":
                    continue
                ax[0].plot(i + (0.12 * (j - 1)) + {"v1": -0.02, "v3": 0.02}[g], y, "os^"[j], ms=8,
                           color=INK if k == "start" else COL[g], mfc="none" if g == "v1" else None, mew=1.8)
    ax[0].set_xticks(range(4), [r[1] for r in rows])
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel("驗證集成功率")
    ax[0].set_title("○□△＝rand_s0／s1／s2；黑＝起點、藍實心＝v3、橘空心＝v1", fontsize=10)
    y, lab = 0, []
    for name, key in (("續訓後變化（840–860k − 起點）", "dip"), ("段內平均 v3 − v1", "segment")):
        items = []
        if key == "dip":
            for g in ("v3", "v1"):
                D = C["dip"].get(g)
                if D:
                    items += [(f"{g} {c}", e, COL[g]) for c, e in D["per_chain"].items()]
                    if len(D["per_chain"]) > 1:
                        items.append((f"{g} 合併", D["pooled"], COL[g]))
        elif "segment" in C:
            items = [(c, e, INK) for c, e in C["segment"]["per_chain"].items()]
            if len(items) > 1:
                items.append(("合併", C["segment"]["pooled"], INK))
        for n, e, col in items:
            ax[1].errorbar(e["diff"], y, xerr=[[e["diff"] - e["lo"]], [e["hi"] - e["diff"]]], fmt="o", ms=7, color=col, capsize=3, lw=1.8)
            lab.append((y, f"{name.split('（')[0]}：{n}"))
            y -= 1
        y -= 0.6
    ax[1].axvline(0, color=INK, lw=0.8)
    ax[1].set_yticks([v for v, _ in lab], [t for _, t in lab], fontsize=9)
    ax[1].set_xlabel("成功率差（95 % 區間，以情境為群集）")
    for a in ax:
        style(a)
    ax[1].grid(alpha=0.25, axis="x")
    fig.tight_layout()
    return save(fig, M, "effect")


def save(fig, M: dict, kind: str) -> str:
    name = f"{M['tag']}_{kind}.png"
    fig.savefig(PA.MEDIA / name, dpi=100)
    plt.close(fig)
    return name


def new_chains(M: dict) -> list[str]:
    """本次才齊全的鏈：--merge 時排除先前 JSON 已有對照（已做過動畫）的鏈。"""
    both = M["compare"]["chains_both"]
    if not M.get("merged"):
        return both
    old = json.loads((F.DATA / f"{M['merged']['tag']}.json").read_text())["compare"]["chains_both"]
    return [c for c in both if c not in old] or both


def anim(M: dict) -> dict:
    end = {c: [M["val"][g][c][str(F.T1)] for g in ("v1", "v3")] for c in new_chains(M)}
    chain = max(end, key=lambda c: abs(end[c][1]["rate"] - end[c][0]["rate"]))
    succ, rates = ([e[k] for e in end[chain]] for k in ("succ", "rate"))
    names = ["v1 (buffer cleared)", "v3 (40k carried over)"]
    seeds = PA.pick(*succ, F.VAL_SEEDS)
    eps = PA.episodes("randplace", [F.actor_state(f"{g}_{F.T1}", chain) for g in ("v1", "v3")], seeds, succ, F.VAL_SEEDS[0])
    n = PA.write_media(M["tag"], chain, names, rates, seeds, eps)
    return {"chain": chain, "names": names, "rates": rates, "seeds": seeds, "frames": n, "episodes": PA.episode_rows(names, eps)}


if __name__ == "__main__":
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else F.TAG
    p = F.DATA / f"{tag}.json"
    M = json.loads(p.read_text())
    M["figures"] = [curves(M), effect(M)]
    if "--plots" not in sys.argv:
        M["anim"] = anim(M)
        print(json.dumps(M["anim"], indent=1, ensure_ascii=False))
    p.write_text(json.dumps(M, indent=1, ensure_ascii=False))
