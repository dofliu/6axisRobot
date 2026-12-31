"""F011c 圖表與動畫（讀 docs/test-reports/data/<TAG>.json）。

圖 1 `_curve.png`：驗證集成功率——直接移植、續訓後各時間點、後段平均，與同一 checkpoint 在舊環境的成功率（F009b）。
圖 2 `_eval.png`：T207 的 200 測試情境——成功率與有效產能比（直接移植、續訓後段末、段內最佳）。
動畫：左＝直接移植、右＝續訓後段末（成功率變化絕對值最大的鏈）；情境＝第一個「左敗右成」與第一個「左成右敗」。

PYTHONPATH=.:scripts python3 scripts/f011c_media.py [--plots]
"""

from __future__ import annotations

import json
import sys

import f011c_segment as S
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
MEDIA = S.F.ROOT / "docs" / "media"
OLD, NEW, BAND, INK = "#8a929c", "#2a78d6", "#c9ced6", "#22262b"


def style(a, axis="both"):
    a.grid(alpha=0.25, axis=axis)
    a.spines[["top", "right"]].set_visible(False)


def old_env_val() -> dict:
    """同一批 checkpoint 在舊環境的驗證集成功率（F009b 的 v1 段末）。"""
    v = json.loads((S.DATA / "2026-12-28_F009b.json").read_text())["val"]["v1"]
    return {s: v[f"place_s{s}"]["end"]["rate"] for s in S.SEEDS}


def curve(M):
    C, old = M["compare"], old_env_val()
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True, constrained_layout=True)
    for s, a in zip(S.SEEDS, ax, strict=True):
        k = str(s)
        x = [0] + [(S.AT[s][p] - S.T0[s]) / 1e3 for p in S.POINTS]
        y = [C["start"][k]] + [C["points"][p][k] for p in S.POINTS]
        a.axvspan(x[3] - 5, x[-1] + 3, color=BAND, alpha=0.3, lw=0)
        a.axhline(old[s], color=INK, lw=1, ls=":", label="舊環境（不檢查超速）")
        a.axhline(y[0], color=OLD, lw=1.5, ls="--", label="直接移植")
        a.plot(x, y, color=NEW, lw=2, marker="o", ms=7, label="續訓")
        a.set_title(f"種子 {s}：直接移植 {y[0]:.3f} → 後段平均 {C['late']['mean'][k]:.3f}", fontsize=11)
        a.set_xlabel(f"接續訓練步數 [千步]（起點 {S.T0[s] // 1000}k）")
        a.set_ylim(0, 1.02)
        style(a)
    ax[0].set_ylabel("成功率（驗證集 200 情境）")
    ax[0].legend(frameon=False, loc="lower right", fontsize=9)
    fig.savefig(MEDIA / f"{S.TAG}_curve.png", dpi=120)


def bars(M):
    G, R = M["groups"], M["ratio"]
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.4), constrained_layout=True)
    x = np.arange(4)
    for d, run, c, lb in ((-0.27, "start", OLD, "直接移植"), (0.0, "end", NEW, "續訓後，段末"), (0.27, "best", "#1b7f5c", "續訓後，段內最佳")):
        g = [G[f"test/{run}_s{s}"]["success"] for s in S.SEEDS]
        y = [e["rate"] for e in g]
        ax[0].bar(x[:3] + d, y, 0.25, color=c, label=lb)
        ax[0].errorbar(x[:3] + d, y, yerr=[[e["rate"] - e["lo"] for e in g], [e["hi"] - e["rate"] for e in g]], fmt="none", ecolor=INK, lw=1)
        ax[0].bar(3 + d, np.mean(y), 0.25, color=c)
        r = R[run]["rate_strict"]
        z = [r["per"][f"{run}_s{s}"] for s in S.SEEDS]
        ax[1].bar(x + d, [*z, r["ratio"]], 0.25, color=c, label=lb)
        ax[1].errorbar([3 + d], [r["ratio"]], yerr=[[r["ratio"] - r["lo"]], [r["hi"] - r["ratio"]]], fmt="none", ecolor=INK, lw=1)
        for i, v in enumerate([*y, np.mean(y)]):
            ax[0].text(i + d, 0.03, f"{v:.3f}", ha="center", color="white", fontsize=8)
        for i, v in enumerate([*z, r["ratio"]]):
            ax[1].text(i + d, 0.04, f"{v:.2f}", ha="center", color="white", fontsize=8.5)
    ax[1].axhline(1, color=INK, lw=1, ls="--")
    ax[1].text(-0.45, 1.03, "腳本", fontsize=9)
    ax[0].set_ylabel("成功率（200 測試情境）")
    ax[1].set_ylabel("有效產能／腳本")
    for a in ax:
        a.set_xticks(x, ["種子 0", "種子 1", "種子 2", "平均"])
        style(a, "y")
    ax[0].set_ylim(0, 1.12)
    ax[0].legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
    fig.savefig(MEDIA / f"{S.TAG}_eval.png", dpi=120)


def anim(M) -> dict:
    import t602_pair_anim as PA

    from sixaxis import budget as B
    from sixaxis.rlplace import run_place_episode

    rate = lambda run, s: M["groups"][f"test/{run}_s{s}"]["success"]["rate"]  # noqa: E731
    s = max(S.SEEDS, key=lambda i: abs(rate("end", i) - rate("start", i)))
    rows = [M["rows"][f"test/{run}_s{s}"] for run in ("start", "end")]
    seeds = PA.pick(*["".join(str(int(r["success"])) for r in x) for x in rows], S.SETS["test"]) or [S.SETS["test"][0]]
    eps = {}
    for sd in seeds:
        for j, run in enumerate(("start", "end")):
            env = B.make_env("place", {**S.DT.TRAIN_KW, "render_mode": "rgb_array", "render_size": (PA.W, PA.H)})
            pol, grab = S.policy(env, run, s), []

            def render(env=env, grab=grab):
                a = env.pbr.render(target=(0.45, 0.0, 0.25), distance=1.4, yaw=60, pitch=-30, size=(PA.W, PA.H), supersample=1)
                b = env.pbr.render(target=(0.475, 0.0, 0.1), distance=0.9, yaw=90, pitch=-80, size=(PA.W, PA.H), supersample=1)
                grab.append(np.concatenate([a, b], axis=0))

            env.render = render
            e = run_place_episode(env, pol, sd, record=True, frames=True, frame_every=2)
            env.close()
            if e["success"] != next(r for r in rows[j] if r["seed"] == sd)["success"]:
                raise RuntimeError(f"重播與評估不同：{run} {sd}")
            eps[sd, j] = (e, grab)
    names = ["transferred", "fine-tuned"]
    n = PA.write_media(S.TAG, f"place_s{s}", names, [rate("start", s), rate("end", s)], seeds, eps)
    return {"seed_model": s, "scenarios": seeds, "frames": n, "episodes": PA.episode_rows(names, eps)}


if __name__ == "__main__":
    p = S.DATA / f"{S.TAG}.json"
    M = json.loads(p.read_text())
    curve(M)
    bars(M)
    M["old_env_val"] = old_env_val()
    M["old_dip"] = json.loads((S.DATA / "2026-12-28_F009b.json").read_text())["compare"]["dip"]["v1"]["pooled"]["diff"]
    if "--plots" not in sys.argv:
        M["anim"] = anim(M)
        print(json.dumps(M["anim"], ensure_ascii=False))
    p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
