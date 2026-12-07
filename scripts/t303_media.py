"""T303 圖與動畫：關節角／速度／力矩／設定點夾限曲線，以及腳本 vs 最佳 DR 模型在三種失配下的多視角動畫。

PYTHONPATH=. python3 scripts/t303_media.py   # 寫 docs/test-reports/data/2026-12-07_T303_media.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import mismatch as X  # noqa: E402
from sixaxis import robust as R  # noqa: E402
from sixaxis.rlplace import run_place_episode  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG = "2026-12-07_T303"
CASES = [("nominal", {}), ("s = 5 (heavy plant)", {"link_scale": 5.0}),
         ("s = 2, wn = 8 (q_ref clip)", {"link_scale": 2.0, "wn": 8.0}), ("delay 150 ms", {"delay": 0.15})]


def _run(name, factors, seed, frames=False, size=(320, 240)):
    env, pol = R.make_env("randplace", name)
    if frames:
        env.render_mode, env.render_size = "rgb_array", size
    cond = X.Condition(env, factors)
    e_ref = []
    orig = env.step

    def step(a):
        q0, _ = env.pbr.get_state()
        out = orig(a)
        e_ref.append(np.abs(env.q_ref - q0))
        return out

    env.step = step
    try:
        r = run_place_episode(env, cond.wrap_policy(pol), seed, record=not frames, frames=frames, frame_every=2)
    finally:
        env.step = orig
        cond.close()
        env.close()
    r["e_ref"] = np.asarray(e_ref)
    return r


def joint_curves(seed):
    fig, ax = plt.subplots(5, 4, figsize=(19, 13), sharex=True)
    out = {}
    for j, (lab, f) in enumerate(CASES):
        r = _run("scripted", f, seed)
        L = r["log"]
        t = np.asarray(L["t"])
        ax[0, j].plot(t, L["q"])
        ax[1, j].plot(t, L["qd"])
        ax[2, j].plot(t, np.asarray(L["tau"]) / np.array([150, 150, 150, 28, 28, 28]))
        ax[3, j].plot(t, r["e_ref"][: len(t)])
        ax[3, j].axhline(0.3, color="r", ls="--", lw=0.8)
        ax[4, j].plot(t, 1e3 * np.asarray(L["e_goal"]), color="k")
        ax[0, j].set_title(f"scripted FSM | {lab} | success={r['success']}", fontsize=9)
        out[lab] = {"success": r["success"], "t_success": r["t_success"],
                    "e_ref_max": float(r["e_ref"].max()), "clip_steps": int(np.sum(r["e_ref"].max(1) >= 0.3 - 1e-9))}
        for i, yl in enumerate(("q [rad]", "q̇ [rad/s]", "τ/τ_max", "|q_ref − q(step start)| [rad]\n(red: e_max)",
                                "|p_obj − goal| [mm]")):
            ax[i, j].grid(alpha=0.3)
            if j == 0:
                ax[i, j].set_ylabel(yl, fontsize=9)
        ax[4, j].set_xlabel("t [s]")
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=85)
    plt.close(fig)
    return out


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 16], fill=(20, 24, 30))
    d.text((5, 2), text, fill=(240, 240, 240))
    return np.asarray(im)


def anim(seed, best):
    cols = []
    for lab, f in CASES[1:]:
        rows = []
        for n in ("scripted", best):
            r = _run(n, f, seed, frames=True)
            tag = "success" if r["success"] else ("COLLISION" if r["collision"] else "fail")
            who = "TRAD FSM" if n == "scripted" else "RL(DR) " + n.replace("sac_rand_", "")
            rows.append([label(fr, f"{lab} | {who} | t={2 * k * 0.05:.1f}s | {tag}")
                         for k, fr in enumerate(r["frames"])])
        cols.append(rows)
    n = max(len(c) for col_ in cols for c in col_)

    def at(c, k):
        return c[min(k, len(c) - 1)]

    frames = [np.concatenate([np.concatenate([at(c[0], k), at(c[1], k)], axis=0) for c in cols], axis=1)
              for k in range(n)]
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, quality=7)
    small = [np.asarray(Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2))) for f in frames[::2]]
    imageio.mimsave(MEDIA / f"{TAG}.gif", small, duration=0.2, loop=0)
    for nm, idx in (("key1", 0), ("key2", len(frames) // 2), ("key3", len(frames) - 1)):
        imageio.imwrite(MEDIA / f"{TAG}_{nm}.png", frames[idx])
    return {"frames": len(frames), "seed": seed, "best": best}


def main():
    # 情境：標稱下腳本與最佳 DR 模型皆成功的第一個種子（取自 T207b 標稱結果；T303 以前 50 情境重跑驗證逐回合一致）
    best = (ROOT / "models" / "T205_best.txt").read_text().split()[0]
    res = json.loads((DATA / "2026-12-03_T207b.json").read_text(encoding="utf-8"))["results"]["randplace"]
    A = {r["seed"]: r["success"] for r in res["scripted"]["nominal=0"]}
    B = {r["seed"]: r["success"] for r in res[best]["nominal=0"]}
    seed = next(s for s in sorted(A) if A[s] and B[s])
    out = {"joint_curves": joint_curves(seed), "anim": anim(seed, best)}
    (DATA / f"{TAG}_media.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
