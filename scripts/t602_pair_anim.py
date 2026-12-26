"""T602 段末對照動畫（第 6 輪起）：同一條鏈的最高預算點 last@B（左）與段末 checkpoint last@t（右），同一批 T207 測試情境。

選法（不代表比例，比例見字幕的 200 情境成功率）：任務＝段末評估中逐種子平均變化絕對值最大者（或以 --task 指定）；鏈＝該任務中
變化絕對值最大者；情境＝第一個「左敗、右成」與第一個「左成、右敗」（沒有則省略）。另輸出第一個情境的關節角／速度／力矩／物件誤差曲線。

PYTHONPATH=.:scripts python3 scripts/t602_pair_anim.py 2026-12-25_T602_r6 --task place
PYTHONPATH=.:scripts python3 scripts/t602_pair_anim.py 2026-12-27_T602_r8 --task place --mult 2
    # 預算點對照（第 8 輪起）：左＝前一個預算點、右＝mult×，兩者都是 last@B 快照（不會被覆寫）
（讀 t602_report.py 產生的 JSON 的 budget_eval.seg_end，並把動畫紀錄寫回 JSON 的 pair_anim）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sixaxis import budget as B  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
W, H = 320, 240


def pick(succ_a: str, succ_b: str, seeds: list[int]) -> list[int]:
    """第一個「a 敗 b 成」與第一個「a 成 b 敗」的情境種子（沒有則省略）。"""
    out = []
    for pat in ("01", "10"):
        i = next((i for i, (x, y) in enumerate(zip(succ_a, succ_b, strict=True)) if x + y == pat), None)
        if i is not None:
            out.append(seeds[i])
    return out


def choose(E: dict, task: str | None = None) -> tuple[dict, str]:
    """(段末評估組, 鏈)：未指定任務時取逐種子平均變化絕對值最大的組；鏈取該組中成功率差的絕對值最大者。"""
    gs = [g for g in E["seg_end"].values() if task in (None, g["task"])]
    g = max(gs, key=lambda g: abs(g["vs_prev"]["diff"]["mean"]))
    per = g["vs_prev"]["per_chain"]
    return g, max(per, key=lambda n: abs(per[n]["rate_now"] - per[n]["rate_prev"]))


def episodes(task: str, actors: list[dict], seeds: list[int], expect: list[str], seed0: int = B.TEST_SEEDS[0]) -> dict:
    """(情境, 0／1) → (回合紀錄, 兩視角畫面)；成敗須與 200 情境評估（情境種子自 seed0 起）相同。"""
    from sixaxis.rlplace import run_place_episode
    from sixaxis.rltrain import SB3Policy

    out = {}
    for s in seeds:
        for j, actor in enumerate(actors):
            env = B.make_env(task, {**B.TEST_ENV[task], "render_mode": "rgb_array", "render_size": (W, H)})
            model = B._new_model(task, env, 0, {}, buffer_size=1)[0]
            model.policy.actor.load_state_dict(actor)
            grab: list[np.ndarray] = []

            def render(env=env, grab=grab):
                a = env.pbr.render(target=(0.45, 0.0, 0.25), distance=1.4, yaw=60, pitch=-30, size=(W, H), supersample=1)
                b = env.pbr.render(target=(0.475, 0.0, 0.1), distance=0.9, yaw=90, pitch=-80, size=(W, H), supersample=1)
                grab.append(np.concatenate([a, b], axis=0))

            env.render = render
            e = run_place_episode(env, SB3Policy(model), s, record=True, frames=True, frame_every=2)
            env.close()
            if e["success"] != (expect[j][s - seed0] == "1"):
                raise RuntimeError(f"情境 {s} 的成敗與 200 情境評估不同")
            out[s, j] = (e, grab)
    return out


def choose_mult(E: dict, task: str, mult: int) -> str:
    """預算點對照的鏈：mult× 對前一個預算點的 last@B 成功率差絕對值最大者。"""
    per = E["tasks"][task]["points"][str(mult)]["vs_prev"]["last"]["per_chain"]
    return max(per, key=lambda n: abs(per[n]["rate_now"] - per[n]["rate_prev"]))


def main_mult(tag: str, task: str, mult: int) -> dict:
    """預算點 last@B 的對照：mult/2 × vs mult×（`vs_prev` 的同一批 200 情境）。"""
    import torch

    M = json.loads((DATA / f"{tag}.json").read_text())
    T = M["budget_eval"]["tasks"][task]["points"]
    chain = choose_mult(M["budget_eval"], task, mult)
    ms = [T[str(mult)]["vs_prev"]["prev_mult"], mult]
    pts = [T[str(m)]["chains"][chain]["last"] for m in ms]
    actors = [torch.load(B.snapshot_path(B.T602_DIR, chain, m, "last"), weights_only=True) for m in ms]
    succ, rates = [x["succ"] for x in pts], [x["success_rate"] for x in pts]
    names = [f"{m}x last@B ({x['timesteps'] / 1000:.0f}k steps)" for m, x in zip(ms, pts)]
    seeds = pick(*succ, B.TEST_SEEDS)
    eps = episodes(task, actors, seeds, succ)
    n = write_media(tag, chain, names, rates, seeds, eps)
    return {"task": task, "chain": chain, "t": pts[1]["timesteps"], "prev_mult": ms[0], "mult": mult, "names": names,
            "rates": rates, "seeds": seeds, "frames": n, "episodes": episode_rows(names, eps)}


def main(tag: str, task: str | None) -> dict:
    import torch

    M = json.loads((DATA / f"{tag}.json").read_text())
    g, chain = choose(M["budget_eval"], task)
    task, m, t = g["task"], g["prev_mult"], g["t"]
    b1 = M["protocol"][task]["B1"]
    prev = M["budget_eval"]["tasks"][task]["points"][str(m)]["chains"][chain]["last"]
    now = g["chains"][chain]
    ck = torch.load(B.T602_DIR / f"{chain}_ckpt.pt", weights_only=True)
    if int(ck["num_timesteps"]) != t:
        raise RuntimeError(f"{chain} 的 checkpoint 已被下一段覆寫（{ck['num_timesteps']} ≠ {t}），請由 git 歷史取回")
    actors = [torch.load(B.snapshot_path(B.T602_DIR, chain, m, "last"), weights_only=True), ck["actor"]]
    succ, rates = [prev["succ"], now["succ"]], [prev["success_rate"], now["success_rate"]]
    names = [f"{m}x last@B ({g['prev_t'] / 1000:.0f}k steps)", f"{t / b1:.2f}x last@t ({t / 1000:.0f}k steps)"]
    seeds = pick(*succ, B.TEST_SEEDS)
    eps = episodes(task, actors, seeds, succ)
    n = write_media(tag, chain, names, rates, seeds, eps)
    return {"task": task, "chain": chain, "t": t, "prev_mult": m, "names": names, "rates": rates, "seeds": seeds,
            "ckpt_sha256": now["ckpt_sha256"], "frames": n, "episodes": episode_rows(names, eps)}


def episode_rows(names: list[str], eps: dict) -> list[dict]:
    return [{"seed": s, "model": names[j], "success": e["success"], "e_xy_mm": 1e3 * e["e_xy_final"], "steps": e["steps"],
             "tau_ratio": e["tau_ratio"]} for (s, j), (e, _) in eps.items()]


def write_media(tag: str, chain: str, names: list[str], rates: list[float], seeds: list[int], eps: dict) -> int:
    """左右對照的 MP4／GIF／關鍵畫面與第一個情境的關節曲線；回傳畫面數。"""
    import imageio.v2 as imageio
    from PIL import Image
    from t201_report import label

    frames = []
    for s in seeds:
        for i in range(max(len(eps[s, j][1]) for j in (0, 1))):
            col = []
            for j in (0, 1):
                e, gr = eps[s, j]
                end = " | " + ("SUCCESS" if e["success"] else "FAIL") if i >= len(gr) - 1 else ""
                col.append(label(gr[min(i, len(gr) - 1)], f"{names[j]}: {rates[j]:.3f} on 200 | {s}{end}"))
            frames.append(np.concatenate(col, axis=1))
        frames += [frames[-1]] * 8
    imageio.mimsave(MEDIA / f"{tag}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((480, 360), Image.LANCZOS) for x in frames[::2]]
    pal = [x.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for x in gif]
    pal[0].save(MEDIA / f"{tag}.gif", save_all=True, append_images=pal[1:], duration=200, loop=0, optimize=True)
    n0 = max(len(eps[seeds[0], j][1]) for j in (0, 1))
    Image.fromarray(frames[n0 - 1]).save(MEDIA / f"{tag}_key.png", optimize=True)

    s = seeds[0]
    fig, ax = plt.subplots(4, 2, figsize=(12, 9), sharex=True, sharey="row")
    for j in (0, 1):
        L = eps[s, j][0]["log"]
        for i, y in enumerate((np.degrees(L["q"]), np.degrees(L["qd"]), L["tau"], 1e3 * L["e_goal"])):
            ax[i, j].plot(L["t"], y, lw=1.1, color="k" if i == 3 else None)
            ax[i, j].grid(alpha=0.3)
        ax[0, j].set_title(f"{chain} {names[j]}，情境 {s}：{'成功' if eps[s, j][0]['success'] else '失敗'}", fontsize=10)
        ax[3, j].set_xlabel("時間 [s]")
    for a, lab in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]", "關節力矩 [N·m]", "物件–目標距離 [mm]"), strict=True):
        a.set_ylabel(lab)
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], ncol=6, fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{tag}_joint_curves.png", dpi=90)
    plt.close(fig)
    return len(frames)


if __name__ == "__main__":
    tag = sys.argv[1]
    task = sys.argv[sys.argv.index("--task") + 1] if "--task" in sys.argv else None
    A = main_mult(tag, task, int(sys.argv[sys.argv.index("--mult") + 1])) if "--mult" in sys.argv else main(tag, task)
    p = DATA / f"{tag}.json"
    M = json.loads(p.read_text())
    M["pair_anim"] = A
    p.write_text(json.dumps(M, indent=1, ensure_ascii=False))
    print(json.dumps(A, indent=1, ensure_ascii=False))
