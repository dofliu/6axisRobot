"""F008a 報告資料與媒體：驗證集 200 情境評估、容量估計、圖與動畫（試驗本體見 scripts/f008_probe.py）。

--eval：續訓 +20 000 步的 actor 在驗證集 7000–7199（200 情境，與 T207 測試情境 1000–1199、學習曲線評估集 5000–5049 皆不重疊
        ——這是選協定，不應動用測試情境）逐回合評估，同情境配對（McNemar、Agresti–Min 配對差區間）；
        另含起點（690 000 步的 checkpoint）與腳本基準。
--media：曲線圖、容量圖、v1 vs 重新收集的多視角動畫與關節曲線。
無參數：由快取與 JSON 重算彙總（不重跑）。

F008_CACHE=<probe 的暫存目錄> PYTHONPATH=.:scripts python3 scripts/f008_report.py --eval --media
"""

from __future__ import annotations

import io
import json
import os
import sys
from multiprocessing import get_context

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from f008_probe import CACHE, OUT, REF, ROOT, TAG  # noqa: E402
from qa_t9_boundary import CHAINS, git_file  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
MEDIA = ROOT / "docs" / "media"
VAL_SEEDS = list(range(7000, 7200))
RUNS = ("v1_s550", "refill40k_s550", "refill40k_s500")
PAIRS = (("v1_s550", "refill40k_s550"), ("start", "v1_s550"), ("start", "refill40k_s550"), ("start", "refill40k_s500"))
CHUNK = 50
KEEP = ("seed", "success", "collision", "t_cycle", "acc_mm")


def actor_state(chain: str, run: str) -> dict:
    import torch

    if run == "start":
        return torch.load(io.BytesIO(git_file(REF, f"models/t602/{chain}_ckpt.pt")), weights_only=True)["actor"]
    return torch.load(CACHE / f"{chain}_{run}_20000.pt", weights_only=True)


def eval_job(args) -> tuple:
    chain, run, i = args
    out = CACHE / f"val_{chain}_{run}_{i}.json"
    if not out.exists():
        import torch

        from sixaxis import budget as B

        torch.set_num_threads(1)
        seeds = VAL_SEEDS[i:i + CHUNK]
        if run == "scripted":
            from sixaxis.compare import make, run_compare_episode

            env, pol = make("randplace", "scripted")
            rows = [run_compare_episode(env=env, policy=pol, seed=s, task="randplace") for s in seeds]
            env.close()
        else:
            rows = B.eval_actor(actor_state(chain, run), "randplace", seeds)
        out.write_text(json.dumps([{k: r[k] for k in KEEP} for r in rows]))
    return chain, run, json.loads(out.read_text())


def evaluate(n: int = 4) -> dict:
    from sixaxis.compare import mcnemar_exact
    from sixaxis.stats import paired_diff_ci, seed_summary, wilson

    jobs = [(c, r, i) for c in CHAINS for r in ("start", *RUNS) for i in range(0, 200, CHUNK)]
    jobs += [("-", "scripted", i) for i in range(0, 200, CHUNK)]
    rows: dict = {}
    with get_context("spawn").Pool(n) as pool:
        for c, r, x in pool.imap_unordered(eval_job, jobs, chunksize=1):
            rows.setdefault((c, r), []).extend(x)
    S, out = {}, {"seeds": [VAL_SEEDS[0], VAL_SEEDS[-1]], "rates": {}, "pairs": {}}
    for (c, r), x in rows.items():
        x.sort(key=lambda e: e["seed"])
        assert [e["seed"] for e in x] == VAL_SEEDS
        S[c, r] = [bool(e["success"]) for e in x]
        k = sum(S[c, r])
        out["rates"].setdefault(c, {})[r] = {"k": k, "rate": k / 200, "wilson": wilson(k, 200),
                                             "succ": "".join("01"[s] for s in S[c, r])}
    for a, b in PAIRS:
        per = {}
        for c in CHAINS:
            m = mcnemar_exact(S[c, a], S[c, b])
            per[c] = {**m, **paired_diff_ci(m["n10"], m["n01"], 200)}
        A, B_ = (sum((S[c, r] for c in CHAINS), []) for r in (a, b))
        m = mcnemar_exact(A, B_)
        out["pairs"][f"{a}->{b}"] = {"per_chain": per, "pooled": {**m, **paired_diff_ci(m["n10"], m["n01"], 600)},
                                     "seed_diff": seed_summary([per[c]["diff"] for c in CHAINS])}
    out["means"] = {r: seed_summary([out["rates"][c][r]["rate"] for c in CHAINS]) for r in ("start", *RUNS)}
    return out


def storage(M: dict) -> dict:
    """容量估計：每筆轉移的壓縮後位元組（實際訓練資料＝續訓段的線上轉移；QA 實測為 float16＋zlib）。"""
    from sixaxis.budget import CHAINS as ALL
    from sixaxis.budget import status

    runs = [r for c in M["chains"].values() for k, r in c["runs"].items() if not k.endswith("_check")]
    on = [r["pack_online"]["bytes"] / r["pack_online"]["n"] for r in runs]
    rf = [r["pack_refill"]["bytes"] / r["pack_refill"]["n"] for r in runs if r["pack_refill"]]
    rem = {t: sum(status(c)["remaining"] for c in ALL if c.task == t) for t in ("randplace", "place")}
    b40 = float(np.mean(on)) * 40_000
    warm = [r["refill"] for r in runs if r["refill"]]
    ms = 1e3 * sum(w["wall_s"] for w in warm) / sum(w["transitions"] for w in warm)
    step = [1e3 * r["learn_s"] / r["n_steps"] for r in runs]
    return {"bytes_per_transition_online": [float(min(on)), float(np.mean(on)), float(max(on))],
            "bytes_per_transition_refill": [float(min(rf)), float(np.mean(rf)), float(max(rf))],
            "tail40k_MB": b40 / 1e6, "qa_zlib_40k_MB": 2.38, "remaining_segments": rem,
            "tail_total_MB": {"rand_only": b40 * rem["randplace"] / 1e6, "all": b40 * sum(rem.values()) / 1e6},
            "refill_ms_per_env_step": ms, "refill40k_s": 40 * ms, "learn_ms_per_step": float(np.mean(step)),
            "refill40k_wall_frac": 40_000 * ms / (138_000 * float(np.mean(step))),
            "refill40k_env_frac": 40_000 / 138_000,
            "refill_success": [float(min(w["success_rate"] for w in warm)), float(max(w["success_rate"] for w in warm))]}


COL = {"v1": "#c0392b", "refill40k": "#2471a3", "buf40k": "#b9770e", "reset_buf": "#7f8c8d"}
NAME = {"v1": "v1 清空緩衝", "refill40k": "重新收集 40k（v3r）",
        "buf40k": "存檔 40k（v3，QA）", "reset_buf": "保留全部緩衝（QA）"}


def plots(M: dict) -> list[str]:
    figs = []
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for a, (c, r) in zip(ax, M["chains"].items(), strict=True):
        a.axhline(r["before_mean"], color="k", ls=":", lw=1.2, label="續訓前（最後 2 次平均）")
        series = [("v1", "-", r["qa"]["v1_curve"], "σ"), ("buf40k", "-", r["qa"]["curves"]["buf40k"], "σ"),
                  ("reset_buf", "-", r["qa"]["curves"]["reset_buf"], "σ"),
                  ("refill40k", "-", r["runs"]["refill40k_s500"]["curve"], "σ"),
                  ("v1", "--", r["runs"]["v1_s550"]["curve"], "σ'"),
                  ("refill40k", "--", r["runs"]["refill40k_s550"]["curve"], "σ'")]
        for k, ls, cv, s in series:
            a.plot([p["dt"] / 1e3 for p in cv], [p["success_rate"] for p in cv], ls, marker="o", ms=3.5, color=COL[k],
                   lw=1.0 if k in ("buf40k", "reset_buf") else 1.8, label=f"{NAME[k]}，{s}")
        a.set_title(c)
        a.set_xlabel("續訓步數（千步，自 690 000 步起）")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("評估集成功率（50 回合）")
    ax[0].set_ylim(0, 1)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="lower center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(MEDIA / f"{TAG}_curves.png", dpi=100)
    plt.close(fig)
    figs.append(f"{TAG}_curves.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), width_ratios=(1.5, 1))
    keys = [("v1_s500", "v1", "v1\nσ"), ("v1_s550", "v1", "v1\nσ'"), ("buf40k", "buf40k", "存檔40k\nσ（QA）"),
            ("refill40k_s500", "refill40k", "收集40k\nσ"), ("refill40k_s550", "refill40k", "收集40k\nσ'"),
            ("reset_buf", "reset_buf", "全緩衝\nσ（QA）")]
    for i, (k, col, _) in enumerate(keys):
        y = [c["D"].get(k, c["qa"].get(k)) for c in M["chains"].values()]
        ax[0].bar(i, np.mean(y), color=COL[col], alpha=0.45)
        for v, mk in zip(y, "os^", strict=True):
            ax[0].plot(i, v, mk, color=COL[col], ms=6, mec="k", mew=0.4)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xticks(range(len(keys)), [k[2] for k in keys], fontsize=8.5)
    ax[0].set_ylabel("D：續訓後 6 次評估平均 − 續訓前")
    ax[0].set_title("續訓後的成功率變化（長條＝3 鏈平均；○□△＝rand_s0／s1／s2）", fontsize=10)
    ax[0].grid(alpha=0.3, axis="y")
    if "val" in M:
        for i, r in enumerate(("start", *RUNS)):
            for j, c in enumerate(CHAINS):
                e = M["val"]["rates"][c][r]
                x = i + 0.22 * (j - 1)
                ax[1].errorbar(x, e["rate"], yerr=[[e["rate"] - e["wilson"][0]], [e["wilson"][1] - e["rate"]]],
                               fmt="os^"[j], color=COL.get(r.rsplit("_", 1)[0], "k"), ms=5, capsize=2.5, lw=1)
        ax[1].set_xticks(range(4), ["續訓前", "v1\nσ'", "收集40k\nσ'", "收集40k\nσ"], fontsize=8.5)
        ax[1].set_title("+20 000 步：驗證集 200 情境成功率（Wilson 95 %）", fontsize=10)
        ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_effect.png", dpi=100)
    plt.close(fig)
    figs.append(f"{TAG}_effect.png")
    return figs


def anim(M: dict, runs=("v1_s550", "refill40k_s550"), names=("v1: buffer cleared", "v3r: 40k refill"),
         titles=("v1 清空緩衝", "重新收集 40k"), tag: str = TAG) -> dict:
    """同一驗證情境、同一條鏈的 v1（左）與重新收集（右，預設 40k）續訓 +20 000 步的策略。情境選法：鏈＝兩者差最大者；
    情境＝第一個「v1 敗、收集成」與第一個「v1 成、收集敗」（後者沒有則省略）——兩種不一致各一個，不代表比例
    （比例見字幕的 200 情境成功率）。"""
    import imageio.v2 as imageio
    from PIL import Image
    from t201_report import label

    from sixaxis import budget as B
    from sixaxis.rlplace import run_place_episode
    from sixaxis.rltrain import SB3Policy

    R = M["val"]["rates"]
    chain = max(CHAINS, key=lambda c: R[c][runs[1]]["k"] - R[c][runs[0]]["k"])
    sa, sb = (R[chain][r]["succ"] for r in runs)
    picks = [next((i for i in range(200) if sa[i] + sb[i] == pat), None) for pat in ("01", "10")]
    seeds = [VAL_SEEDS[i] for i in picks if i is not None]
    W, H = 320, 240
    eps, frames = {}, []
    for s in seeds:
        for r in runs:
            env = B.make_env("randplace", {"dr": True, "render_mode": "rgb_array", "render_size": (W, H)})
            model = B._new_model("randplace", env, 0, {}, buffer_size=1)[0]
            model.policy.actor.load_state_dict(actor_state(chain, r))
            grab = []

            def render(env=env, grab=grab):
                a = env.pbr.render(target=(0.45, 0.0, 0.25), distance=1.4, yaw=60, pitch=-30, size=(W, H), supersample=1)
                b = env.pbr.render(target=(0.475, 0.0, 0.1), distance=0.9, yaw=90, pitch=-80, size=(W, H), supersample=1)
                grab.append(np.concatenate([a, b], axis=0))
                return None

            env.render = render
            e = run_place_episode(env, SB3Policy(model), s, record=True, frames=True, frame_every=2)
            env.close()
            assert e["success"] == (R[chain][r]["succ"][s - VAL_SEEDS[0]] == "1")  # 與批次評估一致
            eps[s, r] = (e, grab)
        n = max(len(eps[s, r][1]) for r in runs)
        for i in range(n):
            col = []
            for r, name in zip(runs, names, strict=True):
                e, g = eps[s, r]
                f = g[min(i, len(g) - 1)]
                end = " | " + ("SUCCESS" if e["success"] else "FAIL") if i >= len(g) - 1 else ""
                col.append(label(f, f"{name} ({R[chain][r]['rate']:.3f} on 200) seed {s}{end}"))
            frames.append(np.concatenate(col, axis=1))
        frames += [frames[-1]] * 8
    imageio.mimsave(MEDIA / f"{tag}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((480, 360), Image.LANCZOS) for x in frames[::2]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{tag}.gif", save_all=True, append_images=pal[1:], duration=200, loop=0, optimize=True)
    n0 = len(eps[seeds[0], runs[0]][1])
    Image.fromarray(frames[min(n0, len(frames)) - 1]).save(MEDIA / f"{tag}_key.png", optimize=True)

    s = seeds[0]
    fig, ax = plt.subplots(4, 2, figsize=(12, 9), sharex=True, sharey="row")
    for j, r in enumerate(runs):
        L = eps[s, r][0]["log"]
        for i, y in enumerate((np.degrees(L["q"]), np.degrees(L["qd"]), L["tau"], 1e3 * L["e_goal"])):
            ax[i, j].plot(L["t"], y, lw=1.1, color="k" if i == 3 else None)
            ax[i, j].grid(alpha=0.3)
        ax[0, j].set_title(f"{chain} {titles[j]}，情境 {s}："
                           f"{'成功' if eps[s, r][0]['success'] else '失敗'}", fontsize=10)
        ax[3, j].set_xlabel("時間 [s]")
    for a, lab in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]", "關節力矩 [N·m]", "物件–目標距離 [mm]"), strict=True):
        a.set_ylabel(lab)
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], ncol=6, fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{tag}_joint_curves.png", dpi=90)
    plt.close(fig)
    return {"chain": chain, "runs": list(runs), "seeds": seeds, "frames": len(frames),
            "episodes": [{"seed": s, "run": r, "success": e["success"], "e_xy_mm": 1e3 * e["e_xy_final"], "steps": e["steps"],
                          "tau_ratio": e["tau_ratio"]} for (s, r), (e, _) in eps.items()]}


if __name__ == "__main__":
    M = json.loads(OUT.read_text())
    if "--eval" in sys.argv:
        M["val"] = evaluate()
    M["storage"] = storage(M)
    if "--media" in sys.argv:
        M["figures"] = plots(M)
        M["anim"] = anim(M)
    OUT.write_text(json.dumps(M, indent=1, ensure_ascii=False))
    if "val" in M:
        for c, r in M["val"]["rates"].items():
            print(c, {k: v["rate"] for k, v in r.items()})
        for k, v in M["val"]["pairs"].items():
            print(k, {q: round(v["pooled"][q], 4) for q in ("diff", "lo", "hi", "p")})
    print(json.dumps(M["storage"], indent=1), json.dumps(M.get("anim"), indent=1))
