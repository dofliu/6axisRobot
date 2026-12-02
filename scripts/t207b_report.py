"""T207b：擾動與參數誤差穩健度——傳統規劃控制 vs RL，同一組 200 測試情境（種子 1000–1199）的單因子掃描。

任務與方法：
* place（T204，50 mm 方塊）：腳本 FSM vs T204 最佳模型 SAC＋示範 s1（計算量限制只用一個模型）；
* randplace（T205 標稱：70×45×50 mm 長方塊、yaw 隨機、dr=False）：腳本 FSM＋方位對齊 vs
  DR 訓練 s0–s2 與無 DR 訓練 s0–s2（各 3 種子 → 種子間平均 ± 標準差）。
因子（`sixaxis.robust.LEVELS`）：物件中途位移、物件位置觀測雜訊、負載質量、物件摩擦、伺服頻寬、控制延遲。

PYTHONPATH=. python3 scripts/t207b_report.py          # 評估（4 行程）＋圖＋動畫，寫 JSON
PYTHONPATH=. python3 scripts/t207b_report.py --plots  # 讀既有 JSON，只重做圖與動畫
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import robust as R  # noqa: E402
from sixaxis.stats import seed_summary, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG = "2026-12-03_T207b"
CHUNK = 50

METHODS = {
    "place": {"trad": ["scripted"], "rl": ["sac_place_demo_s1"]},  # T204 最佳模型（models/T204_best.txt）
    "randplace": {"trad": ["scripted"], "rl_dr": ["sac_rand_demo_s0", "sac_rand_demo_s1", "sac_rand_demo_s2"],
                  "rl_nodr": ["sac_rand_nodr_demo_s0", "sac_rand_nodr_demo_s1", "sac_rand_nodr_demo_s2"]},
}
GROUP_LAB = {"trad": "scripted FSM (traditional)", "rl": "RL SAC+demo", "rl_dr": "RL trained with DR",
             "rl_nodr": "RL trained without DR"}
GROUP_COL = {"trad": "#333333", "rl": "#c0392b", "rl_dr": "#1f6fb4", "rl_nodr": "#e8a33d"}
KEEP = ("seed", "success", "collision", "t_cycle", "acc_mm", "tau_max", "E_cycle", "steps", "pushed", "t_push")


def conditions():
    """(kind, level)：每個因子的所有水準；標稱只算一次（kind = 'nominal'）。"""
    out = [("nominal", 0.0)]
    for k, lv in R.LEVELS.items():
        out += [(k, float(x)) for x in lv[1:]]
    return out


def all_methods(task):
    return [n for g in METHODS[task].values() for n in g]


def group_of(task, n):
    return next(g for g, ns in METHODS[task].items() if n in ns)


def _job(args):
    task, name, kind, level, seeds = args
    import torch

    torch.set_num_threads(1)
    env, pol = R.make_env(task, name)
    k, lv = (kind, level) if kind != "nominal" else ("push", 0.0)
    pert = R.Perturbation(env, k, lv)
    out = []
    for s in seeds:
        r = R.run_robust_episode(task, env, pol, s, k, lv, pert)
        out.append({key: r.get(key) for key in KEEP})
    env.close()
    return task, name, kind, level, out


def evaluate():
    t0 = time.time()
    jobs = []
    for task in METHODS:
        for name in all_methods(task):
            for kind, level in conditions():
                for i in range(0, len(C.SEEDS), CHUNK):
                    jobs.append((task, name, kind, level, C.SEEDS[i:i + CHUNK]))
    res: dict = {}
    done = 0
    with Pool(4) as pool:
        for task, name, kind, level, out in pool.imap_unordered(_job, jobs, chunksize=1):
            key = f"{kind}={level:g}"
            res.setdefault(task, {}).setdefault(name, {}).setdefault(key, []).extend(out)
            done += 1
            if done % 20 == 0:
                print(f"{time.time() - t0:7.1f}s {done}/{len(jobs)}", flush=True)
    for task in res:
        for name in res[task]:
            for key in res[task][name]:
                res[task][name][key].sort(key=lambda r: r["seed"])
    M = {"tag": TAG, "seeds": [C.SEEDS[0], C.SEEDS[-1]], "levels": R.LEVELS, "units": R.UNITS,
         "methods": METHODS, "results": res, "runtime_s": time.time() - t0}
    analyse(M)
    return M


def key_of(kind, level):
    return "nominal=0" if level == R.NOMINAL[kind] else f"{kind}={level:g}"


def analyse(M):
    res = M["results"]
    S, G, P, T207A = {}, {}, {}, {}
    for task in METHODS:
        S[task], G[task], P[task] = {}, {}, {}
        for n in all_methods(task):
            S[task][n] = {}
            for key, rr in res[task][n].items():
                k = sum(r["success"] for r in rr)
                ok = [r for r in rr if r["success"]]
                S[task][n][key] = {
                    "n": len(rr), "k": int(k), "rate": k / len(rr), "wilson": wilson(int(k), len(rr)),
                    "collision": float(np.mean([r["collision"] for r in rr])),
                    "pushed": float(np.mean([bool(r["pushed"]) for r in rr])),
                    "t_cycle": float(np.mean([r["t_cycle"] for r in ok])) if ok else None,
                    "acc_mm": float(np.mean([r["acc_mm"] for r in ok])) if ok else None,
                    "tau_max": float(np.mean([r["tau_max"] for r in rr])),
                    "sat_frac": float(np.mean([r["tau_max"] >= 0.999 for r in rr])),
                    "E_cycle": float(np.mean([r["E_cycle"] for r in ok])) if ok else None}
        # 群組（種子間平均 ± 標準差、合併 Wilson）
        for g, ns in METHODS[task].items():
            G[task][g] = {}
            for key in res[task][ns[0]]:
                rates = [S[task][n][key]["rate"] for n in ns]
                k = sum(S[task][n][key]["k"] for n in ns)
                nn = sum(S[task][n][key]["n"] for n in ns)
                G[task][g][key] = {"rates": rates, "seed": seed_summary(rates) if len(rates) > 1 else None,
                                   "mean": float(np.mean(rates)), "pooled_wilson": wilson(int(k), nn)}
        # 相對標稱的成功率下降：每個 RL 模型對傳統、DR 對無 DR 的配對 McNemar（同情境）
        for n in all_methods(task):
            P[task][n] = {}
            base = {r["seed"]: r["success"] for r in res[task][n]["nominal=0"]}
            for key, rr in res[task][n].items():
                if key == "nominal=0":
                    continue
                now = {r["seed"]: r["success"] for r in rr}
                P[task][n][key] = C.mcnemar_exact([base[s] for s in sorted(base)], [now[s] for s in sorted(base)])
    # T207a 的 place 標稱結果比對（同模型、同情境，標稱應逐回合一致）
    a = json.loads((DATA / "2026-12-02_T207a.json").read_text(encoding="utf-8"))["results"]
    for n in METHODS["place"]["trad"] + METHODS["place"]["rl"]:
        prev = {r["seed"]: r["success"] for r in a["place"][n]}
        now = {r["seed"]: r["success"] for r in res["place"][n]["nominal=0"]}
        T207A[n] = {"same": int(sum(prev[s] == now[s] for s in now)), "n": len(now)}
    # 失效邊界：各群組平均成功率首次 < 50 % 的水準（線性內插於水準軸）
    B = {}
    for task in METHODS:
        B[task] = {}
        for g in METHODS[task]:
            B[task][g] = {}
            for kind, lv in R.LEVELS.items():
                ys = [G[task][g][key_of(kind, x)]["mean"] for x in lv]
                b = None
                for i in range(1, len(lv)):
                    if ys[i] < 0.5 <= ys[i - 1]:
                        b = float(lv[i - 1] + (ys[i - 1] - 0.5) / (ys[i - 1] - ys[i]) * (lv[i] - lv[i - 1]))
                        break
                B[task][g][kind] = b
    M.update({"summary": S, "group": G, "mcnemar_vs_nominal": P, "t207a_check": T207A, "boundary50": B})
    M["physics"] = {"mu_min_cube": R.mu_min(0.2, 40.0), "mu_min_bar": R.mu_min(0.2, 40.0),
                    "m_max_mu08": 2 * 0.8 * 40.0 / 9.81,
                    "delay_margin_s": float(np.pi / 2 / 4.0)}


# ---------------------------------------------------------------- 圖
def figures(M):
    G = M["group"]
    kinds = list(R.LEVELS)
    xl = {"push": "object displacement δ [cm]", "obs_noise": "object-position obs. noise σ [mm]",
          "mass": "payload mass [kg]", "friction": "object friction μ", "wn": "servo bandwidth ω_n [rad/s]",
          "delay": "command delay [ms]"}
    scale = {"push": 100, "obs_noise": 1000, "mass": 1, "friction": 1, "wn": 1, "delay": 1000}
    fig, ax = plt.subplots(2, 6, figsize=(22, 7.5), sharey=True)
    for i, task in enumerate(METHODS):
        for j, kind in enumerate(kinds):
            lv = R.LEVELS[kind]
            x = np.array(lv) * scale[kind]
            for g in METHODS[task]:
                ys = np.array([G[task][g][key_of(kind, v)]["mean"] for v in lv]) * 100
                lo = np.array([G[task][g][key_of(kind, v)]["pooled_wilson"][0] for v in lv]) * 100
                hi = np.array([G[task][g][key_of(kind, v)]["pooled_wilson"][1] for v in lv]) * 100
                ax[i, j].plot(x, ys, "o-", color=GROUP_COL[g], label=GROUP_LAB[g])
                ax[i, j].fill_between(x, lo, hi, color=GROUP_COL[g], alpha=0.15)
                if len(METHODS[task][g]) > 1:  # 各模型種子細線
                    for n in METHODS[task][g]:
                        yn = [M["summary"][task][n][key_of(kind, v)]["rate"] * 100 for v in lv]
                        ax[i, j].plot(x, yn, "-", color=GROUP_COL[g], lw=0.6, alpha=0.5)
            if kind in ("friction", "wn"):
                ax[i, j].invert_xaxis()
            if kind == "friction":
                ax[i, j].axvline(R.mu_min(0.2, 40.0), color="g", ls="--", lw=0.8)
            ax[i, j].set_xlabel(xl[kind], fontsize=8)
            ax[i, j].grid(alpha=0.3)
            ax[i, j].set_ylim(-3, 103)
            if i == 0:
                ax[i, j].set_title(kind, fontsize=10)
        ax[i, 0].set_ylabel(f"{task}: success [%]\n(line: mean over seeds; band: pooled Wilson 95 %)", fontsize=8)
        ax[i, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_curves.png", dpi=100)
    plt.close(fig)

    # 次要指標：放置精度、週期、力矩飽和比例（群組平均）
    fig, ax = plt.subplots(3, 6, figsize=(22, 9))
    for r_, (met, lab) in enumerate((("acc_mm", "placement error [mm] (successes)"),
                                     ("t_cycle", "cycle time [s] (successes)"),
                                     ("sat_frac", "episodes hitting τ_max [%]"))):
        for j, kind in enumerate(kinds):
            lv = R.LEVELS[kind]
            x = np.array(lv) * scale[kind]
            for task, ls in (("place", "--"), ("randplace", "-")):
                for g in METHODS[task]:
                    ys = []
                    for v in lv:
                        vals = [M["summary"][task][n][key_of(kind, v)][met] for n in METHODS[task][g]]
                        vals = [y for y in vals if y is not None]
                        ys.append(np.mean(vals) * (100 if met == "sat_frac" else 1) if vals else np.nan)
                    ax[r_, j].plot(x, ys, "o" + ls, color=GROUP_COL[g], ms=3, label=f"{task}: {GROUP_LAB[g]}")
            if kind in ("friction", "wn"):
                ax[r_, j].invert_xaxis()
            ax[r_, j].grid(alpha=0.3)
            if r_ == 2:
                ax[r_, j].set_xlabel(xl[kind], fontsize=8)
            if j == 0:
                ax[r_, j].set_ylabel(lab, fontsize=8)
            if r_ == 0:
                ax[r_, j].set_title(kind, fontsize=10)
    ax[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_metrics.png", dpi=100)
    plt.close(fig)


def joint_curves(seed=1000):
    """randplace 腳本 vs 最佳 DR 模型，延遲 100 ms 與標稱的關節角／速度／力矩／物件–目標誤差。"""
    from sixaxis.rlplace import run_place_episode

    best = (ROOT / "models" / "T205_best.txt").read_text().split()[0]
    fig, ax = plt.subplots(4, 4, figsize=(18, 10), sharex=True)
    out = {}
    for j, (n, lv) in enumerate((("scripted", 0.0), ("scripted", 0.1), (best, 0.0), (best, 0.1))):
        env, pol = R.make_env("randplace", n)
        pert = R.Perturbation(env, "delay", lv)
        r = run_place_episode(env, pert.wrap_policy(pol), seed, record=True)
        L = r["log"]
        t = L["t"]
        ax[0, j].plot(t, L["q"])
        ax[1, j].plot(t, L["qd"])
        ax[2, j].plot(t, L["tau"])
        ax[3, j].plot(t, 1e3 * np.asarray(L["e_goal"]), color="k")
        ax[0, j].set_title(f"{n} | delay {lv * 1e3:.0f} ms | success={r['success']}", fontsize=9)
        for i, lab in enumerate(("q [rad]", "q̇ [rad/s]", "τ [N·m]", "|p_obj − goal| [mm]")):
            ax[i, j].grid(alpha=0.3)
            if j == 0:
                ax[i, j].set_ylabel(lab)
        ax[3, j].set_xlabel("t [s]")
        out[f"{n}@{lv}"] = {"success": r["success"], "t_success": r["t_success"]}
        env.close()
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)
    return out


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 16], fill=(20, 24, 30))
    d.text((5, 2), text, fill=(240, 240, 240))
    return np.asarray(im)


def anim(M):
    """randplace：上排腳本 FSM、下排最佳 DR 模型；三欄 = 物件中途位移 4 cm／摩擦 μ = 0.04／延遲 100 ms，
    同一情境（第一個兩者在標稱皆成功的種子）。"""
    from sixaxis.rlplace import run_place_episode

    best = (ROOT / "models" / "T205_best.txt").read_text().split()[0]
    res = M["results"]["randplace"]
    A = {r["seed"]: r["success"] for r in res["scripted"]["nominal=0"]}
    B = {r["seed"]: r["success"] for r in res[best]["nominal=0"]}
    seed = next(s for s in sorted(A) if A[s] and B[s])
    size = (320, 240)
    cols = []
    for kind, lv in (("push", 0.04), ("friction", 0.04), ("delay", 0.1)):
        rows = []
        for n in ("scripted", best):
            env, pol = R.make_env("randplace", n)
            env.render_mode, env.render_size = "rgb_array", size
            pert = R.Perturbation(env, kind, lv)
            r = run_place_episode(env, pert.wrap_policy(pol), seed, frames=True, frame_every=2)
            tag = "success" if r["success"] else ("COLLISION" if r["collision"] else "fail")
            who = "TRAD FSM" if n == "scripted" else "RL " + n.replace("sac_rand_", "")
            rows.append([label(f, f"{kind}={lv:g} | {who} | t={2 * k * env.dt_c:.1f}s | {tag}")
                         for k, f in enumerate(r["frames"])])
            env.close()
        cols.append(rows)
    n = max(len(c) for col_ in cols for c in col_)

    def at(c, k):
        return c[min(k, len(c) - 1)]

    frames = [np.concatenate([np.concatenate([at(c[0], k), at(c[1], k)], axis=0) for c in cols], axis=1)
              for k in range(n)]
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, quality=7)
    small = [f[::2, ::2] for f in frames[::2]]
    imageio.mimsave(MEDIA / f"{TAG}.gif", small, duration=0.2, loop=0)
    for nm, idx in (("start", 0), ("mid", len(frames) // 2), ("end", len(frames) - 1)):
        imageio.imwrite(MEDIA / f"{TAG}_{nm}.png", frames[idx])
    return {"frames": len(frames), "seed": seed, "best": best}


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{TAG}.json"
    if "--plots" in sys.argv:
        M = json.loads(path.read_text(encoding="utf-8"))
    else:
        M = evaluate()
        path.write_text(json.dumps(M, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    figures(M)
    M["joint_curves"] = joint_curves()
    M["anim"] = anim(M)
    path.write_text(json.dumps(M, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    for task in METHODS:
        for g in METHODS[task]:
            for key, v in M["group"][task][g].items():
                print(f"{task:10s} {g:8s} {key:18s} {100 * v['mean']:6.1f} rates={v['rates']}")
    print(json.dumps({"t207a_check": M["t207a_check"], "boundary50": M["boundary50"],
                      "runtime_s": M["runtime_s"]}, indent=1))


if __name__ == "__main__":
    main()
