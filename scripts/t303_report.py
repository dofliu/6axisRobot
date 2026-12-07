"""T303：動力學失配穩健度（sim-to-sim）——腳本 FSM vs RL（DR／無 DR 訓練各 3 種子），randplace 標稱環境
（T207b 同設定：70×45×50 mm 長方塊、yaw 隨機、dr=False），同一組 200 測試情境（種子 1000–1199）。

因子（`sixaxis.mismatch.LEVELS`）：受控體連桿質量／慣性均勻縮放 s（控制器逆動力學維持標稱）、逐連桿隨機 ±a、
物件摩擦 μ 0.3–1.2、伺服頻寬延伸到 ω_n = 2、設定點延遲延伸到 0.4 s；2D：s × ω_n（前 100 情境）。
T207b 已量測的水準（ω_n 12/8/5、延遲 20/60/100 ms、μ 0.1/0.04/0.02）直接引用其 JSON，並以前 50 情境重跑
標稱與延遲 100 ms 驗證逐回合一致。

PYTHONPATH=. python3 scripts/t303_report.py           # 評估（4 行程）＋理論驗證＋分析，寫 JSON
PYTHONPATH=. python3 scripts/t303_report.py --plots   # 讀既有 JSON，只重做分析／圖／動畫
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import mismatch as X  # noqa: E402
from sixaxis import robust as R  # noqa: E402
from sixaxis.stats import seed_summary, welch, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG = "2026-12-07_T303"
T207B = DATA / "2026-12-03_T207b.json"
CHUNK = 50
TASK = "randplace"

METHODS = {"trad": ["scripted"],
           "rl_dr": ["sac_rand_demo_s0", "sac_rand_demo_s1", "sac_rand_demo_s2"],
           "rl_nodr": ["sac_rand_nodr_demo_s0", "sac_rand_nodr_demo_s1", "sac_rand_nodr_demo_s2"]}
GROUP_LAB = {"trad": "scripted FSM (traditional)", "rl_dr": "RL trained with DR", "rl_nodr": "RL trained without DR"}
GROUP_COL = {"trad": "#333333", "rl_dr": "#1f6fb4", "rl_nodr": "#e8a33d"}
GRID_S, GRID_WN = (1.25, 1.5, 2.0, 2.5), (12.0, 8.0)
N_GRID = 100
N_CHECK = 50
KEEP = ("seed", "success", "collision", "t_cycle", "acc_mm", "tau_max", "E_cycle", "steps", "clip_frac",
        "e_ref_max", "link_mass_factor")
# 合併曲線時引用 T207b 的水準（T207b 的 kind 名稱與本項相同）
FROM_T207B = {"wn": [12.0, 8.0, 5.0], "delay": [0.02, 0.06, 0.1], "friction": [0.1, 0.04, 0.02]}


def key_of(f: dict) -> str:
    return "nominal" if not f else ",".join(f"{k}={v:g}" for k, v in f.items())


def conditions():
    """(factors, seeds)：1D 掃描（200 情境）、2D 格點（前 100）、T207b 一致性檢查（前 50）。"""
    out = []
    for kind, lv in X.LEVELS.items():
        out += [({kind: float(x)}, C.SEEDS) for x in lv[1:]]
    out += [({"link_scale": s, "wn": w}, C.SEEDS[:N_GRID]) for s in GRID_S for w in GRID_WN]
    out += [({}, C.SEEDS[:N_CHECK]), ({"delay": 0.1}, C.SEEDS[:N_CHECK])]
    return out


def all_methods():
    return [n for g in METHODS.values() for n in g]


def _job(args):
    name, factors, seeds = args
    import torch

    torch.set_num_threads(1)
    env, pol = R.make_env(TASK, name)
    cond = X.Condition(env, factors)
    out = []
    for s in seeds:
        r = X.run_mismatch_episode(TASK, env, pol, s, cond)
        out.append({k: r.get(k) for k in KEEP})
    cond.close()
    env.close()
    return name, factors, out


def evaluate():
    t0 = time.time()
    jobs = []
    for factors, seeds in conditions():
        for name in all_methods():
            for i in range(0, len(seeds), CHUNK):
                jobs.append((name, factors, seeds[i:i + CHUNK]))
    res: dict = {}
    with Pool(4) as pool:
        for done, (name, factors, out) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            key = key_of(factors)
            if factors == {} or factors == {"delay": 0.1}:
                key = "check:" + key
            res.setdefault(name, {}).setdefault(key, []).extend(out)
            if done % 20 == 0:
                print(f"{time.time() - t0:7.1f}s {done}/{len(jobs)}", flush=True)
    for name in res:
        for key in res[name]:
            res[name][key].sort(key=lambda r: r["seed"])
    return {"tag": TAG, "seeds": [C.SEEDS[0], C.SEEDS[-1]], "levels": X.LEVELS, "grid": [GRID_S, GRID_WN],
            "n_grid": N_GRID, "methods": METHODS, "results": res, "runtime_s": time.time() - t0}


# ---------------------------------------------------------------- 理論驗證（PyBullet vs 推導）
def theory_checks():
    """(1) 均勻縮放的穩態重力下垂 e_ss = (s − 1) M̂⁻¹ĝ/ω_n²：關節指令歸零、保持 3 s 後量 q_ref − q；
    (2) 關節 1（無重力軸）斜坡響應 vs 一自由度代理（ω' = ω_n/√s、ζ' = 1/√s）；
    (3) 外迴路譜半徑 ρ 與收斂步數（延遲、頻寬、質量倍率），延遲失穩邊界 T_d* vs 連續時間 π/(2K_p) − Δt_c/2。"""
    from sixaxis.rlrand import RandPlaceEnv

    out = {"sag": [], "ramp": [], "rho": {}}
    for wn in (25.0, 12.0):
        for s in (0.8, 1.2, 2.0, 3.0, 5.0):
            if wn == 12.0 and s > 2.0:
                continue
            env = RandPlaceEnv(dr=False)
            dm = X.DynMismatch(env, "link_scale", s, force=True)
            env.reset(seed=1000)
            env.kp, env.kd = wn**2, 2 * wn
            env.joint_cmd = lambda v: np.zeros(6)
            for _ in range(60):
                env.step(np.array([0, 0, 0, -1.0, 0]))
            q, _ = env.pbr.get_state()
            M, g = X.model_terms(env, q, env.g.finger_pos())
            pred = X.gravity_sag(M, g, s, wn)
            meas = env.q_ref - q
            out["sag"].append({"s": s, "wn": wn, "pred": pred.tolist(), "meas": meas.tolist(),
                               "max_abs_err": float(np.max(np.abs(meas - pred))),
                               "rel_err": float(np.max(np.abs(meas - pred)) / max(np.max(np.abs(pred)), 1e-12))})
            dm.close()
            env.close()
    amp = 0.05
    for s in (1.0, 2.0, 3.0, 5.0):
        env = RandPlaceEnv(dr=False)
        dm = X.DynMismatch(env, "link_scale", s, force=True)
        env.reset(seed=1000)
        cmd = {"u": np.zeros(6)}
        env.joint_cmd = lambda v: cmd["u"]
        for _ in range(30):  # 先靜置到穩態下垂
            env.step(np.array([0, 0, 0, -1.0, 0]))
        q_start = env.pbr.get_state()[0][0]
        trace = []
        env.substep_cb = lambda e: trace.append(e.pbr.get_state()[0][0] - q_start)
        cmd["u"] = np.array([amp / env.dt_c, 0, 0, 0, 0, 0])
        env.step(np.array([0, 0, 0, -1.0, 0]))
        cmd["u"] = np.zeros(6)
        for _ in range(19):
            env.step(np.array([0, 0, 0, -1.0, 0]))
        sim = np.asarray(trace)
        th = X.ramp_response(amp, s=s, T=len(sim) * env.dt)
        out["ramp"].append({"s": s, "overshoot_sim": float(sim.max() / amp - 1),
                            "overshoot_model": float(th.max() / amp - 1),
                            "max_abs_diff_rad": float(np.max(np.abs(sim - th))), **X.inner_params(s, 25.0),
                            "t": (np.arange(len(sim)) * env.dt).tolist()[::5], "sim": sim.tolist()[::5],
                            "model": th.tolist()[::5]})
        dm.close()
        env.close()
    R_ = out["rho"]
    R_["delay"] = [{"x": d, "rho": X.spectral_radius(delay=d)} for d in
                   [0.0, 0.02, 0.06, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4]]
    R_["wn"] = [{"x": w, "rho": X.spectral_radius(wn=w)} for w in [25.0, 12.0, 8.0, 5.0, 4.0, 3.0, 2.0]]
    R_["link_scale"] = [{"x": s, "rho": X.spectral_radius(mass_scale=s)} for s in [0.8, 1.0, 1.2, 1.5, 2, 3, 5]]
    for k in R_:
        for r in R_[k]:
            r["settle_steps"] = X.settle_steps(r["rho"])
    out["delay_boundary"] = X.boundary("delay", 0.0, 0.6)
    out["delay_boundary_ct"] = float(np.pi / (2 * 4.0) - 0.05 / 2)
    out["mass_boundary_rho"] = X.boundary("mass_scale", 1.0, 100.0)
    return out


def clip_prediction():
    """每個情境（種子 1000–1199）以 q0、抓取位姿、目標上方位姿三點的 max_i |(M̂⁻¹ĝ)_i| 算結構性邊界
    s*(ω_n) = 1 + e_max ω_n²/max|M̂⁻¹ĝ|，與靜態力矩飽和 s_τ = min_i τ_max,i/|ĝ_i|。"""
    from sixaxis.rlpick import tcp_pose
    from sixaxis.rlrand import RandPlaceEnv

    env = RandPlaceEnv(dr=False)
    dm = X.DynMismatch(env, "link_scale", 1.0, force=True)  # 只為取標稱模型 client
    rows = []
    for seed in C.SEEDS:
        env.reset(seed=seed)
        q0, _ = env.pbr.get_state()
        po = env.last["po"]
        poses = [q0]
        for p in (po, np.array([*env.goal[:2], po[2] + 0.08])):
            sol = env.robot.ik(tcp_pose(p), q0)
            if sol:
                poses.append(sol[0])
        a = max(float(np.max(np.abs(np.linalg.solve(*X.model_terms(env, q)[:2])))) for q in poses)
        gmax = np.max([np.abs(X.model_terms(env, q)[1]) for q in poses], axis=0)
        s_tau = float(np.min(env.robot.tau_max / np.maximum(gmax, 1e-9)))
        rows.append({"seed": seed, "a": a, "s_tau": s_tau, "n_pose": len(poses)})
    dm.close()
    env.close()
    a = np.array([r["a"] for r in rows])
    out = {"rows": rows, "e_max": 0.3}
    for wn in (25.0, *GRID_WN):
        sstar = 1 + 0.3 * wn**2 / a
        out[f"s_star_wn{wn:g}"] = {"min": float(sstar.min()), "median": float(np.median(sstar)),
                                   "max": float(sstar.max())}
    st_ = [r["s_tau"] for r in rows]
    out["s_tau"] = {"min": float(min(st_)), "median": float(np.median(st_))}
    return out


def payload_prediction():
    """未建模負載：物件（0.2 kg）不在控制器模型中（標稱即如此，T207b 質量因子同理）。模型精確時持握靜態下垂
    e_pl = M̂⁻¹ Jᵀ w / ω_n²（w = 物件重力在 TCP 的力旋量 [F; r × F]），夾限起始頻寬
    ω_n,clip = √(max_i |(M̂⁻¹Jᵀw)_i| / e_max)；每情境取「抬升 8 cm」與「目標上方」兩個持握位姿的最大值。"""
    from sixaxis.rlpick import T_TCP, tcp_pose
    from sixaxis.rlrand import RandPlaceEnv

    env = RandPlaceEnv(dr=False)
    dm = X.DynMismatch(env, "link_scale", 1.0, force=True)
    F = np.array([0.0, 0.0, -0.2 * 9.81])
    rows = []
    for seed in C.SEEDS:
        env.reset(seed=seed)
        q0, _ = env.pbr.get_state()
        po = env.last["po"]
        b = 0.0
        for p in (po + np.array([0.0, 0.0, 0.08]), np.array([*env.goal[:2], po[2] + 0.08])):
            sol = env.robot.ik(tcp_pose(p), q0)
            if not sol:
                continue
            q = sol[0]
            M, _ = X.model_terms(env, q)
            r = env.robot.fk(q)[:3, :3] @ T_TCP[:3, 3]
            tau = env.robot.jacobian(q).T @ np.concatenate([F, np.cross(r, F)])
            b = max(b, float(np.max(np.abs(np.linalg.solve(M, tau)))))
        rows.append({"seed": seed, "b": b, "wn_clip": float(np.sqrt(b / 0.3))})
    dm.close()
    env.close()
    w = np.array([r["wn_clip"] for r in rows])
    return {"rows": rows, "wn_clip": {"min": float(w.min()), "median": float(np.median(w)), "max": float(w.max())}}


# ---------------------------------------------------------------- 分析
def _t207b():
    M = json.loads(T207B.read_text(encoding="utf-8"))["results"][TASK]
    out = {}
    for n in all_methods():
        out[n] = {"nominal": M[n]["nominal=0"]}
        for kind, lv in FROM_T207B.items():
            for x in lv:
                out[n][f"{kind}={x:g}"] = M[n][f"{kind}={x:g}"]
    return out


def summarize(rr):
    k = int(sum(r["success"] for r in rr))
    ok = [r for r in rr if r["success"]]

    def m(key, rs):
        v = [r[key] for r in rs if r.get(key) is not None]
        return float(np.mean(v)) if v else None

    return {"n": len(rr), "k": k, "rate": k / len(rr), "wilson": wilson(k, len(rr)),
            "collision": float(np.mean([r["collision"] for r in rr])),
            "t_cycle": m("t_cycle", ok), "acc_mm": m("acc_mm", ok), "tau_max": m("tau_max", rr),
            "sat_frac": float(np.mean([r["tau_max"] >= 0.999 for r in rr])),
            "clip_frac": m("clip_frac", rr), "clip_any": (float(np.mean([r["clip_frac"] > 0 for r in rr]))
                                                          if rr and "clip_frac" in rr[0] else None),
            "E_cycle": m("E_cycle", ok)}


def curve_keys(kind):
    """合併水準（由標稱往外排序）：(level, key, 來源)。"""
    nom = X.NOMINAL[kind]
    lv = sorted(set(X.LEVELS[kind]) | set(FROM_T207B.get(kind, [])), key=lambda x: (abs(x - nom), x))
    out = []
    for x in lv:
        if x == nom:
            out.append((x, "nominal", "T207b"))
        elif x in FROM_T207B.get(kind, []):
            out.append((x, f"{kind}={x:g}", "T207b"))
        else:
            out.append((x, f"{kind}={x:g}", "T303"))
    return out


def analyse(M):
    res, old = M["results"], _t207b()
    allres = {n: {**old[n], **{k: v for k, v in res[n].items() if not k.startswith("check:")}} for n in res}
    S = {n: {k: summarize(rr) for k, rr in allres[n].items()} for n in allres}
    G = {}
    for g, ns in METHODS.items():
        G[g] = {}
        for key in S[ns[0]]:
            rates = [S[n][key]["rate"] for n in ns]
            k = sum(S[n][key]["k"] for n in ns)
            nn = sum(S[n][key]["n"] for n in ns)
            G[g][key] = {"rates": rates, "seed": seed_summary(rates) if len(rates) > 1 else None,
                         "mean": float(np.mean(rates)), "pooled_wilson": wilson(int(k), nn),
                         "clip_frac": float(np.mean([S[n][key]["clip_frac"] or 0 for n in ns]))
                         if S[ns[0]][key]["clip_frac"] is not None else None,
                         "sat_frac": float(np.mean([S[n][key]["sat_frac"] for n in ns])),
                         "acc_mm": _nanmean([S[n][key]["acc_mm"] for n in ns]),
                         "t_cycle": _nanmean([S[n][key]["t_cycle"] for n in ns])}
    # 一致性：前 50 情境重跑標稱與延遲 100 ms vs T207b（逐回合 success／精度）
    chk = {}
    for n in res:
        for key, ok in (("check:nominal", "nominal"), ("check:delay=0.1", "delay=0.1")):
            a = {r["seed"]: r for r in res[n][key]}
            b = {r["seed"]: r for r in old[n][ok]}
            same = sum(a[s]["success"] == b[s]["success"] for s in a)
            dacc = [abs(a[s]["acc_mm"] - b[s]["acc_mm"]) for s in a
                    if a[s]["acc_mm"] is not None and b[s]["acc_mm"] is not None]
            chk[f"{n}|{ok}"] = {"same": int(same), "n": len(a), "max_dacc_mm": float(max(dacc)) if dacc else 0.0}
    # McNemar vs 標稱（同情境；格點只比前 100 情境）
    P = {}
    for n in allres:
        base = {r["seed"]: r["success"] for r in allres[n]["nominal"]}
        P[n] = {}
        for key, rr in allres[n].items():
            if key == "nominal":
                continue
            now = {r["seed"]: r["success"] for r in rr}
            sd = sorted(now)
            P[n][key] = C.mcnemar_exact([base[s] for s in sd], [now[s] for s in sd])
    # DR vs 無 DR（種子層級 Welch＋合併 McNemar 不適用：不同模型；用種子平均差）、RL 群組 vs 腳本
    W = {}
    for key in G["rl_dr"]:
        W[key] = {"dr_vs_nodr": welch(G["rl_dr"][key]["rates"], G["rl_nodr"][key]["rates"]),
                  "dr_minus_trad": G["rl_dr"][key]["mean"] - G["trad"][key]["mean"],
                  "nodr_minus_trad": G["rl_nodr"][key]["mean"] - G["trad"][key]["mean"]}
    # 保留率（相對自身標稱）與失效邊界：沿標稱往外，首次 < 50 %（絕對）與 < 90 % 標稱（相對）的內插水準
    B = {}
    for g in METHODS:
        B[g] = {}
        for kind in X.LEVELS:
            nom = G[g]["nominal"]["mean"]
            for side in (-1, 1):
                pts = [(x, G[g][k]["mean"]) for x, k, _ in curve_keys(kind)
                       if (x - X.NOMINAL[kind]) * side >= 0]
                if len(pts) < 2:
                    continue
                pts.sort(key=lambda t: abs(t[0] - X.NOMINAL[kind]))
                for lab, thr in (("b50", 0.5), ("b90rel", 0.9 * nom)):
                    b = None
                    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:], strict=True):
                        if y1 < thr <= y0:
                            b = float(x0 + (y0 - thr) / (y0 - y1) * (x1 - x0))
                            break
                    B[g][f"{kind}{'+' if side > 0 else '-'}:{lab}"] = b
    # s = 5：腳本失敗是否集中在靜態力矩飽和倍率 s_τ 低的情境（逐情境；Mann–Whitney）
    from scipy import stats as st

    s_tau = {r["seed"]: r["s_tau"] for r in M["clip"]["rows"]}
    ok = {r["seed"]: r["success"] for r in allres["scripted"]["link_scale=5"]}
    a_ok = [s_tau[k] for k in ok if ok[k]]
    a_bad = [s_tau[k] for k in ok if not ok[k]]
    SAT = {"n_fail": len(a_bad), "s_tau_fail_median": float(np.median(a_bad)) if a_bad else None,
           "s_tau_ok_median": float(np.median(a_ok)), "pred_fail_frac": float(np.mean([v < 5 for v in s_tau.values()])),
           "fail_rate_if_stau_lt5": float(np.mean([not ok[k] for k in ok if s_tau[k] < 5])),
           "fail_rate_if_stau_ge5": float(np.mean([not ok[k] for k in ok if s_tau[k] >= 5])),
           "mw_p": float(st.mannwhitneyu(a_bad, a_ok).pvalue) if a_bad else None}
    M.update({"summary": S, "group": G, "check_t207b": chk, "mcnemar_vs_nominal": P, "welch": W, "boundary": B,
              "sat_link5": SAT})


def _nanmean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


# ---------------------------------------------------------------- 圖
XL = {"link_scale": "plant link mass/inertia scale s (controller model nominal)",
      "link_rand": "per-link random mass & inertia ±a", "friction": "object friction μ",
      "wn": "servo bandwidth ω_n [rad/s]", "delay": "set-point delay [ms]"}
XS = {"link_scale": 1, "link_rand": 1, "friction": 1, "wn": 1, "delay": 1000}
DR_RANGE = {"friction": (0.5, 1.0), "wn": (20.0, 30.0)}


def figures(M):
    G, S, T = M["group"], M["summary"], M["theory"]
    kinds = list(X.LEVELS)
    fig, ax = plt.subplots(1, 5, figsize=(24, 5.2), sharey=True)
    for j, kind in enumerate(kinds):
        ck = curve_keys(kind)
        ck.sort(key=lambda t: t[0])
        x = np.array([c[0] for c in ck]) * XS[kind]
        for g in METHODS:
            ys = np.array([G[g][k]["mean"] for _, k, _ in ck]) * 100
            lo = np.array([G[g][k]["pooled_wilson"][0] for _, k, _ in ck]) * 100
            hi = np.array([G[g][k]["pooled_wilson"][1] for _, k, _ in ck]) * 100
            ax[j].plot(x, ys, "-", color=GROUP_COL[g], label=GROUP_LAB[g])
            for xi, yi, (_, _, src) in zip(x, ys, ck, strict=True):
                ax[j].plot(xi, yi, "o", color=GROUP_COL[g], mfc="white" if src == "T207b" else GROUP_COL[g], ms=5)
            ax[j].fill_between(x, lo, hi, color=GROUP_COL[g], alpha=0.12)
            if len(METHODS[g]) > 1:
                for n in METHODS[g]:
                    ax[j].plot(x, [S[n][k]["rate"] * 100 for _, k, _ in ck], "-", color=GROUP_COL[g], lw=0.5,
                               alpha=0.5)
        if kind in DR_RANGE:
            a, b = DR_RANGE[kind]
            ax[j].axvspan(a, b, color="#1f6fb4", alpha=0.08, label="T205 DR training range")
        if kind == "delay":
            ax[j].axvline(T["delay_boundary"] * 1000, color="r", ls="--", lw=0.9,
                          label=f"outer-loop instability T_d* = {T['delay_boundary'] * 1000:.0f} ms")
        if kind == "link_scale":
            cp = M["clip"]["s_star_wn25"]
            ax[j].axvspan(cp["min"], cp["max"], color="r", alpha=0.10,
                          label=f"e_max clip onset s* ∈ [{cp['min']:.1f}, {cp['max']:.1f}]")
            ax[j].axvline(M["clip"]["s_tau"]["min"], color="purple", ls=":", lw=1,
                          label=f"static τ_max reached (min s_τ = {M['clip']['s_tau']['min']:.1f})")
        if kind == "wn":
            w = M["payload"]["wn_clip"]
            ax[j].axvline(w["median"], color="r", ls="--", lw=0.9,
                          label=f"payload-sag clip onset ω_n = {w['median']:.2f}")
        if kind in ("wn",):
            ax[j].set_xscale("log")
        ax[j].set_xlabel(XL[kind], fontsize=8)
        ax[j].set_title(kind, fontsize=10)
        ax[j].grid(alpha=0.3)
        ax[j].set_ylim(-3, 103)
        ax[j].legend(fontsize=6.5, loc="lower left")
    ax[0].set_ylabel("success [%] (line: seed mean; band: pooled Wilson 95 %;\nhollow = from T207b)", fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_curves.png", dpi=90)
    plt.close(fig)

    # 2D 格點
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    cp = M["clip"]
    for j, g in enumerate(METHODS):
        Z = np.array([[G[g][f"link_scale={s:g},wn={w:g}"]["mean"] * 100 for s in GRID_S] for w in GRID_WN])
        im = ax[j].imshow(Z, vmin=0, vmax=100, cmap="RdYlGn", aspect="auto")
        for a_ in range(len(GRID_WN)):
            for b_ in range(len(GRID_S)):
                ax[j].text(b_, a_, f"{Z[a_, b_]:.0f}", ha="center", va="center", fontsize=11)
        ax[j].set_xticks(range(len(GRID_S)), [f"s={s:g}" for s in GRID_S])
        ax[j].set_yticks(range(len(GRID_WN)), [f"ω_n={w:g}" for w in GRID_WN])
        ax[j].set_title(GROUP_LAB[g], fontsize=9)
    fig.colorbar(im, ax=ax[2], fraction=0.05, label="success [%]")
    a = np.array([r["a"] for r in cp["rows"]])[:N_GRID]
    for w, c in zip(GRID_WN, ("#1f6fb4", "#c0392b"), strict=True):
        ss = np.linspace(1, 3.5, 100)
        pred = [np.mean(s < 1 + 0.3 * w**2 / a) * 100 for s in ss]
        ax[3].plot(ss, pred, "-", color=c, label=f"clip theory ω_n={w:g}")
        ax[3].plot(GRID_S, [G["trad"][f"link_scale={s:g},wn={w:g}"]["mean"] * 100 for s in GRID_S], "o",
                   color=c, label=f"scripted measured ω_n={w:g}")
    ax[3].set_xlabel("plant scale s")
    ax[3].set_ylabel("success [%]")
    ax[3].legend(fontsize=7)
    ax[3].grid(alpha=0.3)
    ax[3].set_title("structural bound: max|e_ss| = (s−1)max|M̂⁻¹ĝ|/ω_n² < e_max", fontsize=8)
    fig.savefig(MEDIA / f"{TAG}_grid.png", dpi=90, bbox_inches="tight")
    plt.close(fig)

    # 理論驗證
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    for r in T["sag"]:
        ax[0].plot(np.array(r["pred"]) * 1e3, np.array(r["meas"]) * 1e3, "o" if r["wn"] == 25 else "s", ms=4,
                   label=f"s={r['s']:g}, ω_n={r['wn']:g}")
    lim = max(max(abs(v) for r in T["sag"] for v in r["pred"]) * 1e3, 1)
    ax[0].plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    ax[0].set_xlabel("predicted e_ss = (s−1)M̂⁻¹ĝ/ω_n² [mrad]")
    ax[0].set_ylabel("measured q_ref − q [mrad]")
    ax[0].legend(fontsize=6)
    ax[0].grid(alpha=0.3)
    for r in T["ramp"]:
        p = ax[1].plot(np.array(r["t"]), np.array(r["sim"]) * 1e3, "-", label=f"PyBullet s={r['s']:g}")
        ax[1].plot(np.array(r["t"]), np.array(r["model"]) * 1e3, "--", color=p[0].get_color(), lw=1)
    ax[1].set_xlabel("t [s]")
    ax[1].set_ylabel("joint-1 response [mrad] (dashed: 1-DoF model)")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    for kind, c in (("delay", "#c0392b"), ("wn", "#1f6fb4")):
        xs = [r["x"] for r in T["rho"][kind]]
        ax[2].plot(xs if kind == "wn" else np.array(xs) * 100, [r["rho"] for r in T["rho"][kind]], "o-", color=c,
                   label="ρ vs delay [×10 ms]" if kind == "delay" else "ρ vs ω_n [rad/s]")
    ax[2].axhline(1, color="k", lw=0.8)
    ax[2].set_ylabel("outer-loop spectral radius ρ")
    ax[2].legend(fontsize=7)
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_theory.png", dpi=90)
    plt.close(fig)

    # 次要指標
    fig, ax = plt.subplots(3, 5, figsize=(24, 9))
    for r_, (met, lab, sc) in enumerate((("clip_frac", "steps with q_ref clipped [%]", 100),
                                         ("sat_frac", "episodes hitting τ_max [%]", 100),
                                         ("acc_mm", "placement error [mm] (successes)", 1))):
        for j, kind in enumerate(kinds):
            ck = sorted(curve_keys(kind), key=lambda t: t[0])
            x = np.array([c[0] for c in ck]) * XS[kind]
            for g in METHODS:
                ys = [G[g][k][met] * sc if G[g][k][met] is not None else np.nan for _, k, _ in ck]
                ax[r_, j].plot(x, ys, "o-", color=GROUP_COL[g], ms=3, label=GROUP_LAB[g])
            if kind == "wn":
                ax[r_, j].set_xscale("log")
            ax[r_, j].grid(alpha=0.3)
            if r_ == 2:
                ax[r_, j].set_xlabel(XL[kind], fontsize=8)
            if j == 0:
                ax[r_, j].set_ylabel(lab, fontsize=8)
            if r_ == 0:
                ax[r_, j].set_title(kind, fontsize=10)
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_metrics.png", dpi=90)
    plt.close(fig)


def _round(x, sig=6):
    """JSON 瘦身：浮點數保留 6 位有效數字（31 500 回合逐筆紀錄）。"""
    if isinstance(x, float):
        return float(f"{x:.{sig}g}") if np.isfinite(x) else x
    if isinstance(x, dict):
        return {k: _round(v, sig) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, sig) for v in x]
    return x


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{TAG}.json"
    if "--plots" in sys.argv:
        M = json.loads(path.read_text(encoding="utf-8"))
    else:
        M = evaluate()
        path.write_text(json.dumps(M, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    if "theory" not in M or "--theory" in sys.argv:
        t0 = time.time()
        M["theory"] = theory_checks()
        M["clip"] = clip_prediction()
        M["theory_runtime_s"] = time.time() - t0
    if "payload" not in M or "--theory" in sys.argv:
        M["payload"] = payload_prediction()
    analyse(M)
    path.write_text(json.dumps(_round(M), separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    figures(M)
    for g in METHODS:
        for key, v in M["group"][g].items():
            print(f"{g:8s} {key:24s} {100 * v['mean']:6.1f} rates={[round(x, 3) for x in v['rates']]}")
    print(json.dumps({"check": M["check_t207b"], "boundary": M["boundary"], "runtime_s": M["runtime_s"]},
                     indent=1))


if __name__ == "__main__":
    main()
