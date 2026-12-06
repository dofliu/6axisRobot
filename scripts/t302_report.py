"""T302 感知閉環：以俯視 RGB-D 估測取代 T205 觀測中的真值物件位姿，量測成功率下降與估測誤差的關係。

同一組 200 個測試情境（種子 1000–1199，T205 DR 測試環境 `RandPlaceEnv(dr=True)`），方法：
腳本 FSM＋方位對齊（傳統）、DR 訓練 SAC＋示範 s0–s2、無 DR 訓練 s0–s2（T205 最終模型）。

條件（`sixaxis.perception`）：
* gt：T205 原測試條件（真值＋每步 2 mm／2° 高斯雜訊）；
* clean：真值無雜訊；
* ideal：理想相機（不渲染、無遮擋、無量化）＋同一估測器（10 Hz、延遲 50 ms、持握中手上追蹤）；
* bias5/10/20/30：理想相機＋每回合固定水平標定偏差 5/10/20/30 mm（方向隨機）→ 誤差–成功率曲線；
* cam：俯視 RGB-D（192 px、Kinect 類深度雜訊）＋估測器，工件到位時預先拍照（prelook）；
* cam_live：同上但不預拍（手臂停在 home 時就要看）；
* cam_obl：斜視相機（遠端上方，與鉛直夾 ≈ 36°），不預拍。

PYTHONPATH=. python3 scripts/t302_report.py            # 靜態精度＋全部條件（4 行程）→ JSON
PYTHONPATH=. python3 scripts/t302_report.py --analyse  # 只由既有 JSON 重算統計
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 4 行程 × 單執行緒（避免 BLAS 超額訂閱）
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import perception as P  # noqa: E402
from sixaxis.rlrand import short_axis_yaw, wrap_half_pi  # noqa: E402
from sixaxis.stats import seed_summary, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
TAG = "2026-12-06_T302"
CHUNK = 25
RL_DR = ["sac_rand_demo_s0", "sac_rand_demo_s1", "sac_rand_demo_s2"]
RL_NODR = ["sac_rand_nodr_demo_s0", "sac_rand_nodr_demo_s1", "sac_rand_nodr_demo_s2"]
ALL = ["scripted", *RL_DR, *RL_NODR]
CORE = ["scripted", *RL_DR]
GROUPS = {"trad": ["scripted"], "rl_dr": RL_DR, "rl_nodr": RL_NODR}
BIAS = [0.005, 0.01, 0.02, 0.03]
CONDS = {
    "gt": {"mode": None, "methods": ALL},
    "cam": {"mode": "camera", "kw": {"prelook": True}, "methods": ALL},
    "cam_live": {"mode": "camera", "kw": {}, "methods": CORE},
    "cam_obl": {"mode": "camera", "kw": {"camera": "oblique"}, "methods": CORE},
    "clean": {"mode": "clean", "methods": CORE},
    "ideal": {"mode": "bias", "level": 0.0, "methods": CORE},
    **{f"bias{int(b * 1e3)}": {"mode": "bias", "level": b, "methods": CORE} for b in BIAS},
}
KEEP = ("seed", "success", "collision", "t_cycle", "acc_mm", "tau_max", "tau_max_cycle", "E_cycle", "E_ep",
        "E_joint_cycle", "steps", "ms_mean", "ms_max", "compute_s", "wall_s", "e0_xy", "e0_yaw", "eclose_xy",
        "eclose_vec", "eclose_yaw", "eclose_L", "eclose_w", "eclose_h", "closed", "k_close", "fyaw_close", "b",
        "w_true", "L_true", "src0", "src_frac", "exy_mean", "exy_max", "cam_frames", "cam_clean", "cam_partial",
        "cam_none", "cam_prior", "cam_first_clean_k", "cam_hand_steps", "cam_skipped_hand")


def _job(args):
    cond, name, seeds = args
    import torch

    torch.set_num_threads(1)
    c = CONDS[cond]
    if c["mode"] is None:
        env, pol = C.make("randplace", name)
        hook = None
    else:
        env, pol, hook = P.make(name, c["mode"], c.get("level", 0.0), **c.get("kw", {}))
    out = []
    for s in seeds:
        r = C.run_compare_episode("randplace", env, pol, s) if hook is None else \
            P.run_perception_episode(env, pol, hook, s)
        out.append({k: r.get(k) for k in KEEP})
    env.close()
    return cond, name, out


# ---------------------------------------------------------------- 靜態精度（reset 時的一張影像）
STATIC = {
    "overhead_live": ("overhead", True, False), "overhead_pre": ("overhead", True, True),
    "overhead_pre_ideal": ("overhead", False, True), "oblique_live": ("oblique", True, False),
    "oblique_pre": ("oblique", True, True), "oblique_pre_ideal": ("oblique", False, True),
}


def _static_job(key):
    from sixaxis.rlrand import RandPlaceEnv

    cam, noise, hide = STATIC[key]
    env = RandPlaceEnv(dr=True)
    c = P.TableCamera(cam, depth_noise=noise)
    rows = []
    for s in C.SEEDS:
        env.reset(seed=s)
        c.seed([s, 302, 1])
        d = c.detect(env.cid, env.body, hide=hide)
        m = env.last
        L, w, h = env.part.size
        px = c.px_size_at(m["po"] + [0, 0, h / 2])
        row = {"seed": s, "found": d is not None, "partial": bool(d is not None and d.partial), "px_mm": px * 1e3,
               "L": L, "w": w}
        if d is not None:
            yt = short_axis_yaw(m["qo"]) - np.pi / 2
            row.update(ex=(d.xy[0] - m["po"][0]) * 1e3, ey=(d.xy[1] - m["po"][1]) * 1e3,
                       eyaw=float(np.degrees(wrap_half_pi(d.yaw - yt))), eL=(d.L - L) * 1e3, ew=(d.w - w) * 1e3,
                       eh=(d.h - h) * 1e3, n_px=d.n_px)
        rows.append(row)
    env.close()
    return key, rows


def evaluate():
    t0 = time.time()
    jobs = []
    cost = {"camera": 4.5, "bias": 1.0, "clean": 1.0, None: 1.0}
    for cond, c in CONDS.items():
        for name in c["methods"]:
            for i in range(0, len(C.SEEDS), CHUNK):
                jobs.append((cost[c["mode"]], (cond, name, C.SEEDS[i:i + CHUNK])))
    jobs = [j for _, j in sorted(jobs, key=lambda x: -x[0])]
    res: dict = {}
    with Pool(4) as pool:
        static = dict(pool.map(_static_job, list(STATIC)))
        print(f"{time.time() - t0:7.1f}s static done", flush=True)
        done = 0
        for cond, name, out in pool.imap_unordered(_job, jobs, chunksize=1):
            res.setdefault(cond, {}).setdefault(name, []).extend(out)
            done += 1
            if done % 10 == 0:
                print(f"{time.time() - t0:7.1f}s {done}/{len(jobs)}", flush=True)
    for cond in res:
        for name in res[cond]:
            res[cond][name].sort(key=lambda r: r["seed"])
    M = {"tag": TAG, "seeds": [C.SEEDS[0], C.SEEDS[-1]], "conds": {k: {kk: vv for kk, vv in v.items()}
                                                                  for k, v in CONDS.items()},
         "static": static, "results": res, "runtime_s": time.time() - t0}
    return M


# ---------------------------------------------------------------- 分析
def _q(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def analyse(M):
    res = M["results"]
    A = {"summary": {}, "groups": {}, "mcnemar": {}, "errors": {}, "static": {}, "bins": {}, "theory": {}}
    for cond, by in res.items():
        A["summary"][cond] = {n: C.summarize(rr) for n, rr in by.items()}
        A["groups"][cond] = {}
        for g, ns in GROUPS.items():
            ns = [n for n in ns if n in by]
            if not ns:
                continue
            rates = [A["summary"][cond][n]["success_rate"] for n in ns]
            k = sum(A["summary"][cond][n]["k"] for n in ns)
            nn = sum(A["summary"][cond][n]["n"] for n in ns)
            A["groups"][cond][g] = {"rates": rates, "mean": float(np.mean(rates)),
                                    "seed": seed_summary(rates) if len(rates) > 1 else None,
                                    "pooled_wilson": wilson(int(k), nn), "k": int(k), "n": nn}
        A["mcnemar"][cond] = {}
        if cond != "gt":
            for n, rr in by.items():
                base = {r["seed"]: r["success"] for r in res["gt"][n]}
                A["mcnemar"][cond][n] = C.mcnemar_exact([base[r["seed"]] for r in rr], [r["success"] for r in rr])
        # 估測誤差（閉合前一步）
        if cond != "gt":
            E = {}
            for n, rr in by.items():
                ex = [r["eclose_xy"] for r in rr if r.get("closed")]
                ey = [r["eclose_yaw"] for r in rr if r.get("closed")]
                E[n] = {"n_closed": len(ex), "exy_med": _q(ex, 50), "exy_p95": _q(ex, 95),
                        "exy_max": float(max(ex)) if ex else None, "eyaw_med": _q(ey, 50), "eyaw_p95": _q(ey, 95),
                        "frac_exy_gt5": float(np.mean(np.array(ex) > 5)) if ex else None,
                        "src0": {s: sum(r["src0"] == s for r in rr) for s in sorted({r["src0"] for r in rr})},
                        "frames_mean": float(np.mean([r["cam_frames"] or 0 for r in rr])),
                        "eL_med": _q([abs(r["eclose_L"]) for r in rr if r.get("closed")], 50),
                        "ew_med": _q([abs(r["eclose_w"]) for r in rr if r.get("closed")], 50)}
            A["errors"][cond] = E
    # 誤差分箱：相機條件合併，閉合前估測誤差 → 成功率
    edges = [0, 1, 2, 5, 10, 20, 1e9]
    for g, ns in (("trad", ["scripted"]), ("rl_dr", RL_DR), ("rl_nodr", RL_NODR)):
        rows = [r for cond in ("cam", "cam_live", "cam_obl") if cond in res for n in ns if n in res[cond]
                for r in res[cond][n] if r.get("closed")]
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            rr = [r for r in rows if lo <= r["eclose_xy"] < hi]
            k = sum(r["success"] for r in rr)
            bins.append({"lo": lo, "hi": hi, "n": len(rr), "k": int(k),
                         "rate": k / len(rr) if rr else None, "wilson": wilson(int(k), len(rr)) if rr else None})
        noclose = [r for cond in ("cam", "cam_live", "cam_obl") if cond in res for n in ns if n in res[cond]
                   for r in res[cond][n] if not r.get("closed")]
        A["bins"][g] = {"bins": bins, "n_noclose": len(noclose)}
    # 理論：腳本 FSM 在理想相機＋偏差下的預測（抓取容差＋放置誤差 |b_∥|）
    th = []
    ideal = {r["seed"]: r for r in res["ideal"]["scripted"]}
    for b in BIAS:
        cond = f"bias{int(b * 1e3)}"
        for r in res[cond]["scripted"]:
            bb = np.asarray(r["b"])
            u = np.array([np.cos(r["fyaw_close"]), np.sin(r["fyaw_close"])])
            b_perp = float(abs(bb @ u))
            e_par = P.bias_place_error(bb, r["fyaw_close"])
            grasp_ok = b_perp < P.capture_halfwidth(r["w_true"])
            e_pred = 1e3 * e_par + (ideal[r["seed"]]["acc_mm"] or 0.0)
            pred = bool(ideal[r["seed"]]["success"] and grasp_ok and e_pred < 20.0)
            th.append({"level": b, "seed": r["seed"], "b_perp_mm": 1e3 * b_perp, "b_par_mm": 1e3 * e_par,
                       "cap_mm": 1e3 * P.capture_halfwidth(r["w_true"]), "pred": pred, "actual": bool(r["success"]),
                       "acc_mm": r["acc_mm"], "e_pred_mm": e_pred})
    tp = sum(t["pred"] and t["actual"] for t in th)
    tn = sum((not t["pred"]) and (not t["actual"]) for t in th)
    fp = sum(t["pred"] and not t["actual"] for t in th)
    fn = sum((not t["pred"]) and t["actual"] for t in th)
    ok = [t for t in th if t["actual"] and t["acc_mm"] is not None]
    resid = [t["acc_mm"] - t["e_pred_mm"] for t in ok]
    A["theory"] = {"rows": th, "tp": tp, "tn": tn, "fp": fp, "fn": fn, "agree": (tp + tn) / len(th),
                   "acc_resid_med": _q(resid, 50), "acc_resid_p95": _q(np.abs(resid), 95),
                   "by_level": {b: {"pred": float(np.mean([t["pred"] for t in th if t["level"] == b])),
                                    "actual": float(np.mean([t["actual"] for t in th if t["level"] == b]))}
                                for b in BIAS}}
    # 靜態精度
    for key, rows in M["static"].items():
        f_ = [r for r in rows if r["found"]]
        clean = [r for r in f_ if not r["partial"]]
        ex = np.array([r["ex"] for r in clean])
        ey = np.array([r["ey"] for r in clean])
        exy = np.hypot(ex, ey)
        yaw = np.array([abs(r["eyaw"]) for r in clean if r["L"] - r["w"] > 0.008])
        px = float(np.mean([r["px_mm"] for r in clean])) if clean else None

        def f(x, fn):
            x = np.asarray(x, float)
            return float(fn(x)) if x.size > 1 else None

        A["static"][key] = {
            "n": len(rows), "none": len(rows) - len(f_), "partial": sum(r["partial"] for r in f_),
            "clean": len(clean), "ex_mean": f(ex, np.mean), "ey_mean": f(ey, np.mean),
            "ex_std": f(ex, lambda x: x.std(ddof=1)), "ey_std": f(ey, lambda x: x.std(ddof=1)),
            "exy_p95": _q(exy, 95), "exy_max": f(exy, np.max), "yaw_p95": _q(yaw, 95), "yaw_max": f(yaw, np.max),
            "eL_mean": f([r["eL"] for r in clean], np.mean), "eL_std": f([r["eL"] for r in clean], np.std),
            "ew_mean": f([r["ew"] for r in clean], np.mean), "ew_std": f([r["ew"] for r in clean], np.std),
            "eh_mean": f([r["eh"] for r in clean], np.mean), "eh_std": f([r["eh"] for r in clean], np.std),
            "px_mm": px, "theory_center_sigma": P.quantization_model(px)["center_sigma"] if px else None,
            "partial_exy_med": _q([np.hypot(r["ex"], r["ey"]) for r in f_ if r["partial"]], 50),
            "partial_exy_p95": _q([np.hypot(r["ex"], r["ey"]) for r in f_ if r["partial"]], 95)}
    # 與 T207a（同模型、同情境、同 DR 環境）的逐回合一致性
    t207 = DATA / "2026-12-02_T207a.json"
    if t207.exists():
        T = json.loads(t207.read_text())
        rp = T.get("results", {}).get("randplace", {})
        cons = {}
        for n, rr in res["gt"].items():
            if n in rp:
                old = {r["seed"]: r["success"] for r in rp[n]}
                cons[n] = int(sum(old.get(r["seed"]) == r["success"] for r in rr))
        A["t207a_consistency"] = cons
    return A


def main():
    if "--analyse" in sys.argv:
        M = json.loads((DATA / f"{TAG}.json").read_text())
    else:
        M = evaluate()
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / f"{TAG}.json").write_text(json.dumps(M))
    A = analyse(M)
    A["runtime_s"] = M["runtime_s"]
    (DATA / f"{TAG}_summary.json").write_text(json.dumps(A, indent=1, default=float))
    print(json.dumps({c: {g: round(v["mean"], 3) for g, v in G.items()} for c, G in A["groups"].items()}, indent=1))


if __name__ == "__main__":
    main()
