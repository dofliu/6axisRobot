"""T302b 感知誤差訓練補強：評估與統計（同 T302a 的 200 個測試情境：種子 1000–1199，T205 DR 測試環境）。

兩個階段：
1. `--fidelity`（第一輪，不需新模型）：驗證不渲染的誤差模型（`ModelCamera`）能否代表渲染相機——
   * T205 DR s0–s2 與腳本 FSM 在 model0（誤差模型、無標定偏差）下的成功率，與 T302a 的 cam（渲染 RGB-D、預拍）逐情境比較；
   * 遮擋模型：cam 回合每張（非預拍、非持握）影像同時記錄渲染偵測器的 partial／看不到與射線遮擋判定
     （T205 DR s0、s2 與腳本，各 50 情境），計算一致率；這些 cam 回合同時與 T302a 逐回合比對（重現檢查）。
2. 預設（第二輪訓練後）：percept（sac_percept_s0–s2，誤差模型環境從頭訓練）在
   gt／cam／model0／bias10 下評估（非對稱組 sac_percept_asym_s0 第一輪後未續訓，只列訓練紀錄）；old（T205 DR s0–s2，等預算對照）的 gt/cam/bias10 取自 T302a JSON、model0 取自 fidelity JSON。
   統計：Wilson 區間、種子平均 ± 標準差與 t 區間、Welch（percept vs old）、同種子編號配對 McNemar、
   情境層級的落差變化檢定 d_i = (gt − cam)_percept − (gt − cam)_old（Wilcoxon＋t）。

PYTHONPATH=. python3 scripts/t302b_report.py --fidelity            # 第一輪：誤差模型保真度（4 行程）
PYTHONPATH=. python3 scripts/t302b_report.py                       # 第二輪：完整評估（4 行程）
PYTHONPATH=. python3 scripts/t302b_report.py [--fidelity] --analyse  # 只由既有 JSON 重算統計
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import perception as P  # noqa: E402
from sixaxis.rltrain import MODELS  # noqa: E402
from sixaxis.stats import seed_summary, welch, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
TAG = "2026-12-06_T302b"  # 第一輪（誤差模型保真度）
FID = DATA / f"{TAG}_fidelity.json"
TAG2 = "2026-12-07_T302b"  # 第二輪後的完整評估
T302A = DATA / "2026-12-06_T302.json"
CHUNK = 25
OLD = ["sac_rand_demo_s0", "sac_rand_demo_s1", "sac_rand_demo_s2"]
PER = ["sac_percept_s0", "sac_percept_s1", "sac_percept_s2"]
ASYM = ["sac_percept_asym_s0"]
GROUPS = {"old": OLD, "percept": PER}
NEW = PER  # 非對稱組第一輪後不續訓、存檔未提交 → 只列訓練紀錄，不做 200 情境評估
CONDS = {
    "gt": {"mode": None},
    "cam": {"mode": "camera", "kw": {"prelook": True}},
    "model0": {"mode": "model", "level": 0.0, "kw": {"prelook": True}},
    "bias10": {"mode": "bias", "level": 0.01},
}
PROBE = {"names": ["sac_rand_demo_s0", "sac_rand_demo_s2", "scripted"], "seeds": C.SEEDS[:50]}
KEEP = ("seed", "success", "collision", "t_cycle", "acc_mm", "tau_max", "tau_max_cycle", "E_cycle", "E_ep",
        "E_joint_cycle", "ms_mean", "ms_max", "compute_s", "wall_s", "steps", "e0_xy", "eclose_xy", "eclose_yaw",
        "closed", "k_close", "src0", "src_frac", "exy_mean", "exy_max", "cam_frames", "cam_clean", "cam_partial",
        "cam_none", "cam_hand_steps", "occ_frames", "occ_real", "occ_model", "occ_tp", "occ_fn", "occ_fp")
COST = {"camera": 4.5, "bias": 1.0, "model": 1.2, None: 1.0}


def _occlusion_probe(env, hook):
    """包住渲染相機的 detect：每張（非預拍、非持握）影像同時記錄渲染偵測器的 partial／看不到
    與射線遮擋模型的判定。"""
    mc = P.ModelCamera(env, noise=False)
    orig = hook.cam.detect
    rec = []

    def detect(cid, rid, out=None, hide=False):
        d = orig(cid, rid, out, hide)
        if not hide and not P.ObjectEstimator.holding(env):
            rec.append((d is None or d.partial, mc.occluded(cid, rid)))
        return d

    hook.cam.detect = detect
    return rec


def _job(args):
    cond, name, seeds = args
    import torch

    torch.set_num_threads(1)
    c = CONDS[cond]
    rec = None
    if c["mode"] is None:
        env, pol = C.make("randplace", name)
        hook = None
    else:
        env, pol, hook = P.make(name, c["mode"], c.get("level", 0.0), **c.get("kw", {}))
        if c["mode"] == "camera":
            rec = _occlusion_probe(env, hook)
    out = []
    for s in seeds:
        n0 = len(rec) if rec is not None else 0
        r = C.run_compare_episode("randplace", env, pol, s) if hook is None else \
            P.run_perception_episode(env, pol, hook, s)
        if rec is not None:
            a = np.array(rec[n0:], bool).reshape(-1, 2)
            r.update(occ_frames=len(a), occ_real=int(a[:, 0].sum()), occ_model=int(a[:, 1].sum()),
                     occ_tp=int((a[:, 0] & a[:, 1]).sum()), occ_fn=int((a[:, 0] & ~a[:, 1]).sum()),
                     occ_fp=int((~a[:, 0] & a[:, 1]).sum()))
        out.append({k: r.get(k) for k in KEEP})
    env.close()
    return cond, name, out


def _run(jobs):
    t0 = time.time()
    jobs = [j for _, j in sorted(jobs, key=lambda x: -x[0])]
    res: dict = {}
    with Pool(4) as pool:
        done = 0
        for cond, name, out in pool.imap_unordered(_job, jobs, chunksize=1):
            res.setdefault(cond, {}).setdefault(name, []).extend(out)
            done += 1
            if done % 10 == 0:
                print(f"{time.time() - t0:7.1f}s {done}/{len(jobs)}", flush=True)
    for cond in res:
        for name in res[cond]:
            res[cond][name].sort(key=lambda r: r["seed"])
    return res, time.time() - t0


def evaluate_fidelity():
    jobs = []
    for name in ["scripted", *OLD]:
        for i in range(0, len(C.SEEDS), CHUNK):
            jobs.append((COST["model"], ("model0", name, C.SEEDS[i:i + CHUNK])))
    for name in PROBE["names"]:
        for i in range(0, len(PROBE["seeds"]), CHUNK):
            jobs.append((COST["camera"], ("cam", name, PROBE["seeds"][i:i + CHUNK])))
    res, rt = _run(jobs)
    return {"tag": TAG + "_fidelity", "results": res, "runtime_s": rt}


def evaluate():
    jobs = []
    for cond, c in CONDS.items():
        for name in NEW:
            for i in range(0, len(C.SEEDS), CHUNK):
                jobs.append((COST[c["mode"]], (cond, name, C.SEEDS[i:i + CHUNK])))
    res, rt = _run(jobs)
    return {"tag": TAG2, "seeds": [C.SEEDS[0], C.SEEDS[-1]], "conds": CONDS, "results": res, "runtime_s": rt}


# ---------------------------------------------------------------- 分析
def _q(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def _succ(rr):
    return {r["seed"]: bool(r["success"]) for r in rr}


def _occ_total(rows):
    tot = {k: int(sum(r[k] for r in rows)) for k in ("occ_frames", "occ_real", "occ_model", "occ_tp", "occ_fn",
                                                     "occ_fp")}
    n = max(tot["occ_frames"], 1)
    tot.update(agree=(tot["occ_frames"] - tot["occ_fn"] - tot["occ_fp"]) / n,
               recall=tot["occ_tp"] / max(tot["occ_real"], 1), precision=tot["occ_tp"] / max(tot["occ_model"], 1),
               real_frac=tot["occ_real"] / n, episodes=len(rows))
    return tot


def analyse_fidelity(F):
    res = F["results"]
    old = json.loads(T302A.read_text())["results"]
    A = {"model0": {}, "vs_cam": {}, "occlusion": {}, "repro": {}, "errors": {}}
    for n, rr in res["model0"].items():
        A["model0"][n] = C.summarize(rr)
        a, b = _succ(old["cam"][n]), _succ(rr)
        ss = sorted(b)
        A["vs_cam"][n] = {"cam": float(np.mean([a[s] for s in ss])), "model0": float(np.mean([b[s] for s in ss])),
                          "same": int(sum(a[s] == b[s] for s in ss)), "n": len(ss),
                          "mcnemar": C.mcnemar_exact([a[s] for s in ss], [b[s] for s in ss])}
        g = _succ(old["gt"][n])
        A["vs_cam"][n]["gt"] = float(np.mean([g[s] for s in ss]))
        A["vs_cam"][n]["mcnemar_vs_gt"] = C.mcnemar_exact([g[s] for s in ss], [b[s] for s in ss])
        ex = [r["eclose_xy"] for r in rr if r.get("closed")]
        A["errors"][n] = {"n_closed": len(ex), "exy_med": _q(ex, 50), "exy_p95": _q(ex, 95),
                          "frac_gt5": float(np.mean(np.array(ex) > 5)) if ex else None}
    rates = [A["model0"][n]["success_rate"] for n in OLD]
    A["old_group"] = {"model0": seed_summary(rates), "cam": seed_summary([A["vs_cam"][n]["cam"] for n in OLD]),
                      "gt": seed_summary([A["vs_cam"][n]["gt"] for n in OLD])}
    a, b = [], []
    for n in OLD:
        ca, mb = _succ(old["cam"][n]), _succ(res["model0"][n])
        a += [ca[s] for s in sorted(mb)]
        b += [mb[s] for s in sorted(mb)]
    A["old_group"]["mcnemar_cam_vs_model0"] = C.mcnemar_exact(a, b)
    for n, rr in res["cam"].items():
        A["occlusion"][n] = _occ_total(rr)
        ref = {r["seed"]: r for r in old["cam"][n]}
        A["repro"][n] = {"n": len(rr), "same_success": int(sum(r["success"] == ref[r["seed"]]["success"] for r in rr)),
                         "max_dacc_mm": float(max(abs((r["acc_mm"] or 0) - (ref[r["seed"]]["acc_mm"] or 0))
                                                  for r in rr)),
                         "max_dtcycle": float(max(abs((r["t_cycle"] or 0) - (ref[r["seed"]]["t_cycle"] or 0))
                                                  for r in rr))}
    A["occlusion"]["all"] = _occ_total([r for rr in res["cam"].values() for r in rr])
    return A


def _gap_test(res, X, Y, a="gt", b="cam"):
    """情境層級的落差變化檢定：d_i = (a_X − b_X)_i − (a_Y − b_Y)_i（成功 = 1），X_k 對 Y_k 配對、3 種子合併
    600 個情境；平均 d = (X 的落差) − (Y 的落差)。Wilcoxon 符號等級（非零差）＋單樣本 t；95 % t 區間。"""
    d = []
    for x, y in zip(X, Y, strict=True):
        ax, bx, ay, by = (_succ(res[c][n]) for c, n in ((a, x), (b, x), (a, y), (b, y)))
        d += [(ax[s] - bx[s]) - (ay[s] - by[s]) for s in sorted(ax)]
    d = np.array(d, float)
    sd = d.std(ddof=1)
    h = float(stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d)))
    pt = float(stats.ttest_1samp(d, 0.0).pvalue) if sd > 0 else float("nan")
    pw = float(stats.wilcoxon(d[d != 0]).pvalue) if np.any(d != 0) else 1.0
    return {"n": len(d), "mean": float(d.mean()), "ci": (float(d.mean() - h), float(d.mean() + h)), "p_t": pt,
            "p_wilcoxon": pw, "n_nonzero": int(np.sum(d != 0))}


def _pooled_mcnemar(res, cond, X, Y):
    a, b, per = [], [], {}
    for x, y in zip(X, Y, strict=True):
        sx, sy = _succ(res[cond][x]), _succ(res[cond][y])
        ss = sorted(sx)
        per[f"{x}|{y}"] = C.mcnemar_exact([sx[s] for s in ss], [sy[s] for s in ss])
        a += [sx[s] for s in ss]
        b += [sy[s] for s in ss]
    return {"pooled": C.mcnemar_exact(a, b), "per_seed": per}


FROZEN_MM = 5.0  # 估測誤差門檻：靜態相機誤差每軸 σ ≈ 0.25 mm，> 5 mm 只會來自「物件在看不到時被移動、估測凍結」


def _failure(rows):
    """相機條件的回合分類（依閉合前一步的估測誤差 eclose_xy；從未閉合時為回合末）：成功／失敗且抓取依據的估測
    誤差 > 5 mm（推到物件、估測凍結）／失敗且從未閉合夾爪／其他失敗。另計估測凍結的比例與條件成功率。
    （全程最大誤差 exy_max 不能當凍結判據：相機條件成功回合中 89 % 也超過 5 mm；抽樣 DR s2 × 種子 1000–1011
    （model0）有 10/12 回合最大值出現在閉合之後、7/12 在放開後（估測來源 released、物件落定前不更新）。）"""
    n = len(rows)
    ok = np.array([bool(r["success"]) for r in rows])
    fz = np.array([(r.get("eclose_xy") or 0.0) > FROZEN_MM for r in rows])
    closed = np.array([bool(r.get("closed")) for r in rows])
    return {"n": n, "success": float(ok.mean()), "fail_frozen": float(np.mean(~ok & fz)),
            "fail_noclose": float(np.mean(~ok & ~fz & ~closed)), "fail_other": float(np.mean(~ok & ~fz & closed)),
            "frozen": float(fz.mean()), "k_frozen": int(fz.sum()),
            "succ_given_frozen": float(ok[fz].mean()) if fz.any() else None,
            "succ_given_clean": float(ok[~fz].mean()) if (~fz).any() else None,
            "exy_max_gt5": float(np.mean([(r.get("exy_max") or 0.0) > FROZEN_MM for r in rows]))}


def _logit(p, n):
    """經驗 logit（Haldane–Anscombe ½ 修正，避免 0 % / 100 %）。"""
    k = p * n
    return float(np.log((k + 0.5) / (n - k + 0.5)))


def _relative(res, groups, a="gt", conds=("cam", "model0", "bias10")):
    """落差的尺度問題（基準率效應）：成功率低的策略，絕對落差的上限也小。另以三種尺度比較：
    * 比值 b/a（保留比例）；* logit 落差 logit(a) − logit(b)（對數勝算比）；
    * 條件保留率 P(b 成 | a 成) 與救回率 P(b 成 | a 敗)（逐情境配對）。種子層級 Welch。"""
    out = {}
    for b in conds:
        per, G = {}, {}
        for g, ns in groups.items():
            ratio, lg, keep, resc = [], [], [], []
            for n in ns:
                sa, sb = _succ(res[a][n]), _succ(res[b][n])
                ss = sorted(sa)
                xa = np.array([sa[s] for s in ss])
                xb = np.array([sb[s] for s in ss])
                pa, pb = xa.mean(), xb.mean()
                per[n] = {"a": float(pa), "b": float(pb), "ratio": float(pb / pa) if pa > 0 else None,
                          "logit_gap": _logit(pa, len(ss)) - _logit(pb, len(ss)),
                          "keep": float(xb[xa].mean()) if xa.any() else None,
                          "rescue": float(xb[~xa].mean()) if (~xa).any() else None,
                          "k_a": int(xa.sum()), "k_keep": int((xa & xb).sum()), "k_rescue": int((~xa & xb).sum())}
                ratio.append(per[n]["ratio"])
                lg.append(per[n]["logit_gap"])
                keep.append(per[n]["keep"])
                resc.append(per[n]["rescue"])
            G[g] = {"ratio": seed_summary(ratio), "logit_gap": seed_summary(lg), "keep": seed_summary(keep),
                    "rescue": seed_summary(resc)}
        X, Y = list(groups)[1], list(groups)[0]  # percept vs old
        out[b] = {"per_model": per, "groups": G,
                  "welch": {m: welch(G[X][m]["values"], G[Y][m]["values"])
                            for m in ("ratio", "logit_gap", "keep", "rescue")}}
    return out


def _training(names):
    out = {}
    for n in names:
        p = MODELS / f"{n}_log.json"
        if not p.exists():
            continue
        L = json.loads(p.read_text())
        c = L["curve"]
        out[n] = {"timesteps": L["timesteps"], "wall_s": L["wall_s"], "task": L["task"],
                  "env_kwargs": L.get("env_kwargs"), "demo": L.get("demo"), "best_success": L["best"]["success_rate"],
                  "best_timesteps": L["best"]["timesteps"], "last_success": c[-1]["success_rate"],
                  "last5_mean": float(np.mean([x["success_rate"] for x in c[-5:]])),
                  "curve": [(x["timesteps"], x["wall_s"], x["success_rate"], x["return_mean"]) for x in c]}
    return out


def analyse(M, F):
    res = {k: dict(v) for k, v in M["results"].items()}
    old = json.loads(T302A.read_text())["results"]
    for cond in ("gt", "cam", "bias10"):
        for n in OLD:
            res[cond][n] = old[cond][n]
    for n in OLD:
        res["model0"][n] = F["results"]["model0"][n]
    A = {"summary": {}, "groups": {}, "gap": {}, "welch": {}, "mcnemar": {}, "gap_test": {}, "within": {},
         "errors": {}}
    for cond, by in res.items():
        A["summary"][cond] = {n: C.summarize(rr) for n, rr in by.items()}
        A["groups"][cond] = {}
        for g, ns in GROUPS.items():
            rates = [A["summary"][cond][n]["success_rate"] for n in ns]
            k = sum(A["summary"][cond][n]["k"] for n in ns)
            nn = sum(A["summary"][cond][n]["n"] for n in ns)
            A["groups"][cond][g] = {"rates": rates, "seed": seed_summary(rates), "pooled_wilson": wilson(int(k), nn),
                                    "k": int(k), "n": nn}
    sc = A["summary"]
    for key, (a, b) in {"gt-cam": ("gt", "cam"), "gt-model0": ("gt", "model0"), "gt-bias10": ("gt", "bias10")}.items():
        A["gap"][key] = {g: seed_summary([sc[a][n]["success_rate"] - sc[b][n]["success_rate"] for n in ns])
                         for g, ns in GROUPS.items()}
        A["welch"][key] = welch(A["gap"][key]["percept"]["values"], A["gap"][key]["old"]["values"])
    for cond in CONDS:
        A["welch"][cond] = welch(*[[sc[cond][n]["success_rate"] for n in GROUPS[g]] for g in ("percept", "old")])
        A["mcnemar"][cond] = _pooled_mcnemar(res, cond, OLD, PER)
    for b in ("cam", "model0", "bias10"):
        A["gap_test"][f"gt-{b}"] = _gap_test(res, PER, OLD, "gt", b)
        A["within"][b] = {}
        for n in [*OLD, *NEW]:
            g, c = _succ(res["gt"][n]), _succ(res[b][n])
            ss = sorted(g)
            A["within"][b][n] = C.mcnemar_exact([g[s] for s in ss], [c[s] for s in ss])
    for cond in ("cam", "model0"):
        A["errors"][cond] = {}
        for g, ns in GROUPS.items():
            rr = [r for n in ns for r in res[cond][n] if r.get("closed")]
            ex = [r["eclose_xy"] for r in rr]
            A["errors"][cond][g] = {"n_closed": len(rr), "exy_med": _q(ex, 50), "exy_p95": _q(ex, 95),
                                    "frac_gt5": float(np.mean(np.array(ex) > 5)) if ex else None}
    A["relative"] = _relative(res, GROUPS)
    # 誤差模型保真度在新策略的狀態分布下是否仍成立：cam（渲染）vs model0（誤差模型），各組種子合併配對 McNemar
    A["cam_vs_model0"] = {}
    for g, ns in GROUPS.items():
        a, b = [], []
        for n in ns:
            sc, sm = _succ(res["cam"][n]), _succ(res["model0"][n])
            a += [sc[s] for s in sorted(sc)]
            b += [sm[s] for s in sorted(sc)]
        A["cam_vs_model0"][g] = C.mcnemar_exact(a, b)
    A["failure_cam"] = {n: _failure(res["cam"][n]) for n in [*OLD, *NEW]}
    A["failure_cam_groups"] = {g: _failure([r for n in ns for r in res["cam"][n]]) for g, ns in GROUPS.items()}
    A["occlusion_new"] = _occ_total([r for n in NEW for r in M["results"]["cam"][n]])
    A["training"] = _training([*NEW, *ASYM, *OLD])
    return A


def main():
    fid = "--fidelity" in sys.argv
    path = FID if fid else DATA / f"{TAG2}.json"
    if "--analyse" in sys.argv:
        M = json.loads(path.read_text())
    else:
        M = evaluate_fidelity() if fid else evaluate()
        DATA.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(M))
    if fid:
        A = analyse_fidelity(M)
        A["training"] = _training([*NEW, *ASYM, *OLD])
    else:
        A = analyse(M, json.loads(FID.read_text()))
    A["runtime_s"] = M["runtime_s"]
    out = path.with_name(path.stem + "_summary.json")
    out.write_text(json.dumps(A, indent=1, default=float))
    if fid:
        print(json.dumps({k: A[k] for k in ("vs_cam", "old_group", "occlusion", "repro")}, indent=1, default=float))
    else:
        print(json.dumps({c: {g: (round(v["seed"]["mean"], 3), v["seed"]["std"] and round(v["seed"]["std"], 3))
                              for g, v in G.items()} for c, G in A["groups"].items()}, indent=1))
        print("gap_test", json.dumps(A["gap_test"], indent=1), "\nwelch", A["welch"])


if __name__ == "__main__":
    main()
