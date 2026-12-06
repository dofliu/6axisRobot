"""QA 抽查重現（2026-12-06）：T208d 主動判斷整合（保留種子＋逐回合重現）與 T302a 感知閉環子集。

* T208d 保留種子 12–22（報告 §8 限制 1 建議）：6 情境 × {T208a 原樣, 整合} × 11 ＝ 132 回合。
  觸發序號分層 nth = (seed − 1) mod N + 1，種子 12–22 與 1–11 打到相同的閉合/張開/抬升事件序號，
  但工作站情境（物件擺放）與故障參數（D、δ、d，亂數 [seed, 301, i]）不同 → 檢查第一輪後加入的三項修正是否對評估種子過擬合。
* T208d 逐回合重現：整合版 6 情境 × 種子 1–3 ＝ 18 回合，比對 data/2026-12-06_T208d.json 的 outcome／makespan／警報序列。
* T302a 子集：經 `scripts/t302_report._job`（同一 PerceptionHook／run_perception_episode 路徑）重跑
  cam（腳本、DR s0、無 DR s2）、bias10（DR s1）、cam_live（腳本）× 種子 1000–1024 ＝ 125 回合，
  比對 success／acc_mm／eclose_xy／cam_frames（報告 JSON 取 6 位有效數字）。

PYTHONPATH=.:scripts python3 scripts/qa_t4_repro.py [procs]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t208d_report as RD  # noqa: E402
import t302_report as RP  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REF_D = ROOT / "data" / "2026-12-06_T208d.json"
REF_P = ROOT / "docs" / "test-reports" / "data" / "2026-12-06_T302.json"
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-06_T4_repro.json"
RAW = Path(os.environ.get("QA_RAW", "/nonexistent/qa_t4_raw.json"))  # 可選：原始結果快取
HOLD = list(range(12, 23))
REPRO_D = [1, 2, 3]
SEEDS_P = list(range(1000, 1025))
JOBS_P = [("cam", "scripted"), ("cam", "sac_rand_demo_s0"), ("cam", "sac_rand_nodr_demo_s2"),
          ("bias10", "sac_rand_demo_s1"), ("cam_live", "scripted")]
TRANSIENT = ("no_close_tr", "drop", "no_open_tr", "move")


def _job(j):
    kind, args = j
    if kind == "P":
        return kind, RP._job(args)
    return kind, RD._job(args)


def _js(x):
    return json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _rel(a, b):
    if a is None or b is None:
        return 0.0 if a is b else math.inf
    a, b = float(a), float(b)
    if math.isnan(a) and math.isnan(b):
        return 0.0
    return abs(a - b) / max(abs(b), 1e-9)


def _alarm_seq(r):
    return [(a.get("kind"), round(float(a.get("t", 0.0)), 6)) for a in r.get("alarms", [])]


def _wilson(k, n, z=1.959964):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def main(procs: int = 4):
    jobs = [("D", (sc, g, s)) for s in HOLD for sc in RD.SCEN for g in RD.METHODS]
    jobs += [("D", (sc, True, s)) for s in REPRO_D for sc in RD.SCEN]
    # 可能跑到 300 s 上限的（基準永久故障）先跑
    jobs.sort(key=lambda j: (j[1][0] != "no_close_perm" or j[1][1], j[1][2]))
    jobs += [("P", (c, n, SEEDS_P)) for c, n in JOBS_P]
    t0 = time.time()
    if RAW.exists():
        res = json.loads(RAW.read_text())
    else:
        with Pool(procs) as pool:
            res = []
            for k, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
                res.append(_js(r))
                print(k + 1, len(jobs), round(time.time() - t0), flush=True)
        if RAW.parent.exists():
            RAW.write_text(json.dumps(res))
    wall = time.time() - t0

    # ------------------------------------------------ T208d 逐回合重現
    refd = json.loads(REF_D.read_text(encoding="utf-8"))
    refidx = {(r["scenario"], r["guard"], r["seed"]): r for r in refd["runs"]}
    drun = [r for kind, r in res if kind == "D"]
    rep = [r for r in drun if r["seed"] in REPRO_D]
    hold = [r for r in drun if r["seed"] in HOLD]
    rep_rows, n_same, max_rel = [], 0, 0.0
    for r in sorted(rep, key=lambda r: (r["scenario"], r["seed"])):
        o = refidx[(r["scenario"], True, r["seed"])]
        same = (r["outcome"] == o["outcome"] and r["n_correct"] == o["n_correct"]
                and _alarm_seq(r) == _alarm_seq(o) and len(r["recoveries"]) == len(o["recoveries"]))
        rel = _rel(r["makespan"], o["makespan"])
        max_rel = max(max_rel, rel)
        n_same += same
        rep_rows.append({"scenario": r["scenario"], "seed": r["seed"], "outcome": r["outcome"],
                         "ref_outcome": o["outcome"], "makespan": r["makespan"], "ref_makespan": o["makespan"],
                         "same": same})

    # ------------------------------------------------ T208d 保留種子統計
    tab = {}
    for sc in RD.SCEN:
        for g in RD.METHODS:
            rs = [r for r in hold if r["scenario"] == sc and r["guard"] == g]
            cnt = {k: sum(r["outcome"] == k for r in rs) for k in ("success", "escalated", "halted", "silent")}
            cnt["exception"] = sum("exception" in r for r in rs)
            cnt["n"] = len(rs)
            cnt["correct"] = sum(r.get("n_correct", 0) for r in rs)
            cnt["items"] = sum(r.get("n_items", 7) for r in rs)
            tab[f"{sc}|{'guard' if g else 'bt'}"] = cnt
    agg = {}
    for g in RD.METHODS:
        rs = [r for r in hold if r["scenario"] in TRANSIENT and r["guard"] == g]
        k = sum(r["outcome"] == "success" for r in rs)
        agg["guard" if g else "bt"] = {
            "n": len(rs), "success": k, "wilson": _wilson(k, len(rs)),
            "escalated": sum(r["outcome"] == "escalated" for r in rs),
            "halted": sum(r["outcome"] == "halted" for r in rs),
            "silent": sum(r["outcome"] == "silent" for r in rs),
            "correct": sum(r.get("n_correct", 0) for r in rs), "items": sum(r.get("n_items", 7) for r in rs)}
    # 配對 McNemar（同 seed、同情境）
    idx = {(r["scenario"], r["guard"], r["seed"]): r for r in hold}
    n01 = n10 = 0
    for sc in TRANSIENT:
        for s in HOLD:
            a = idx[(sc, False, s)]["outcome"] == "success"
            b = idx[(sc, True, s)]["outcome"] == "success"
            n01 += (not a) and b
            n10 += a and (not b)
    nn = n01 + n10
    p_mc = min(1.0, 2 * sum(math.comb(nn, i) for i in range(0, min(n01, n10) + 1)) / 2 ** nn) if nn else 1.0
    # 理論：no_close 重試次數、no_open 等待（整合版）
    from sixaxis.guard import open_wait, reclose_needed

    # 與 scripts/t208d_analyse.py 同定義：no_close 警報數 = reclose_needed(D)、wait_open.waited = open_wait(D)
    th = {"no_close": [0, 0, []], "no_open": [0, 0, []]}
    for r in hold:
        if not r["guard"] or not r.get("faults") or not r["faults"][0].get("fired"):
            continue
        f = r["faults"][0]
        if r["scenario"] == "no_close_tr":
            n = len([a for a in r["alarms"] if a["kind"] == "no_close"])
            th["no_close"][1] += 1
            th["no_close"][0] += int(n == reclose_needed(f["duration"]))
            th["no_close"][2].append((f["duration"], n, reclose_needed(f["duration"])))
        if r["scenario"] == "no_open_tr":
            w_ = [x["waited"] for x in r["recoveries"] if x["kind"] == "wait_open"]
            w = w_[0] if w_ else 0.0
            th["no_open"][1] += 1
            th["no_open"][0] += int(abs(w - open_wait(f["duration"])) < 1e-6)
            th["no_open"][2].append((f["duration"], w, open_wait(f["duration"])))
    false_alarm_nom = sum(len(r["alarms"]) for r in hold if r["guard"] and r["scenario"] == "nominal")
    nom_same = sum(idx[("nominal", False, s)]["makespan"] == idx[("nominal", True, s)]["makespan"] for s in HOLD)

    # ------------------------------------------------ T302a 子集
    refp = json.loads(REF_P.read_text(encoding="utf-8"))["results"]
    prow = []
    for kind, payload in res:
        if kind != "P":
            continue
        cond, name, out = payload
        ref = {r["seed"]: r for r in refp[cond][name]}
        n_ok, mx = 0, {"acc_mm": 0.0, "eclose_xy": 0.0, "t_cycle": 0.0}
        n_frames = 0
        for r in out:
            o = ref[r["seed"]]
            n_ok += (bool(r["success"]) == bool(o["success"]))
            n_frames += (r.get("cam_frames") == o.get("cam_frames"))
            for k in mx:
                mx[k] = max(mx[k], _rel(r.get(k), o.get(k)))
        prow.append({"cond": cond, "name": name, "n": len(out), "success_same": n_ok, "frames_same": n_frames,
                     "success_rate": sum(bool(r["success"]) for r in out) / len(out),
                     "ref_rate": sum(bool(ref[r["seed"]]["success"]) for r in out) / len(out),
                     "max_rel": mx})

    M = {"wall_s": wall, "procs": procs,
         "t208d_repro": {"n": len(rep_rows), "same": n_same, "max_rel_makespan": max_rel, "rows": rep_rows},
         "t208d_holdout": {"seeds": HOLD, "table": tab, "transient": agg,
                           "mcnemar": {"n01": n01, "n10": n10, "p": p_mc}, "theory": th,
                           "nominal_alarms": false_alarm_nom, "nominal_makespan_bit_same": nom_same,
                           "runs": [{k: r.get(k) for k in ("scenario", "guard", "seed", "outcome", "n_correct",
                                                         "makespan", "operator", "faults", "exception")}
                                    for r in sorted(hold, key=lambda r: (r["scenario"], r["guard"], r["seed"]))]},
         "t302a": prow}
    OUT.write_text(json.dumps(_js(M), ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in M.items() if k != "t208d_holdout"}, ensure_ascii=False, indent=1,
                     default=str)[:4000])
    print(json.dumps({k: M["t208d_holdout"][k] for k in ("table", "transient", "mcnemar", "theory",
                                                         "nominal_alarms", "nominal_makespan_bit_same")},
                     ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
