"""T208d 分析：data/<TAG>.json → data/<TAG>_summary.json（＋印出報告用表格）。

用法：PYTHONPATH=. python3 scripts/t208d_analyse.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from sixaxis.compare import mcnemar_exact
from sixaxis.guard import open_wait, reclose_needed
from sixaxis.stats import wilson

TAG = "2026-12-06_T208d"
DATA = Path("data")
SCEN = ("nominal", "no_close_tr", "no_close_perm", "drop", "no_open_tr", "move")
OUTS = ("success", "escalated", "halted", "silent")
ALARM_OF = {"no_close": ("no_close",), "no_open": ("no_open",), "drop": ("lost", "pick_fail"),
            "move": ("pick_fail", "lost")}


def _f(x, n=1):
    return f"{x:.{n}f}"


def main():
    D = json.load(open(DATA / f"{TAG}.json"))
    runs = [r for r in D["runs"] if "exception" not in r]
    exc = [r for r in D["runs"] if "exception" in r]
    out: dict = {"n_runs": len(D["runs"]), "n_exceptions": len(exc), "wall_total": D["wall_total"], "cells": {}}
    by = {(r["scenario"], r["guard"], r["seed"]): r for r in runs}
    seeds = sorted({r["seed"] for r in runs})
    # ---------------------------------------------------------------- 每格統計
    rows = []
    for sc in SCEN:
        for g in (False, True):
            rr = [r for r in runs if r["scenario"] == sc and r["guard"] == g]
            n = len(rr)
            cnt = Counter(r["outcome"] for r in rr)
            k = cnt["success"]
            lo, hi = wilson(k, n)
            ok_ms = [r["makespan"] for r in rr if r["outcome"] == "success"]
            nom = [by.get(("nominal", True, r["seed"])) for r in rr]
            ovh = [r["makespan"] - b["makespan"] for r, b in zip(rr, nom, strict=True)
                   if b is not None and r["outcome"] == "success"]
            fired = [r for r in rr if r["faults"] and r["faults"][0]["fired"]]
            cell = {"n": n, **{o: cnt[o] for o in OUTS}, "success_rate": k / n if n else None,
                    "wilson": [lo, hi], "items_correct": float(np.mean([r["n_correct"] / r["n_items"] for r in rr])),
                    "items_correct_sum": int(sum(r["n_correct"] for r in rr)), "items_total": int(sum(r["n_items"]
                                                                                                   for r in rr)),
                    "makespan_median_success": float(np.median(ok_ms)) if ok_ms else None,
                    "overhead_median": float(np.median(ovh)) if ovh else None,
                    "overhead_max": float(np.max(ovh)) if ovh else None,
                    "n_fired": len(fired), "tree": dict(Counter(r["tree_status"] for r in rr)),
                    "operator": dict(Counter(o["why"] for r in rr for o in r["operator"])),
                    "recoveries": dict(Counter(x["kind"] for r in rr for x in r["recoveries"])),
                    "wall_mean": float(np.mean([r["wall"] for r in rr]))}
            if g and sc != "nominal":
                kinds = ALARM_OF[fired[0]["faults"][0]["kind"]] if fired else ()
                det, lat = 0, []
                for r in fired:
                    tf = r["faults"][0]["t_fire"]
                    a = [x["t"] for x in r["alarms"] if x["kind"] in kinds and x["t"] >= tf - 1e-9]
                    if a:
                        det += 1
                        lat.append(a[0] - tf)
                cell.update(detected=det, latency_ms=[float(x * 1e3) for x in lat])
            out["cells"][f"{sc}|{'guard' if g else 'bt'}"] = cell
            rows.append((sc, g, cell))
    # ---------------------------------------------------------------- 標稱一致性、誤報
    nom_id = all(by[("nominal", True, s)]["makespan"] == by[("nominal", False, s)]["makespan"] for s in seeds
                 if ("nominal", True, s) in by and ("nominal", False, s) in by)
    ref = {}
    p_ref = DATA / "2026-12-04_T208a.json"
    if p_ref.exists():
        for r in json.load(open(p_ref))["runs"]:
            if r["policy"] == "bt" and r["T_m"] == 15.0:
                ref[r["seed"]] = r["makespan"]
    same_ref = [s for s in seeds if s in ref and ("nominal", False, s) in by
                and by[("nominal", False, s)]["makespan"] == ref[s]]
    nominal_alarms = sum(len(r["alarms"]) for r in runs if r["scenario"] == "nominal" and r["guard"])
    # 故障回合中與故障無關的警報：在故障觸發之前發出者
    pre_alarms = sum(1 for r in runs if r["guard"] and r["faults"] and r["faults"][0]["fired"]
                     for a in r["alarms"] if a["t"] < r["faults"][0]["t_fire"] - 1e-9)
    out.update(nominal_identical=bool(nom_id), t208a_reproduced=f"{len(same_ref)}/{len([s for s in seeds if s in ref])}",
               nominal_alarms=nominal_alarms, pre_fault_alarms=pre_alarms)
    # ---------------------------------------------------------------- 配對：整合 vs T208a
    pairs = {}
    for sc in SCEN[1:]:
        a = [by[(sc, False, s)]["outcome"] == "success" for s in seeds]
        b = [by[(sc, True, s)]["outcome"] == "success" for s in seeds]
        pairs[sc] = mcnemar_exact(a, b)
    allf = [s_ for s_ in SCEN[1:] if s_ != "no_close_perm"]
    a = [by[(sc, False, s)]["outcome"] == "success" for sc in allf for s in seeds]
    b = [by[(sc, True, s)]["outcome"] == "success" for sc in allf for s in seeds]
    pairs["transient_all"] = mcnemar_exact(a, b)
    out["mcnemar"] = pairs
    tr = [(sc, s) for sc in allf for s in seeds]
    for g in (False, True):
        rr = [by[(sc, g, s)] for sc, s in tr]
        c = Counter(r["outcome"] for r in rr)
        k = c["success"]
        out[f"transient_{'guard' if g else 'bt'}"] = {**{o: c[o] for o in OUTS}, "n": len(rr), "success_rate": k / len(rr),
                                                      "wilson": list(wilson(k, len(rr))),
                                                      "items": int(sum(r["n_correct"] for r in rr)),
                                                      "items_total": int(sum(r["n_items"] for r in rr))}
    # ---------------------------------------------------------------- 依被打到的技能
    hit = {}
    for sc in SCEN[1:]:
        for s in seeds:
            for g in (False, True):
                r = by[(sc, g, s)]
                f = r["faults"][0]
                key = f"{sc}|{f.get('skill') or ('-' if f['fired'] else 'not_fired')}"
                h = hit.setdefault(key, {"bt": Counter(), "guard": Counter()})
                h["guard" if g else "bt"][r["outcome"]] += 1
    out["by_skill"] = {k: {m: dict(v) for m, v in h.items()} for k, h in hit.items()}
    # ---------------------------------------------------------------- 理論對照
    th = {}
    rr = [r for r in runs if r["scenario"] == "no_close_tr" and r["guard"] and r["faults"][0]["fired"]]
    agree = [len([a for a in r["alarms"] if a["kind"] == "no_close"]) == reclose_needed(r["faults"][0]["duration"])
             for r in rr]
    th["reclose"] = {"agree": int(sum(agree)), "n": len(agree),
                     "pairs": [(r["faults"][0]["duration"], len([a for a in r["alarms"] if a["kind"] == "no_close"]),
                                reclose_needed(r["faults"][0]["duration"])) for r in rr]}
    rr = [r for r in runs if r["scenario"] == "no_open_tr" and r["guard"] and r["faults"][0]["fired"]]
    pr = []
    for r in rr:
        w_ = [x["waited"] for x in r["recoveries"] if x["kind"] == "wait_open"]
        pr.append((r["faults"][0]["duration"], w_[0] if w_ else 0.0, open_wait(r["faults"][0]["duration"])))
    th["open_wait"] = {"agree": int(sum(abs(a - b) < 1e-6 for _, a, b in pr)), "n": len(pr), "pairs": pr}
    rr = [r for r in runs if r["scenario"] == "no_close_perm" and r["guard"]]
    th["perm_escalation_s"] = [o["t"] - r["faults"][0]["t_fire"] for r in rr for o in r["operator"]
                               if o["why"] == "gripper_fault"]
    out["theory"] = th
    with open(DATA / f"{TAG}_summary.json", "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    # ---------------------------------------------------------------- 印表
    print("| 情境 | 方法 | success | escalated | halted | silent | 成功率 [95% CI] | 正確物件 | 完工中位（success）| 相對標稱中位 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for sc, g, c in rows:
        ms = _f(c["makespan_median_success"]) if c["makespan_median_success"] else "–"
        ov = f"{c['overhead_median']:+.1f}" if c["overhead_median"] is not None else "–"
        print(f"| {sc} | {'整合' if g else 'T208a'} | {c['success']} | {c['escalated']} | {c['halted']} | "
              f"{c['silent']} | {c['success_rate'] * 100:.0f} % [{c['wilson'][0] * 100:.0f}, {c['wilson'][1] * 100:.0f}] | "
              f"{c['items_correct_sum']}/{c['items_total']} | {ms} | {ov} |")
    print(json.dumps({k: out[k] for k in ("nominal_identical", "t208a_reproduced", "nominal_alarms",
                                          "pre_fault_alarms", "transient_bt", "transient_guard")}, indent=1))
    print("mcnemar", {k: (v["n01"], v["n10"], round(v["p"], 4)) for k, v in pairs.items()})
    for sc in SCEN[1:]:
        c = out["cells"][f"{sc}|guard"]
        print(sc, "detected", c["detected"], "/", c["n_fired"], "lat ms", [round(x, 1) for x in c["latency_ms"]])
    print("theory", {k: (v["agree"], v["n"]) for k, v in th.items() if isinstance(v, dict)},
          "perm esc", [round(x, 2) for x in th["perm_escalation_s"]])
    for k, v in sorted(out["by_skill"].items()):
        print(k, v)
    if exc:
        print("EXCEPTIONS", [(r["scenario"], r["guard"], r["seed"], r["exception"]) for r in exc])


if __name__ == "__main__":
    main()
