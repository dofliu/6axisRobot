"""F012 彙總與判定（由 scripts/f012_report.py --analyse 呼叫；資料＝F012_CACHE 的逐場景快取）。"""

from __future__ import annotations

import json
from collections import Counter

import f012_report as F
import numpy as np

from sixaxis.compare import SEEDS, mcnemar_exact
from sixaxis.stats import wilson

GROUPS = {"t111": ("base",), "new": tuple(F.MODEL)}


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n) if n else (None, None)
    return {"k": int(k), "n": int(n), "rate": k / n if n else None, "lo": lo, "hi": hi}


def moved(x: dict) -> bool:
    return x["moved_mm"] is not None and x["moved_mm"] > F.MOVED_MM


def same_run(a: dict, b: dict) -> bool:
    """同一場景兩次執行是否逐位元相同（最終位姿、週期、每次鬆爪紀錄；不比 body id 以外的牆鐘欄位）。"""
    return all(a[k] == b[k] for k in ("final", "cycle_s", "success", "n_correct", "pick_fail")) and a["releases"] == b["releases"]


def sort_part() -> dict:
    off, on = F.load_sort(False), F.load_sort(True)
    hit = [k for k, r in off.items() if F.stale(r)]
    clean = [k for k in on if k not in hit]
    rows = []
    for k, r in off.items():
        o = on.get(k)
        rows.append({"set": "new" if k[0] == "new" else "t111", "group": k[0], "seed": k[1], "model": k[2],
                     "off": {x: r[x] for x in ("success", "n_correct", "cycle_s", "pick_fail", "releases")},
                     "on": None if o is None else {**{x: o[x] for x in ("success", "n_correct", "cycle_s", "pick_fail", "releases")},
                                                   "purges": len(o["release_purges"])},
                     "lost": [(f["cls"], f["where"]) for f in r["final"] if f["where"] != f["dest"]],
                     "lost_on": [] if o is None else [(f["cls"], f["where"]) for f in o["final"] if f["where"] != f["dest"]]})

    def eff_on(r):  # 沒有反向舊點的場景：修正不動作，開啟＝關閉（A3 抽查）
        return r["on"] or r["off"]

    def block(rs: list) -> dict:
        rel = [x for r in rs for x in r["off"]["releases"]]
        rel_on = [x for r in rs for x in eff_on(r)["releases"]]
        big = [x for x in rel if x["dpsi"] is not None and abs(x["dpsi"]) > 90]
        st = [x for x in rel if x["n_stale"]]
        b = sum(r["off"]["success"] and not eff_on(r)["success"] for r in rs)
        c = sum(not r["off"]["success"] and eff_on(r)["success"] for r in rs)
        return {"scenes": len(rs), "releases": len(rel), "rot90": rate(len(big), len(rel)), "stale": rate(len(st), len(rel)),
                "scenes_stale": sum(any(x["n_stale"] for x in r["off"]["releases"]) for r in rs),
                "moved_off": rate(sum(map(moved, rel)), len(rel)), "moved_stale": rate(sum(map(moved, st)), len(st)),
                "moved_nostale": sum(moved(x) for x in rel if not x["n_stale"]),
                "moved_on": rate(sum(map(moved, rel_on)), len(rel_on)),
                "moved_on_stale": rate(sum(moved(x) for x in rel_on if x["n_stale"]), sum(bool(x["n_stale"]) for x in rel_on)),
                "success_off": rate(sum(r["off"]["success"] for r in rs), len(rs)),
                "success_on": rate(sum(eff_on(r)["success"] for r in rs), len(rs)),
                "worse": b, "better": c, "p": mcnemar_exact(b, c)["p"]}

    S = {"t111": block([r for r in rows if r["set"] == "t111"]),
         **{f"new_{m}": block([r for r in rows if r["set"] == "new" and r["model"] == m]) for m in F.MODEL},
         "new_all": block([r for r in rows if r["set"] == "new"]), "all": block(rows)}
    rel = [(r, x) for r in rows for x in r["off"]["releases"]]
    # 機制：反向舊點 ⇔ |Δψ| > 90°？依類別、單指／兩指
    mech = {"rot_and_stale": sum(abs(x["dpsi"]) > 90 and x["n_stale"] > 0 for _, x in rel),
            "rot_no_stale": sum(abs(x["dpsi"]) > 90 and x["n_stale"] == 0 for _, x in rel),
            "norot_stale": sum(abs(x["dpsi"]) <= 90 and x["n_stale"] > 0 for _, x in rel),
            "norot_no_stale": sum(abs(x["dpsi"]) <= 90 and x["n_stale"] == 0 for _, x in rel)}
    by = {}
    for c in ("red", "blue", "green"):
        for nm, cond in (("one", lambda x: (x["stale_L"] > 0) != (x["stale_R"] > 0)), ("both", lambda x: x["stale_L"] > 0 and x["stale_R"] > 0)):
            xs = [x for _, x in rel if x["cls"] == c and x["n_stale"] and cond(x)]
            by[f"{c}_{nm}"] = {"n": len(xs), "moved": sum(map(moved, xs)), "max_mm": max((x["moved_mm"] for x in xs), default=None)}
    big = [{"group": r["group"], "seed": r["seed"], "model": r["model"], **{k: x[k] for k in ("t", "cls", "dpsi", "n_stale", "stale_L", "stale_R", "max_angle", "moved_mm", "dxy_mm", "dz_mm")},
            "success": r["off"]["success"], "lost": r["lost"], "success_on": eff_on(r)["success"]} for r, x in rel if moved(x)]
    ident = [{"key": list(k), "same": same_run(off[k], on[k])} for k in clean]
    # 重現 T111 報告（同場景、同設定、release_fix=False）
    T = {(r["group"], r["seed"]): r for r in json.loads((F.DATA / "2026-11-20_T111_metrics.json").read_text())["phys"]}
    rep = [{"group": g, "seed": s, "success": [T[g, s]["success"], off[g, s, m]["success"]],
            "n_correct": [T[g, s]["n_correct"], off[g, s, m]["n_correct"]], "cycle_s": [T[g, s]["cycle_s"], off[g, s, m]["cycle_s"]]}
           for g, s, m in F.T111_SET]
    d = np.array([abs(r["cycle_s"][0] - r["cycle_s"][1]) for r in rep])
    dt = np.array([eff_on(r)["cycle_s"] - r["off"]["cycle_s"] for r in rows])
    return {"rows": rows, "summary": S, "mechanism": mech, "by_class": by, "moved": big, "ident": ident,
            "t111_repro": {"n": len(rep), "same_success": sum(r["success"][0] == r["success"][1] for r in rep),
                           "same_correct": sum(r["n_correct"][0] == r["n_correct"][1] for r in rep),
                           "dcycle_max": float(d.max()), "dcycle_median": float(np.median(d)), "rows": rep},
            "dcycle_fix": {"max": float(np.abs(dt).max()), "mean": float(dt.mean())}}


def stop_part() -> list:
    return json.loads((F.CACHE / "stop.json").read_text())


def cell_part() -> dict:
    R = {}
    for kind, clip, seed in F.CELLS:
        R[kind, clip, seed] = json.loads((F.CACHE / f"cell_{kind}_{'none' if clip is None else clip}_{seed}.json").read_text())
    old = {r["seed"]: r for r in json.loads((F.DATA / f"{F.F011A}.json").read_text())["cells"]["rows"]
           if r["kind"] == "t305b" and r["cond"] == "full"}
    keys = ("output", "finished", "sorted", "n_cycles", "n_interventions", "alarms", "alarm_t")
    repro = [{"seed": s, "same": all(R["t305b", None, s][k] == old[s][k] for k in keys)} for s in old]
    pairs = []
    for kind in ("t305b", "drop"):
        for s in sorted({x[2] for x in R if x[0] == kind}):
            a, b = R[kind, None, s], R[kind, 1.0, s]
            sat = next((e["t"] for e in b["speed"]["tau_events"]), None)
            pairs.append({"kind": kind, "seed": s, "t_first_sat": sat,
                          "identical": all(a[k] == b[k] for k in ("alarm_t", "alarms")) and a.get("output") == b.get("output")
                          and a.get("makespan") == b.get("makespan"),
                          **{k: [a.get(k), b.get(k)] for k in ("output", "n_interventions", "outcome", "n_correct", "makespan", "availability")},
                          "alarms": [dict(Counter(a["alarms"])), dict(Counter(b["alarms"]))],
                          "operator": [a["operator"], b["operator"]]})
    # StopMeter 的起點是前一個子步的 TCP 位置，行程多算了 v·dt（1 ms）→ 扣除
    stops = [{"kind": k[0], "clip": k[1], "seed": k[2], **x, "travel_mm": x["travel_mm"] - x["v"]} for k, r in R.items() for x in r["stops"]]
    pre = [{"kind": k[0], "clip": k[1], "seed": k[2], **x} for k, r in R.items() for x in r["pretouch"]]
    return {"rows": [{k: v for k, v in r.items() if k not in ("stops", "pretouch")} for r in R.values()], "repro_f011a": repro,
            "pairs": pairs, "stops": stops, "pretouch": pre}


def rl_part() -> dict:
    out = {}
    for t, ns in F.RL_SITES.items():
        for n in ns:
            rows = [r for i in range(0, 200, 25) for r in json.loads((F.CACHE / f"rl_{t}_{n}_{i}.json").read_text())]
            assert [r["seed"] for r in rows] == list(SEEDS)
            rel = [x for r in rows for x in r["releases"]]
            st = [r for r in rows if any(x["n_stale"] for x in r["releases"])]
            out[f"{t}/{n}"] = {"success": rate(sum(r["success"] for r in rows), len(rows)), "releases": len(rel),
                               "stale": rate(sum(x["n_stale"] > 0 for x in rel), len(rel)),
                               "ep_stale": len(st), "ep_stale_success": sum(r["success"] for r in st),
                               "dpsi_max": max((abs(x["dpsi"]) for x in rel if x["dpsi"] is not None), default=None),
                               "angle_max": max((x["max_angle"] for x in rel), default=None)}
    return out


def judge(M: dict) -> dict:
    s, rows = M["sort"], M["sort"]["rows"]
    al = s["summary"]["all"]
    J = {"A1": {"ok": al["worse"] == 0, "worse": al["worse"], "better": al["better"]},
         "A2": {"ok": al["moved_on"]["k"] == 0 and al["moved_off"]["k"] > 0, "off": al["moved_off"]["k"], "on": al["moved_on"]["k"]},
         "A3": {"ok": all(x["same"] for x in s["ident"]), "n": len(s["ident"]), "same": sum(x["same"] for x in s["ident"])}}
    st = {(r["motion"], round(r["v"], 4), r["stop"], r["rotor"], r["clip"]): r for r in M["stop"]}
    c1 = {v: 1e3 * (st["down", v, "ahead", 1.0, 1.0]["travel"] - st["down", v, "ahead", 1.0, None]["travel"]) for v in (0.25, 0.5, 0.75)}
    c2 = [r for r in M["stop"] if r["stop"] == "here" and r["rotor"] and r["clip"] == 1.0 and (r["motion"] == "swing" or r["v"] <= 0.5)]
    J["C1"] = {"ok": max(c1.values()) <= 1.0, "extra_mm": c1}
    J["C2"] = {"ok": all(r["dev_mm"] <= 5.0 and r["qd_200ms"] <= 0.01 for r in c2), "dev_max": max(r["dev_mm"] for r in c2),
               "qd_max": max(r["qd_200ms"] for r in c2)}
    P = [p for p in M["cells"]["pairs"] if p["kind"] == "t305b"]
    a, b = (sum(p["output"][i] for p in P) for i in (0, 1))
    gap = [x["gap_true_mm"] for x in M["cells"]["pretouch"] if x["clip"] == 1.0]
    new_kind = [p["seed"] for p in P if set(p["alarms"][1]) - set(p["alarms"][0])]
    J["C3"] = {"ok": all(abs(p["output"][0] - p["output"][1]) <= 1 and p["n_interventions"][0] == p["n_interventions"][1] for p in P)
               and abs(b - a) <= 0.05 * a and not new_kind and min(gap) > 0, "output": [a, b], "gap_min": min(gap), "n_gap": len(gap),
               "new_alarm_seeds": new_kind, "d_output": [p["output"][1] - p["output"][0] for p in P],
               "d_interv": [p["n_interventions"][1] - p["n_interventions"][0] for p in P]}
    D = [p for p in M["cells"]["pairs"] if p["kind"] == "drop"]
    J["C4"] = {"ok": all(p["outcome"][0] == p["outcome"][1] and p["n_correct"][0] == p["n_correct"][1] for p in D), "n": len(D),
               "success": [sum(p["outcome"][i] == "success" for p in D) for i in (0, 1)]}
    J["recommend_clip"] = all(J[k]["ok"] for k in ("C1", "C2", "C3", "C4"))
    assert len(rows) == len(F.T111_SET) + len(F.NEW_SET)
    return J


def analyse() -> dict:
    M = {"tag": F.TAG, "numpy": np.__version__, "sort": sort_part(), "trace": json.loads((F.CACHE / "trace.json").read_text()),
         "stop": stop_part(), "cells": cell_part(), "rl": rl_part()}
    M["judge"] = judge(M)
    return M


def show(M: dict) -> None:
    for k, v in M["sort"]["summary"].items():
        print(k, json.dumps({a: (f"{b['k']}/{b['n']}" if isinstance(b, dict) else b) for a, b in v.items()}))
    print(M["sort"]["mechanism"], json.dumps(M["sort"]["by_class"]))
    for x in M["sort"]["moved"]:
        print("  moved", x)
    print({k: v for k, v in M["sort"]["t111_repro"].items() if k != "rows"}, M["sort"]["dcycle_fix"])
    print(M["cells"]["repro_f011a"])
    for p in M["cells"]["pairs"]:
        print(p)
    for k, v in M["rl"].items():
        print(k, v)
    print(json.dumps(M["judge"], indent=1, ensure_ascii=False))
