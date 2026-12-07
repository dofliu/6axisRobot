"""QA 抽查重現（2026-12-07）：T303 動力學失配與 T304 高階任務指令。

T303（`t303_report._job`，同一 Condition／run_mismatch_episode 路徑）：
* 逐回合重現：{ω_n = 4, s = 5, 延遲 150 ms, (s, ω_n) = (1.5, 8)} × {腳本, sac_rand_demo_s0} × 種子 1000–1049
  ＝ 400 回合，比對 success／acc_mm／t_cycle／clip_frac。
* 失效邊界直接量測（報告表 3 的 b50 為相鄰水準間線性內插）：
  腳本 ω_n ∈ {4.25, 4.5, 4.75} 與延遲 ∈ {140, 160, 175} ms × 200 情境；RL DR s0–s2 延遲 ∈ {80, 94} ms × 200。
  檢查內插的 b50（腳本 4.45 rad/s、166 ms；RL DR 93.5 ms）是否落在實測的 50 % 交越附近。

T304（`t304_report.job`）：
* 逐回合重現：P1–P9 × seed 1、P3 seed 9（BLOCKED）、R2 seed 1、故障 4 回合（P1 move#1、P1 drop#3、P7 no_close#5、P7 move#3），
  比對 outcome／makespan／技能序列。
* 保留種子：P1–P9 × seed 13–20 ＝ 72 回合（報告只用 seed 1–12），檢查「執行者 100 % 成功、終態/拆解/順序全對、誤碰 0」。

PYTHONPATH=.:scripts python3 scripts/qa_t5_repro.py [procs]
PYTHONPATH=.:scripts python3 scripts/qa_t5_repro.py --t304-only   # 只重跑 T304 逐回合 15 回合（比較 numpy 版本）

numpy 版本：T304 報告以容器預裝 numpy 2.5.3 產生；requirements.txt 釘 2.4.6 時 T304 完工時間有 ms–0.5 s 差
（成敗、技能序列不變）。本次 QA 主體以 2.4.6 執行，`--t304-only` 另以 2.5.3 驗證逐位元一致。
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
import t303_report as R3  # noqa: E402
import t304_report as R4  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REF3 = ROOT / "docs" / "test-reports" / "data" / "2026-12-07_T303.json"
REF4E = ROOT / "data" / "2026-12-07_T304_exec.json"
REF4F = ROOT / "data" / "2026-12-07_T304_faults.json"
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-07_T5_repro.json"
RAW = Path(os.environ.get("QA_RAW", "/nonexistent/qa_t5_raw.json"))

SEEDS = list(range(1000, 1200))
REPRO3 = [{"wn": 4.0}, {"link_scale": 5.0}, {"delay": 0.15}, {"link_scale": 1.5, "wn": 8.0}]
REPRO3_M = ["scripted", "sac_rand_demo_s0"]
BND_SCRIPT = [{"wn": 4.25}, {"wn": 4.5}, {"wn": 4.75}, {"delay": 0.14}, {"delay": 0.16}, {"delay": 0.175}]
BND_RL = [{"delay": 0.08}, {"delay": 0.094}]
RL_DR = ["sac_rand_demo_s0", "sac_rand_demo_s1", "sac_rand_demo_s2"]
HOLD4 = list(range(13, 21))
FAULT4 = [("P1", "move", 1), ("P1", "drop", 3), ("P7", "no_close_tr", 5), ("P7", "move", 3)]


def _job(j):
    kind, args = j
    t0 = time.time()
    if kind == "M":
        name, factors, out = R3._job(args)
        return kind, {"name": name, "factors": factors, "out": out, "wall": time.time() - t0}
    m = R4.job(args)
    return kind, m


def _js(x):
    return json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def _close(a, b, tol=1e-6):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def jobs():
    js = []
    for f in REPRO3:
        for n in REPRO3_M:
            js.append(("M", (n, f, SEEDS[:50])))
    for f in BND_SCRIPT:
        for i in range(0, 200, 50):
            js.append(("M", ("scripted", f, SEEDS[i:i + 50])))
    for f in BND_RL:
        for n in RL_DR:
            for i in range(0, 200, 50):
                js.append(("M", (n, f, SEEDS[i:i + 50])))
    t4 = [("nominal", p, 1, None) for p in R4.PROGS]
    t4 += [("nominal", "P3", 9, None), ("reject", "R2", 1, None)]
    t4 += [("fault", p, nth, (fk, nth)) for p, fk, nth in FAULT4]
    t4 += [("nominal", p, s, None) for s in HOLD4 for p in R4.PROGS]
    # 長回合（T304）先跑
    return [("O", a) for a in t4] + js


def t304_only(procs: int = 4):
    """只重跑 T304 逐回合重現的 15 回合（用於比較 numpy 版本：QA_NP 標記輸出檔名）。"""
    jl = [j for j in jobs() if j[0] == "O" and not (j[1][0] == "nominal" and j[1][2] in HOLD4)]
    with Pool(procs) as pool:
        ms = [r for _, r in pool.imap_unordered(_job, jl, chunksize=1)]
    refe = {(m["kind"], m["name"], m["seed"]): m for m in json.loads(REF4E.read_text())["results"]}
    reff = {(m["name"], m["fault"], m["nth"]): m for m in json.loads(REF4F.read_text())["results"]}
    import numpy as np

    rows = []
    for m in ms:
        o = reff[(m["name"], m["fault"], m["nth"])] if m["kind"] == "fault" else refe[(m["kind"], m["name"], m["seed"])]
        seq = [(s["action"], s["stage"], s["ok"], s["cls"], s["src"], s["t1"]) for s in m.get("skills", [])]
        seq_o = [(s["action"], s["stage"], s["ok"], s["cls"], s["src"], s["t1"]) for s in o.get("skills", [])]
        rows.append({"kind": m["kind"], "name": m["name"], "seed": m["seed"], "outcome": m["outcome"],
                     "makespan": m["makespan"], "ref_makespan": o["makespan"],
                     "bitwise": m["outcome"] == o["outcome"] and seq == seq_o and m["makespan"] == o["makespan"]})
    out = {"numpy": np.__version__, "n": len(rows), "bitwise": sum(r["bitwise"] for r in rows), "rows": rows}
    tag = os.environ.get("QA_NP", np.__version__)
    (OUT.parent / f"2026-12-07_T304_repro_numpy{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(out["numpy"], out["bitwise"], "/", out["n"])


def main(procs: int = 3):
    jl = jobs()
    t0 = time.time()
    if RAW.exists():
        res = json.loads(RAW.read_text())
    else:
        res = []
        with Pool(procs) as pool:
            for k, r in enumerate(pool.imap_unordered(_job, jl, chunksize=1)):
                res.append(_js(r))
                print(k + 1, len(jl), round(time.time() - t0), flush=True)
        if RAW.parent.exists():
            RAW.write_text(json.dumps(res))
    wall = time.time() - t0

    # ------------------------------------------------------------ T303 逐回合
    ref3 = json.loads(REF3.read_text())["results"]
    mres = [r for k, r in res if k == "M"]
    rep_rows = []
    n_same = n_tot = 0
    max_acc = max_t = max_clip = 0.0
    for f in REPRO3:
        key = R3.key_of(f)
        for n in REPRO3_M:
            got = sorted([e for r in mres if r["name"] == n and r["factors"] == f for e in r["out"]],
                         key=lambda e: e["seed"])
            got = [e for e in got if e["seed"] < SEEDS[50]]
            ref = {e["seed"]: e for e in ref3[n][key]}
            same = 0
            for e in got:
                o = ref[e["seed"]]
                ok = e["success"] == o["success"] and e["collision"] == o["collision"]
                same += ok
                if e["acc_mm"] is not None and o["acc_mm"] is not None:
                    max_acc = max(max_acc, abs(e["acc_mm"] - o["acc_mm"]))
                if e["t_cycle"] is not None and o["t_cycle"] is not None:
                    max_t = max(max_t, abs(e["t_cycle"] - o["t_cycle"]))
                max_clip = max(max_clip, abs((e["clip_frac"] or 0) - (o["clip_frac"] or 0)))
            n_same += same
            n_tot += len(got)
            rep_rows.append({"cond": key, "method": n, "n": len(got), "same": same,
                             "succ_rep": sum(e["success"] for e in got),
                             "succ_ref": sum(ref[e["seed"]]["success"] for e in got)})
    t303_rep = {"rows": rep_rows, "same": n_same, "n": n_tot, "max_acc_mm": max_acc, "max_t_cycle_s": max_t,
                "max_clip_frac": max_clip}

    # ------------------------------------------------------------ T303 邊界
    def rate(name, f):
        eps = [e for r in mres if r["name"] == name and r["factors"] == f for e in r["out"]]
        assert len(eps) == 200, (name, f, len(eps))
        k = sum(e["success"] for e in eps)
        return {"k": k, "n": 200, "pct": 100 * k / 200, "wilson": _wilson(k, 200),
                "clip_any_fail": sum(1 for e in eps if not e["success"] and (e["clip_frac"] or 0) > 0),
                "n_fail": 200 - k}

    bnd = {"script": {R3.key_of(f): rate("scripted", f) for f in BND_SCRIPT}, "rl_dr": {}}
    for f in BND_RL:
        per = {n: rate(n, f) for n in RL_DR}
        pcts = [per[n]["pct"] for n in RL_DR]
        mu = sum(pcts) / 3
        sd = math.sqrt(sum((p - mu) ** 2 for p in pcts) / 2)
        bnd["rl_dr"][R3.key_of(f)] = {"per_model": per, "mean": mu, "sd": sd}
    bnd["report_b50"] = {"script_wn": 4.45, "script_delay_ms": 166, "rl_dr_delay_ms": 93.5}

    # ------------------------------------------------------------ T304
    refe = {(m["kind"], m["name"], m["seed"]): m for m in json.loads(REF4E.read_text())["results"]}
    reff = {(m["name"], m["fault"], m["nth"]): m for m in json.loads(REF4F.read_text())["results"]}
    ores = [r for k, r in res if k == "O"]
    rep4, n4_same = [], 0
    for m in ores:
        if m["kind"] == "fault":
            o = reff[(m["name"], m["fault"], m["nth"])]
        elif m["seed"] in HOLD4:
            continue
        else:
            o = refe[(m["kind"], m["name"], m["seed"])]
        seq = [(s["action"], s["stage"], s["ok"]) for s in m.get("skills", [])]
        seq_o = [(s["action"], s["stage"], s["ok"]) for s in o.get("skills", [])]
        same = (m["outcome"] == o["outcome"] and seq == seq_o and _close(m["makespan"], o["makespan"], 1e-9)
                and (m.get("error") or {}).get("code") == (o.get("error") or {}).get("code"))
        n4_same += same
        rep4.append({"kind": m["kind"], "name": m["name"], "seed": m["seed"], "fault": m.get("fault"),
                     "nth": m.get("nth"), "outcome": m["outcome"], "ref_outcome": o["outcome"],
                     "makespan": m["makespan"], "ref_makespan": o["makespan"], "n_skills": len(seq),
                     "same": same})
    hold = [m for m in ores if m["kind"] == "nominal" and m["seed"] in HOLD4]
    hrows = []
    for p in R4.PROGS:
        ms = [m for m in hold if m["name"] == p]
        ex = [m for m in ms if m["outcome"] != "rejected"]
        hrows.append({
            "prog": p, "n": len(ms), "blocked": len(ms) - len(ex),
            "rejected": [(m["seed"], (m.get("error") or {}).get("code"), (m.get("error") or {}).get("message"))
                         for m in ms if m["outcome"] == "rejected"],
            "success": sum(m["success"] for m in ex), "goal_ok": sum(bool(m.get("goal_ok")) for m in ex),
            "decomp_ok": sum(bool(m.get("decomp_ok")) for m in ex), "order_ok": sum(bool(m.get("order_ok")) for m in ex),
            "disturbed": sum(len(m.get("disturbed") or []) for m in ex),
            "makespan_mean": (sum(m["makespan"] for m in ex) / len(ex)) if ex else None,
            "outcomes": sorted({m["outcome"] for m in ms}),
            "bad": [(m["seed"], m["outcome"], m.get("errors")) for m in ms if not m["success"]],
        })
    n_exec = sum(r["n"] - r["blocked"] for r in hrows)
    n_succ = sum(r["success"] for r in hrows)
    out = {
        "wall_s": wall, "procs": procs,
        "t303_repro": t303_rep, "t303_boundary": bnd,
        "t304_repro": {"rows": rep4, "same": n4_same, "n": len(rep4)},
        "t304_holdout": {"rows": hrows, "n_exec": n_exec, "n_success": n_succ,
                         "wilson": _wilson(n_succ, n_exec) if n_exec else None,
                         "n_blocked": sum(r["blocked"] for r in hrows)},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "t304_repro"}, ensure_ascii=False, indent=1,
                     default=str)[:6000])
    print("T304 repro same", n4_same, "/", len(rep4))


if __name__ == "__main__":
    if "--t304-only" in sys.argv:
        t304_only()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
