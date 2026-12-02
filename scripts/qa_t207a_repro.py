"""QA 抽查重現：T207a（2026-12-02）傳統 vs RL 標稱比較的 pick／place／randplace 三任務。

以提交的模型與 `sixaxis.compare.run_compare_episode` 重跑 10 組 × 200 回合（種子 1000–1199），
逐回合比對報告 JSON（docs/test-reports/data/2026-12-02_T207a.json）的成敗、碰撞、週期、精度、
最大力矩使用率、能耗（運算時間為牆鐘量測，不比對），並重算彙總。

PYTHONPATH=. python3 scripts/qa_t207a_repro.py   # 3 行程（與 pytest 並行），約 5–8 分鐘
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sixaxis import compare as C

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "docs" / "test-reports" / "data" / "2026-12-02_T207a.json"
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-02_T207a_repro.json"
TASKS = ("pick", "place", "randplace")
KEYS = ("t_cycle", "acc_mm", "tau_max", "tau_max_cycle", "E_cycle", "E_joint_cycle", "E_ep")
CHUNK = 50


def _job(args):
    task, name, seeds = args
    import torch

    torch.set_num_threads(1)
    env, pol = C.make(task, name)
    out = [C.run_compare_episode(task, env, pol, s) for s in seeds]
    env.close()
    return task, name, out


def _close(a, b, rtol=1e-6, atol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= atol + rtol * abs(b)


def main():
    ref = json.loads(REF.read_text(encoding="utf-8"))
    jobs = [(t, n, C.SEEDS[i:i + CHUNK]) for t in TASKS for n in [C.TRAD[t], *C.RL_MODELS[t]]
            for i in range(0, len(C.SEEDS), CHUNK)]
    t0 = time.time()
    res: dict = {}
    with Pool(3) as pool:
        for task, name, out in pool.imap_unordered(_job, jobs):
            res.setdefault(task, {}).setdefault(name, []).extend(out)
    runtime = time.time() - t0
    report = {"runtime_s": runtime, "groups": {}}
    all_ok = True
    for task in TASKS:
        for name, v in res[task].items():
            v.sort(key=lambda r: r["seed"])
            R = {r["seed"]: r for r in ref["results"][task][name]}
            flips = [r["seed"] for r in v if r["success"] != R[r["seed"]]["success"]
                     or r["collision"] != R[r["seed"]]["collision"]]
            bad = {k: [r["seed"] for r in v if not _close(r[k], R[r["seed"]][k])] for k in KEYS}
            maxrel = {}
            for k in KEYS:
                d = [abs(r[k] - R[r["seed"]][k]) / max(abs(R[r["seed"]][k]), 1e-12) for r in v
                     if r[k] is not None and R[r["seed"]][k] is not None]
                maxrel[k] = float(max(d)) if d else 0.0
            s_new, s_ref = C.summarize(v), ref["summary"][task][name]
            g = {"n": len(v), "flips": flips, "mismatch": {k: len(x) for k, x in bad.items()},
                 "max_rel_diff": maxrel,
                 "success_rate": [s_new["success_rate"], s_ref["success_rate"]],
                 "acc_mm_mean": [s_new["acc_mm_mean"], s_ref["acc_mm_mean"]],
                 "t_cycle_mean": [s_new["t_cycle_mean"], s_ref["t_cycle_mean"]],
                 "E_cycle_mean": [s_new["E_cycle_mean"], s_ref["E_cycle_mean"]],
                 "tau_max_mean": [s_new["tau_max_mean"], s_ref["tau_max_mean"]]}
            ok = not flips and not any(bad.values())
            all_ok &= ok
            g["identical"] = ok
            report["groups"][f"{task}/{name}"] = g
            print(f"{task:10s} {name:20s} succ {s_new['success_rate']:.3f} (ref {s_ref['success_rate']:.3f}) "
                  f"flips {len(flips)} mism {sum(map(len, bad.values()))} "
                  f"maxrel E {maxrel['E_cycle']:.2e}", flush=True)
    report["all_identical"] = bool(all_ok)
    report["episodes"] = int(sum(g["n"] for g in report["groups"].values()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"runtime {runtime:.1f}s  all_identical={all_ok}  -> {OUT}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    sys.exit(main())
