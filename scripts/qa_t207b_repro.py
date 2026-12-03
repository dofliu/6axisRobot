"""QA 抽查重現：T207b（2026-12-03）擾動與參數誤差穩健度的「各因子最極端水準」子集。

以 `scripts/t207b_report._job`（同一 Perturbation／run_robust_episode 路徑）重跑：
place（腳本、T204 最佳 s1）＋randplace（腳本、DR s0、無 DR s0）× 6 因子最極端水準 × 200 情境
（種子 1000–1199）＝6000 回合，逐回合比對報告 JSON（docs/test-reports/data/2026-12-03_T207b.json）的
成敗、碰撞、是否發生位移、週期、精度、最大力矩使用率、能耗（報告 JSON 存 5 位有效數字，重跑值以同規則捨入後比對），
並重算成功率與 Wilson 區間。

PYTHONPATH=.:scripts python3 scripts/qa_t207b_repro.py   # 3–4 行程
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from sixaxis import robust as R
from sixaxis.compare import SEEDS
from sixaxis.stats import wilson

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t207b_report import _job  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "docs" / "test-reports" / "data" / "2026-12-03_T207b.json"
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-03_T207b_repro.json"
METHODS = {"place": ["scripted", "sac_place_demo_s1"],
           "randplace": ["scripted", "sac_rand_demo_s0", "sac_rand_nodr_demo_s0"]}
CONDS = [(k, float(v[-1])) for k, v in R.LEVELS.items()]  # 每因子最極端水準
KEYS = ("t_cycle", "acc_mm", "tau_max", "E_cycle")
CHUNK = 50


def _sig(x, n=5):
    """報告 JSON 以 5 位有效數字儲存（緊湊格式）：重跑值以同樣規則捨入後比對。"""
    return float(f"{x:.{n}g}")


def _close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return _sig(a) == b or abs(a - b) <= 1e-4 * abs(b) + 1e-12


def _rel(a, b):
    return 0.0 if a is None or b is None else abs(a - b) / max(abs(b), 1e-12)


def main(procs: int = 3):
    ref = json.loads(REF.read_text(encoding="utf-8"))["results"]
    jobs = [(t, n, k, lv, SEEDS[i:i + CHUNK]) for t, ns in METHODS.items() for n in ns for k, lv in CONDS
            for i in range(0, len(SEEDS), CHUNK)]
    t0 = time.time()
    res: dict = {}
    with Pool(procs) as pool:
        for task, name, kind, level, out in pool.imap_unordered(_job, jobs):
            res.setdefault((task, name, f"{kind}={level:g}"), []).extend(out)
    runtime = time.time() - t0
    rep = {"runtime_s": runtime, "episodes": sum(len(v) for v in res.values()), "groups": {}}
    all_ok = True
    for (task, name, key), v in sorted(res.items()):
        v.sort(key=lambda r: r["seed"])
        Rf = {r["seed"]: r for r in ref[task][name][key]}
        flips = [r["seed"] for r in v if any(bool(r[f]) != bool(Rf[r["seed"]][f])
                                             for f in ("success", "collision", "pushed"))]
        bad = {k: sum(not _close(r[k], Rf[r["seed"]][k]) for r in v) for k in KEYS}
        maxrel = {k: max(_rel(r[k], Rf[r["seed"]][k]) for r in v) for k in KEYS}
        k_new = sum(r["success"] for r in v)
        k_ref = sum(Rf[s]["success"] for s in Rf)
        ok = not flips and not any(bad.values()) and len(v) == len(Rf)
        all_ok &= ok
        rep["groups"][f"{task}/{name}/{key}"] = {
            "n": len(v), "flips": flips, "mismatch": bad, "max_rel_diff": maxrel, "ok": ok,
            "success": [k_new, k_ref], "wilson_new": wilson(k_new, len(v))}
        print(f"{task:9s} {name:22s} {key:14s} {k_new:3d}/{len(v)} ref {k_ref:3d}  "
              f"{'OK' if ok else 'DIFF'} flips={len(flips)} {bad}", flush=True)
    rep["all_identical"] = all_ok
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"runtime {runtime:.1f}s  all_identical={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
