"""T403 報告資料：實際執行三個範例（各種參數）並記錄輸出、牆鐘與 JSON 結果，另統計使用手冊的內容與可驗證項目。

用法：PYTHONPATH=. python3 scripts/t403_report.py [--skip-long]
輸出：docs/test-reports/data/2026-12-16_T403.json（各範例的 stdout 與結果；完整結果 JSON 含 10 ms 曲線存在 data/t403_runs/，不入庫）
--skip-long：略過 ex3 200 回合與訓練示範（約 7 分鐘）；--manual-only：只重算手冊統計
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAG = "2026-12-16_T403"
DATA = ROOT / "docs/test-reports/data"
RUNS = ROOT / "data/t403_runs"

JOBS = [
    ("ex1_json", ["examples/ex1_json_commands.py"], True),
    ("ex1_dsl", ["examples/ex1_json_commands.py", "--program", "examples/programs/bench_to_tray.dsl", "--no-errors"], True),
    ("ex2_order", ["examples/ex2_high_level_order.py"], True),
    ("ex2_parse_only", ["examples/ex2_high_level_order.py", "--parse-only"], True),
    ("ex2_insufficient", ["examples/ex2_high_level_order.py", "--order", "幫 CNC 上料 9 件"], True),
    ("ex2_parallel", ["examples/ex2_high_level_order.py", "--order", "Sort all objects while machining 2 parts", "--seed", "3"], True),
    ("ex3_n50", ["examples/ex3_rl_train_eval.py", "--check-report"], True),
    ("ex3_n200", ["examples/ex3_rl_train_eval.py", "--n", "200", "--check-report"], False),
    ("ex3_train120", ["examples/ex3_rl_train_eval.py", "--train-seconds", "120", "--n", "20"], False),
]


def run(name: str, args: list[str]) -> dict:
    out = RUNS / f"{name}.json"
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    w = time.perf_counter()
    r = subprocess.run([sys.executable, *args, "--json", str(out)], capture_output=True, text=True, cwd=ROOT, env=env)
    wall = time.perf_counter() - w
    stdout = "\n".join(ln for ln in r.stdout.splitlines() if not ln.startswith(("pybullet build", "[demo_sac_ee]")))
    (RUNS / f"{name}.txt").write_text(stdout + "\n", encoding="utf-8")
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    if res and "physics" in res:
        res["physics"].pop("log", None)  # 曲線另存於 data/t403_runs/（不入庫）
    print(f"{name:<18s} rc={r.returncode} {wall:6.1f} s")
    return {"args": args, "returncode": r.returncode, "wall_s": wall, "stdout": stdout.splitlines(),
            "stderr_tail": r.stderr[-500:] if r.returncode not in (0, 2) else "", "result": res}


def manual_stats() -> dict:
    spec = importlib.util.spec_from_file_location("tm", ROOT / "tests/test_manual.py")
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    text = tm.TEXT
    blocks = tm.BLOCKS
    paths = sorted(set(tm.PATH_RE.findall(text)))
    links = re.findall(r"\]\(([^)\s]+)\)", tm.prose(text))
    cmds = tm.CMD_RE.findall(text)
    flags = sum(len(re.findall(r"(--[\w-]+)", a)) for _, a in cmds)
    heads = [ln for ln in text.splitlines() if re.match(r"^#{2,3} ", ln)]
    return {
        "lines": len(text.splitlines()), "chars": len(text), "h2": sum(h.startswith("## ") for h in heads),
        "h3": sum(h.startswith("### ") for h in heads), "code_blocks": len(blocks),
        "python_blocks": sum(b["lang"] == "python" for b in blocks), "check_snippets": len(tm.checked_snippets()) + len(tm.checked_snippets("check-slow")),
        "output_blocks": sum(1 for b in blocks if (b["marker"] or "").startswith("output:")),
        "repo_paths": len(paths), "links": len(links), "anchor_links": sum(ln.startswith("#") for ln in links),
        "script_commands": len(cmds), "flags": flags, "gym_ids": len(set(re.findall(r"SixAxis\w+-v0", text))),
        "error_codes": len(set(re.findall(r"^\| ([A-Z_]{5,}) \|", text, flags=re.M))),
        "tables": sum(1 for ln in text.splitlines() if re.match(r"^\|[-| ]+\|$", ln)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--manual-only", action="store_true", help="只重算手冊統計（更新既有 JSON）")
    a = ap.parse_args()
    if a.manual_only:
        M = json.loads((DATA / f"{TAG}.json").read_text(encoding="utf-8"))
        M["manual"] = manual_stats()
        (DATA / f"{TAG}.json").write_text(json.dumps(M, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(json.dumps(M["manual"], ensure_ascii=False))
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    M = {"tag": TAG, "numpy": np.__version__, "python": platform.python_version(), "cpu": os.cpu_count(),
         "manual": manual_stats(), "runs": {}}
    for name, args, short in JOBS:
        if a.skip_long and not short:
            continue
        M["runs"][name] = run(name, args)
    sloc = {}
    for f in sorted((ROOT / "examples").glob("*.py")):
        lines = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        sloc[f.name] = len(lines)
    M["example_sloc"] = sloc
    (DATA / f"{TAG}.json").write_text(json.dumps(M, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(M["manual"], ensure_ascii=False))


if __name__ == "__main__":
    main()
