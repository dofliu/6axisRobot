"""QA 2026-12-23 抽查重現：在獨立 worktree 內原樣執行過去報告的「可重現指令」，再與 repo 內的 JSON 逐葉比對。

報告腳本會覆寫同日期的媒體與資料，故只在 worktree 執行（不動主工作目錄）：
git worktree add --detach /tmp/qa_wt HEAD
PYTHONPATH=. python3 scripts/qa_t9_repro.py /tmp/qa_wt run T003 T004 T005 T006 T007   # 同一群依序執行（共用 robots/*.urdf）
PYTHONPATH=. python3 scripts/qa_t9_repro.py /tmp/qa_wt run T601a T601b1 T601b2        # 可與上一群平行
PYTHONPATH=. python3 scripts/qa_t9_repro.py /tmp/qa_wt compare                        # → docs/qa/data/2026-12-23_T9_repro.json
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-23_T9_repro.json"
DATA = Path("docs/test-reports/data")
# 任務 → (指令, 比對的 JSON)
TASKS = {
    "T003": (["scripts/t003_report.py", "2026-11-01"], "2026-11-01_T003_metrics.json"),
    "T004": (["scripts/t004_report.py", "2026-11-02"], "2026-11-02_T004_metrics.json"),
    "T005": (["scripts/t005_report.py", "2026-11-03"], "2026-11-03_T005_metrics.json"),
    "T006": (["scripts/t006_report.py", "2026-11-04"], "2026-11-04_T006_metrics.json"),
    "T007": (["scripts/t007_report.py", "2026-11-05"], "2026-11-05_T007_metrics.json"),
    "T601a": (["scripts/t601a_report.py", "2026-12-20"], "2026-12-20_T601a.json"),
    "T601b1": (["scripts/t601b1_report.py", "2026-12-20", "--procs", "1"], "2026-12-20_T601b1.json"),
    "T601b2": (["scripts/t601b2_report.py", "2026-12-21", "--procs", "1"], "2026-12-21_T601b2.json"),
}
# 牆鐘、檔案大小與環境欄位（不屬於物理結果）
NOISE = re.compile(r"(wall|runtime|elapsed|perf|bytes|_mb$|size|version|numpy|cpu|procs|date|generated|"
                   r"us_per|_us$|per_call|speed_?up|rtf|real_?time|t_calc|calc_ms|compute)", re.I)


# T601b1／T601b2 的 rows 依完成順序寫入（多行程 imap_unordered），行程數不同順序就不同：先依試驗條件排序再比
COND = ("kind", "set", "engine", "contact", "peg", "margin", "obj", "F", "T", "dt", "e_mm", "mu", "dpsi", "yaw", "impratio",
        "tc", "k_e", "D", "D_mode", "sigma", "series")


def canon(M: dict) -> dict:
    r = M.get("rows")
    if isinstance(r, list) and r and isinstance(r[0], dict) and "kind" in r[0]:
        keys = [json.dumps([x.get(k) for k in COND]) for x in r]
        if len(set(keys)) != len(keys):
            raise ValueError("試驗條件鍵不唯一，無法對齊 rows")
        o = sorted(range(len(r)), key=lambda i: keys[i])
        M = {**M, "rows": [r[i] for i in o], "rows_cond": [keys[i] for i in o]}  # rows_cond 相同 ⇔ 試驗條件集合相同
    return M


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def run(wt: Path, names: list[str]) -> None:
    env = {**os.environ, "PYTHONPATH": f"{wt}:{wt}/scripts", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for n in names:
        t = time.perf_counter()
        r = subprocess.run([sys.executable, *TASKS[n][0]], cwd=wt, env=env, capture_output=True, text=True)
        wall = time.perf_counter() - t
        (wt / f"qa_{n}.status.json").write_text(json.dumps({"returncode": r.returncode, "wall_s": wall}))
        print(f"{n}: rc {r.returncode} {wall:.0f} s", (r.stderr or "")[-800:] if r.returncode else "", flush=True)


def compare(wt: Path) -> dict:
    out = {}
    for n, (cmd, js) in TASKS.items():
        st = wt / f"qa_{n}.status.json"
        if not st.exists():
            continue
        s = json.loads(st.read_text())
        a, b = (dict(leaves(canon(json.loads((d / DATA / js).read_text())))) for d in (ROOT, wt))
        keys = [k for k in a if not NOISE.search(k)]
        same, diff = 0, []
        for k in keys:
            x, y = a[k], b.get(k, "<missing>")
            if x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
                same += 1
            else:
                num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y))
                diff.append({"key": k, "report": x, "rerun": y, "abs": abs(x - y) if num else None,
                             "rel": abs(x - y) / max(abs(x), abs(y)) if num and max(abs(x), abs(y)) > 0 else None})
        diff.sort(key=lambda d: -(d["rel"] if d["rel"] is not None else 9))
        out[n] = {"cmd": " ".join(cmd), "json": js, **s, "leaves": len(keys), "excluded_noise": len(a) - len(keys),
                  "identical": same, "n_diff": len(diff), "new_keys": len(set(b) - set(a)), "diff": diff[:60]}
        print(f"{n}: rc {s['returncode']} {s['wall_s']:.0f} s，{same}/{len(keys)} 葉相同（排除計時類 {len(a) - len(keys)}）")
        for d in diff[:12]:
            print("   ", d)
    return out


if __name__ == "__main__":
    wt = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "run":
        run(wt, sys.argv[3:])
    else:
        OUT.write_text(json.dumps(compare(wt), indent=1, ensure_ascii=False))
