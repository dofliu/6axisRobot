"""QA 2026-12-07：T304 執行前幾何預檢（BLOCKED）在更多工作站種子上的比例與崩潰檢查。

T304 報告的執行評估只用種子 1–12（9 程式中只有 P3/P4 seed 9 被 BLOCKED）。本腳本對種子 1–N 只做
「相機觀測 → 規劃 → `OrderCell.check_blocking`」（不動手臂），統計各程式的 ok／BLOCKED／其他拒絕／崩潰。
修正前（`rem.remove(d)` 以 == 比較含 numpy 陣列的 Detection）種子 18/21/32/34 會拋 ValueError。

PYTHONPATH=.:scripts python3 scripts/qa_t304_blocking_scan.py [N=100]   # → docs/qa/data/2026-12-07_T304_blocking_scan.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t304_report as R4  # noqa: E402

from sixaxis.guard import GuardConfig  # noqa: E402
from sixaxis.ordercell import OrderCell  # noqa: E402
from sixaxis.orders import OrderError, normalize, plan_program  # noqa: E402
from sixaxis.taskcell import CellConfig  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "qa" / "data" / "2026-12-07_T304_blocking_scan.json"


def main(n: int = 100):
    rows = {}
    for seed in range(1, n + 1):
        c = OrderCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=R4.T_M, n_tray=R4.N_TRAY, t_limit=600.0, seg_fix=False, contact_fix=False),
                      gcfg=GuardConfig(guard=True), inject=(), program=R4.PROGS["P1"])
        try:
            bb = {}
            c.observe(bb)
            inv = c.inventory(bb)
            row = {}
            for p, txt in R4.PROGS.items():
                try:
                    c.check_blocking(plan_program(normalize(txt), inv))
                    row[p] = "ok"
                except OrderError as e:
                    row[p] = e.code
                except Exception as e:  # noqa: BLE001  崩潰也要記錄
                    row[p] = f"CRASH:{type(e).__name__}"
        finally:
            c.close()
        rows[seed] = row
        print(seed, " ".join(f"{p}:{v}" for p, v in row.items() if v != "ok") or "all ok", flush=True)
    summ = {}
    for p in R4.PROGS:
        for lo, hi in ((1, 12), (13, n), (1, n)):
            vals = [rows[s][p] for s in range(lo, hi + 1)]
            summ.setdefault(p, {})[f"{lo}-{hi}"] = {v: vals.count(v) for v in sorted(set(vals))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"n_seeds": n, "summary": summ, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
