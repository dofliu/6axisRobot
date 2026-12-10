"""QA 2026-12-10：F007 升級後仍在死結集合 R 的零件是否再升級（兩件各自被護欄＋擋料板卡住）。

受控試驗台 `shiftfault.belt_cell`（λ_f = 0、無來料、機台一直加工），兩個紅方塊前緣離擋料板 19 mm（ZPA 停止位置）、
分別離兩側護欄 18 mm（F007 §5.1：紅/綠離護欄 ≤ 28 mm 即 static），兩件相距 64 mm 互不阻擋 → 兩件皆 static、釋放數皆 0。
F007 第一次升級只移走建議件；修正前（commit 770cec4）另一件的已升級旗標不重設，永不再升級（只在班末稽核標 deadlock）；
修正後自介入結束重新計時，> DL_ESC 再升級。

PYTHONPATH=.:scripts python3 scripts/qa_t8_rearm.py [T_shift=400] > out.json   （≈ 3 分鐘）
"""

import json
import sys
import time

import f007_report as F7

from sixaxis import scene as S
from sixaxis.shiftfault import belt_cell

Y_HI = 0.5069  # F007 試驗台 D 的位置（離 rail1 18 mm）
Y_LO = S.BELT_Y0 + 0.018 + 0.025  # 離 rail0 18 mm


def main():
    T = float(sys.argv[1]) if len(sys.argv) > 1 else 400.0
    pl = [("red", (F7._front_x("red", 0.0, Y_HI), Y_HI), 0.0), ("red", (F7._front_x("red", 0.0, Y_LO), Y_LO), 0.0)]
    w = time.time()
    c = belt_cell(pl, T_shift=T, deadlock_fix=True)
    try:
        m = c.run()
    finally:
        c.close()
    r = {"T_shift": T, "placements": pl,
         "operator": [(o["why"], round(o["t"] - m["t0"], 3)) for o in m["operator"]],
         "removed": [(x["cls"], x["why"], round(x["t"], 3), x["pos"][:2]) for x in m["removed"]],
         "interventions": [{k: v for k, v in x.items() if k in ("t0", "D", "t1", "causes")} for x in m["interventions"]],
         "deadlocks": [{k: v for k, v in e.items() if k in ("t", "ev", "cls", "body", "kind", "dur", "escalated")}
                       for e in m["deadlocks"]],
         "final_audit": m["final_audit"], "sorted": m["sorted"], "wall": time.time() - w}
    print(json.dumps(r, ensure_ascii=False, default=float, indent=1))


if __name__ == "__main__":
    main()
