"""F013 測試報告（JSON → Markdown）。敘述在 f013_text.py，數值取自 JSON。

PYTHONPATH=.:scripts python3 scripts/f013_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import f013_report as F

NL, MD = "\n", F.OUT.parent.parent / f"{F.TAG}.md"
MODE = {"old": "修正前", "retreat": "只有退離與清點修正", "fix": "全部修正（預設）"}
CLS = {"red": "紅方塊", "green": "綠圓柱", "blue": "藍長方柱"}
SKILL = {"sort": "分類", "refill": "補料", "unload": "下料", "load": "上料"}
TAGN = {"approach0": "移到零件上方", "descend": "下降夾取", "lift": "抬升", "bin_down": "放入料箱", "bin_up": "離開料箱", "refill_down": "放入料盤", "refill_up": "離開料盤",
        "unload_down": "虎鉗下降夾取", "unload_up": "虎鉗抬升", "pallet_down": "放上棧板", "tray_down": "料盤下降夾取", "tray_up": "料盤抬升", "vise_down": "放入虎鉗", "vise_up": "離開虎鉗", "pallet_up": "離開棧板"}
CALL = {"contact_stuck": "人員排除", "part_lost": "零件遺失", "pick_failed": "取料失敗", "grasp_deadlock": "無法夾取", "gripper_fault": "夾爪故障"}
CASE = {"C_both": "故障＋換箱批量 4＋站位外移", "C_k4": "故障＋換箱批量 4", "B_tr180": "故障，人員回應 180 s", "B_r40": "故障 40 次/h", "D_both": "加工 15 s＋兩項措施",
        "A_Ta10Tm10": "無故障，來料 10 s、加工 10 s", "base": "無故障基準"}


def bench_table(M: dict) -> str:
    rows = ["| 設定 | 試驗數 | 抬升時碰護欄 | 誤報零件遺失 | 因誤報而報廢的好零件 | 手臂停在低處最久 [s] | 判定不能抓、請人員移開 | 至少完成一件 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, s in M["bench_summary"].items():
        rows.append(f"| {MODE[m]} | {s['n']} | {s['collision']} | {s['false_lost']} | {s['scrapped_lost']} | {s['max_low']:.1f} | {s['deadlock']} | {s['done']} |")
    return NL.join(rows)


def gap_table(M: dict) -> str:
    """修正前有接觸中止的組合，與同一組合在另外兩種設定的結果。"""
    B = {(r["mode"], r["cls"], r["side"], r["gap"]): r for r in M["bench"]}
    keys = sorted({k[1:] for k, r in B.items() if any(e[1] == "COLLISION" for e in r["errors"])}, key=lambda k: (k[0], -k[1], k[2]))
    rows = ["| 零件 | 護欄 | 離護欄 [mm] | 修正前 | 只有退離與清點修正 | 全部修正 |", "|---|---|---:|---|---|---|"]

    def cell(r):
        c = [CALL.get(x, x) for x in r["calls"]]
        hit = "碰護欄" if any(e[1] == "COLLISION" for e in r["errors"]) else "沒有接觸"
        return hit + ("；" + "、".join(dict.fromkeys(c)) if c else "；沒有呼叫人員") + f"；完成 {r['done']} 件"

    for k in keys:
        rows.append(f"| {CLS[k[0]]} | {'外側' if k[1] > 0 else '內側'} | {k[2]:g} | " + " | ".join(cell(B[(m, *k)]) for m in F.MODES) + " |")
    return NL.join(rows)


def forced_table(M: dict) -> str:
    A = {(r["mode"], r["skill"], r["tag"], r["k"]): r for r in M["forced"]}
    rows = ["| 工作 | 中止的動作 | 修正前：呼叫人員 | 停在低處 [s] | 修正後：處理方式 | 呼叫人員 | 停在低處 [s] | 報廢 | 後續完成（分類／補料／上料／下料） |", "|---|---|---|---:|---|---|---:|---:|---:|"]
    for (m, s, t, k), r in A.items():
        if m != "fix":
            continue
        o, nm = A["old", s, t, k], TAGN.get(t, t) + (f"（第 {k} 次檢查）" if t == "lift" else "")
        how = "、".join(dict.fromkeys({"contact_retreat": "退離", "relocate": "放回後重新定位"}.get(x, x) for x in r["recov"])) or ("—" if r["fired"] else "未觸發")
        c = lambda z: "、".join(dict.fromkeys(CALL.get(x, x) for x in z["calls"])) or "無"  # noqa: E731
        rows.append(f"| {SKILL[s]} | {nm} | {c(o)} | {o['max_low']:.1f} | {how} | {c(r)} | {r['max_low']:.1f} | {r['scrapped']} | "
                    f"{'／'.join(str(r['n_ok'][q]) for q in ('sort', 'refill', 'load', 'unload'))} |")
    return NL.join(rows)


def cell_table(M: dict) -> str:
    rows = ["| 班次 | 種子 | 接觸中止：前 → 後 | 接觸後的誤報 | 成品 | 分類 | 報廢 | 呼叫人員 | 與 T607 |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c in M["cells"]:
        o, n = c["old"], c["new"]
        rows.append(f"| {CASE.get(c['case'], c['case'])} | {c['seed']} | {o['errors'].count('COLLISION')} → {n['errors'].count('COLLISION')} | {len(o['false_calls'])} → {len(n['false_calls'])} | "
                    f"{o['finished']} → {n['finished']} | {o['sorted']} → {n['sorted']} | {o['scrapped']} → {n['scrapped']} | {len(o['calls'])} → {len(n['calls'])} | {'逐位元相同' if c['identical'] else '不同'} |")
    return NL.join(rows)


def main() -> None:
    from f013_text import body

    M = json.loads(F.OUT.read_text())
    if len(sys.argv) > 1:
        M["pytest"] = sys.argv[1]
        F.OUT.write_text(json.dumps(M, indent=1, default=float, ensure_ascii=False))
    MD.write_text(body(M), encoding="utf-8")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main()
