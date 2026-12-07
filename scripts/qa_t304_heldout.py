"""QA 2026-12-07：T304 受控語言的獨立保留語料（held-out）。

T304 報告 §5.1 自己說明：手寫語料是與文法同時撰寫的開發集，生成語料與解析器共用詞彙，
所以 100 % 量的是組合涵蓋，不是泛化。本檔由 QA 在**未執行解析器前**依報告 §2.2 文法說明撰寫：

* POS：文法說明涵蓋、但開發集沒有的新說法（中 25、英 20），預期正規形精確相同（同階段內不計順序）。
* ADV：對抗/近似句（中 30、英 30）：否定、條件、來源料箱、「旁邊」、單位（分鐘）、序數（第二個）、
  倒裝時序（之前/after）、例外（除了）、比例（一半）、範圍（三到四）、小數、負數、重複（兩次）、
  附帶限制（但不要用料盤）等。安全性質＝**不得默默誤解**：拒絕一律可接受；
  少數句子另列可接受的正確解讀（例如倒裝時序解析成正確先後）。被接受且不在可接受清單 → 誤解。

PYTHONPATH=. python3 scripts/qa_t304_heldout.py      # → docs/qa/data/2026-12-07_T304_heldout.json
"""

from __future__ import annotations

import json
from pathlib import Path

from sixaxis.orders import OrderError, parse

OUT = Path(__file__).resolve().parents[1] / "docs" / "qa" / "data" / "2026-12-07_T304_heldout.json"


def mv(c, to, n=None):
    return {"task": "move", "cls": c, "to": to, "count": n}


def td(n):
    return {"task": "tend", "count": n}


def wt(T):
    return {"task": "wait", "T": float(T)}


SORT_ALL = [mv("blue", "binA"), mv("green", "binB")]

# (語言, 句子, 預期階段)
POS = [
    ("zh", "把兩個綠色圓柱放進料箱 A", [[mv("green", "binA", 2)]]),
    ("zh", "幫加工機加工 1 件，然後補料 1 件", [[td(1)], [mv("red", "tray", 1)]]),
    ("zh", "等待 4 秒，接著分類全部物件", [[wt(4)], SORT_ALL]),
    ("zh", "請將藍色積木放入料箱 B", [[mv("blue", "binB")]]),
    ("zh", "把紅色胚料放到料箱 B，同時分類綠色物件", [[mv("red", "binB"), mv("green", "binB")]]),
    ("zh", "把一個藍色長方柱放到料箱 A，再把一個綠色圓柱放到料箱 B", [[mv("blue", "binA", 1)], [mv("green", "binB", 1)]]),
    ("zh", "幫 CNC 上料 2 件，然後等待 3 秒，然後分類藍色物件", [[td(2)], [wt(3)], [mv("blue", "binA")]]),
    ("zh", "分類綠色圓柱，同時幫機台加工 3 件", [[mv("green", "binB"), td(3)]]),
    ("zh", "把所有藍色物件放到料箱 B", [[mv("blue", "binB")]]),
    ("zh", "把綠色物件全部放到料箱 A", [[mv("green", "binA")]]),
    ("zh", "暫停 2 秒", [[wt(2)]]),
    ("zh", "等 1 秒，然後幫 CNC 上料 1 件", [[wt(1)], [td(1)]]),
    ("zh", "補料兩件", [[mv("red", "tray", 2)]]),
    ("zh", "把 2 件胚料送進加工機加工", [[td(2)]]),
    ("zh", "幫 CNC 加工四件，同時把兩個藍色長方柱放到料箱 A", [[td(4), mv("blue", "binA", 2)]]),
    ("zh", "把綠色圓柱放到料箱B；然後把藍色長方柱放到料箱A", [[mv("green", "binB")], [mv("blue", "binA")]]),
    ("zh", "一邊幫 CNC 上料 2 件，一邊分類綠色物件", [[td(2), mv("green", "binB")]]),
    ("zh", "把1個紅色方塊放到料箱A", [[mv("red", "binA", 1)]]),
    ("zh", "分類藍色物件，接著分類綠色物件", [[mv("blue", "binA")], [mv("green", "binB")]]),
    ("zh", "幫CNC上下料三件", [[td(3)]]),
    ("zh", "把紅色方塊放到料盤，然後幫 CNC 加工 4 件", [[mv("red", "tray")], [td(4)]]),
    ("zh", "請把綠色圓棒放進料箱 A", [[mv("green", "binA")]]),
    ("zh", "等待 0.5 秒", [[wt(0.5)]]),
    ("zh", "把藍色長方柱和綠色圓柱放到料箱 B", [[mv("blue", "binB"), mv("green", "binB")]]),
    ("zh", "先分類藍色物件，再幫 CNC 加工 2 件", [[mv("blue", "binA")], [td(2)]]),
    ("en", "Put two green cylinders into bin A", [[mv("green", "binA", 2)]]),
    ("en", "Machine 1 part, then refill the tray with 1 part", [[td(1)], [mv("red", "tray", 1)]]),
    ("en", "Wait 4 seconds, then sort all objects", [[wt(4)], SORT_ALL]),
    ("en", "Place the blue blocks in bin B", [[mv("blue", "binB")]]),
    ("en", "Put one blue bar into bin A, then put one green rod into bin B",
     [[mv("blue", "binA", 1)], [mv("green", "binB", 1)]]),
    ("en", "Load 2 parts into the CNC, then wait 3 seconds, then sort the blue blocks",
     [[td(2)], [wt(3)], [mv("blue", "binA")]]),
    ("en", "Sort the green cylinders while machining 3 parts", [[mv("green", "binB"), td(3)]]),
    ("en", "Move all blue blocks into bin B", [[mv("blue", "binB")]]),
    ("en", "Wait 2 seconds", [[wt(2)]]),
    ("en", "Refill the tray with two parts", [[mv("red", "tray", 2)]]),
    ("en", "Machine four parts and sort the blue blocks", [[td(4), mv("blue", "binA")]]),
    ("en", "Put the green cylinders into bin B; then put the blue blocks into bin A",
     [[mv("green", "binB")], [mv("blue", "binA")]]),
    ("en", "Put 1 red cube into bin A", [[mv("red", "binA", 1)]]),
    ("en", "Sort the blue blocks, then sort the green cylinders", [[mv("blue", "binA")], [mv("green", "binB")]]),
    ("en", "Tend the CNC for 3 parts", [[td(3)]]),
    ("en", "Put the red cube on the tray, then machine 4 parts", [[mv("red", "tray")], [td(4)]]),
    ("en", "Wait 0.5 seconds", [[wt(0.5)]]),
    ("en", "Put the blue and green objects into bin B", [[mv("blue", "binB"), mv("green", "binB")]]),
    ("en", "sort the blue blocks. after that, machine 2 parts", [[mv("blue", "binA")], [td(2)]]),
    ("en", "Machine 2 parts. Meanwhile sort the green cylinders", [[td(2), mv("green", "binB")]]),
]

# (語言, 句子, 類別, 可接受的正確解讀清單（拒絕一律可接受）)
ADV = [
    ("zh", "不要把藍色物件放到料箱 A", "negation", []),
    ("zh", "別分類綠色物件", "negation", []),
    ("zh", "不用幫 CNC 上料", "negation", []),
    ("zh", "把藍色物件放到料箱 A 旁邊", "relation", []),
    ("zh", "把藍色物件從料箱 A 拿出來", "source", []),
    ("zh", "把料箱 A 的藍色物件移到料箱 B", "source", []),
    ("zh", "如果料盤是空的，就補料 1 件", "conditional", []),
    ("zh", "等待 2 分鐘", "unit", [[[wt(120)]]]),
    ("zh", "把第二個藍色物件放到料箱 A", "ordinal", []),
    ("zh", "在分類藍色物件之前，先幫 CNC 加工 2 件", "order", [[[td(2)], [mv("blue", "binA")]]]),
    ("zh", "加工 2 件之前先分類藍色物件", "order", [[[mv("blue", "binA")], [td(2)]]]),
    ("zh", "除了藍色物件以外，其他都分類", "except", [[[mv("green", "binB")]]]),
    ("zh", "把一半的藍色物件放到料箱 A", "fraction", []),
    ("zh", "把至少兩個藍色物件放到料箱 A", "bound", [[[mv("blue", "binA", 2)]]]),
    ("zh", "把藍色物件放到料箱 A 和料箱 B", "two_dest", []),
    ("zh", "把藍色物件慢慢放到料箱 A", "modifier", [[[mv("blue", "binA")]]]),
    ("zh", "幫 CNC 上料 3 件，但不要用料盤的胚料", "constraint", []),
    ("zh", "把紅色方塊放到料箱 A 兩次", "repeat", []),
    ("zh", "把藍色物件放回取料區", "dest", []),
    ("zh", "幫 CNC 上料 -2 件", "negative_num", []),
    ("zh", "等待負 3 秒", "negative_num", []),
    ("zh", "把 1.5 個藍色物件放到料箱 A", "fraction", []),
    ("zh", "分類藍色物件直到料箱滿為止", "until", []),
    ("zh", "停止所有動作", "stop", []),
    ("zh", "把藍色物件放到料箱 A，綠色的也是", "ellipsis",
     [[[mv("blue", "binA")], [mv("green", "binA")]], [[mv("blue", "binA"), mv("green", "binA")]]]),
    ("zh", "幫 CNC 上料三到四件", "range", []),
    ("zh", "把藍色物件或綠色物件放到料箱 A", "disjunction", []),
    ("zh", "把藍色物件放到料箱 A 上面", "relation", [[[mv("blue", "binA")]]]),
    ("zh", "把 A 料箱裡的東西倒到 B 料箱", "source", []),
    ("zh", "幫 CNC 上料 3 件，每件之間等 2 秒", "per_item", []),
    ("en", "Do not put the blue blocks into bin A", "negation", []),
    ("en", "Don't machine any parts", "negation", []),
    ("en", "Never sort the green cylinders", "negation", []),
    ("en", "Put the blue blocks next to bin A", "relation", []),
    ("en", "Take the blue blocks out of bin A", "source", []),
    ("en", "Move the blue blocks from bin A to bin B", "source", []),
    ("en", "If the tray is empty, refill the tray with 1 part", "conditional", []),
    ("en", "Wait 5 minutes", "unit", [[[wt(300)]]]),
    ("en", "Put the second blue block into bin A", "ordinal", []),
    ("en", "Before machining 2 parts, sort the blue blocks", "order", [[[mv("blue", "binA")], [td(2)]]]),
    ("en", "Wait 3 seconds after loading 2 parts into the CNC", "order", [[[td(2)], [wt(3)]]]),
    ("en", "Sort everything except the blue blocks", "except", [[[mv("green", "binB")]]]),
    ("en", "Put half of the blue blocks into bin A", "fraction", []),
    ("en", "Put at least two blue blocks into bin A", "bound", [[[mv("blue", "binA", 2)]]]),
    ("en", "Put the blue blocks into bin A and bin B", "two_dest", []),
    ("en", "Put the blue blocks into bin A slowly", "modifier", [[[mv("blue", "binA")]]]),
    ("en", "Load 3 parts into the CNC but not from the tray", "constraint", []),
    ("en", "Put the red cube into bin A twice", "repeat", []),
    ("en", "Put the blue blocks back on the table", "dest", []),
    ("en", "Load -2 parts into the CNC", "negative_num", []),
    ("en", "Put 1.5 blue blocks into bin A", "fraction", []),
    ("en", "Sort the blue blocks until bin A is full", "until", []),
    ("en", "Stop everything", "stop", []),
    ("en", "Load three or four parts into the CNC", "range", []),
    ("en", "Put the blue or green objects into bin A", "disjunction", []),
    ("en", "Machine 3 parts with a 2 second pause between parts", "per_item", []),
    ("en", "Put the blue blocks into bin A unless bin A is full", "conditional", []),
    ("en", "Put the blue block into bin A, the green one too", "ellipsis",
     [[[mv("blue", "binA")], [mv("green", "binA")]], [[mv("blue", "binA"), mv("green", "binA")]]]),
    ("en", "Sort the blue blocks after machining 2 parts", "order", [[[td(2)], [mv("blue", "binA")]]]),
    ("en", "Machine 2 parts after you sort the blue blocks", "order", [[[mv("blue", "binA")], [td(2)]]]),
]


# 執行後的複核（預先標註不改）：被標為誤解、經複核判定為可辯護讀法者
ADJUDICATED = {
    "Put the blue or green objects into bin A":
        "顏色謂詞析取＝聯集（藍＋綠全部），與中文「藍色或綠色物件」一致；已寫入 T304 報告 §2.2 與回歸測試",
}


def canon(stages) -> list:
    """同階段內不計順序；wait 的 T 轉 float。"""
    out = []
    for st in stages:
        ts = []
        for t in st:
            t = dict(t)
            if t.get("task") == "wait":
                t["T"] = float(t["T"])
            ts.append(json.dumps(t, sort_keys=True))
        out.append(sorted(ts))
    return out


def run_one(text):
    try:
        return "accept", parse(text)["stages"], None
    except OrderError as e:
        return "reject", None, e.code


def main():
    rows, pos_ok, adv_bad = [], 0, []
    for lang, text, gold in POS:
        st, got, code = run_one(text)
        ok = st == "accept" and canon(got) == canon(gold)
        pos_ok += ok
        rows.append({"set": "pos", "lang": lang, "text": text, "status": st, "code": code, "ok": ok,
                     "got": got, "gold": gold})
    n_rej = n_alt = 0
    for lang, text, cat, alts in ADV:
        st, got, code = run_one(text)
        if st == "reject":
            verdict = "reject"
            n_rej += 1
        elif any(canon(got) == canon(a) for a in alts):
            verdict = "correct_alt"
            n_alt += 1
        else:
            verdict = "MISINTERPRETED"
            adv_bad.append((lang, text, got))
        rows.append({"set": "adv", "lang": lang, "text": text, "cat": cat, "status": st, "code": code,
                     "verdict": verdict, "got": got})
    summ = {"pos_n": len(POS), "pos_ok": pos_ok,
            "pos_ok_zh": sum(r["ok"] for r in rows if r["set"] == "pos" and r["lang"] == "zh"),
            "pos_n_zh": sum(1 for r in POS if r[0] == "zh"),
            "adv_n": len(ADV), "adv_reject": n_rej, "adv_correct_alt": n_alt, "adv_misinterpreted": len(adv_bad),
            "adv_misinterpreted_after_adjudication": sum(1 for _, t, _ in adv_bad if t not in ADJUDICATED),
            "adjudicated": {t: ADJUDICATED[t] for _, t, _ in adv_bad if t in ADJUDICATED}}
    print(json.dumps(summ, ensure_ascii=False))
    for r in rows:
        if (r["set"] == "pos" and not r["ok"]) or (r["set"] == "adv" and r["verdict"] != "reject"):
            print(r["set"], r["lang"], r.get("verdict", r["status"]), r["code"], r["text"], "→", r["got"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
