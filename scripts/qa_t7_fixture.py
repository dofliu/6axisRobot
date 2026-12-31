"""QA 2026-12-09：T208d 取料前推移注入器（`CellFaultInjector._displace`）的落點與靜態場景體（治具、料盤）重疊。

`_displace` 只以「與其他物件中心距 ≥ 75 mm、中心在 ZONE 內縮 35 mm」選落點，不檢查靜態體；ZONE（y ≤ 0.115 m）
與治具後擋板 `fix_back`（x 0.475–0.485、y 0.09–0.19 m、高 30 mm）重疊。F002 的 overlap_mm 只量其他物件/料盤零件，
看不到這種重疊。瞬移進靜態體後，接觸求解以 ~1.5 m/s 把物件彈出（QA seed 61：紅方塊與治具重疊 17.8 mm → 撞上綠柱並推動 20 mm）。

本腳本對既有評估中所有推移回合，重建同種子場景（不推進模擬），把被推移物件放到紀錄的落點（原姿態），
量測與每個靜態體／其他物件的有號距離（< 0 為穿透；工作台面下的靜止接觸不計），並列出該回合的結果。

資料來源：data/2026-12-08_F002.json（T208d 推移 seed 1–44、T304 推移 18 回合；兩臂推移前軌跡相同，取 f002=True 臂）、
docs/qa/data/2026-12-09_T7_repro.json 的原始快取（QA 新保留種子 45–66、T304 新種子，$QA_RAW）。

PYTHONPATH=.:scripts python3 scripts/qa_t7_fixture.py → docs/qa/data/2026-12-09_fixture_overlap.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F002 = ROOT / "data" / "2026-12-08_F002.json"
RAW = Path(os.environ.get("QA_RAW", "/tmp/qa_t7_raw.jsonl"))
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-09_fixture_overlap.json"
T304_PROGS = {"P1": "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件", "P7": "Sort all objects while machining 4 parts"}


def cases() -> list[dict]:
    out = []
    D = json.loads(F002.read_text())
    for r in D["results"]:
        if r["kind"] in ("t208d", "t304") and r["f002"] and r["faults"]:
            f = r["faults"][0]
            out.append({"src": "F002", "kind": r["kind"], "name": r["name"], "seed": r["seed"], "nth": r.get("nth"),
                        "from": f.get("from"), "to": f.get("to"), "cls": f.get("cls"), "outcome": r["outcome"],
                        "overlap_mm_items": f.get("overlap_mm")})
    if RAW.exists():
        for ln in RAW.read_text().splitlines():
            d = json.loads(ln)
            j, r = d["job"], d["res"]
            if j[0] == "held" or (j[0] == "t304" and j[4]):
                fs = [f for f in r.get("faults", []) if isinstance(f, dict) and f.get("to")]
                if not fs:
                    continue
                f = fs[0]
                kind, name, seed, nth = (("t208d", "move", j[1], None) if j[0] == "held"
                                         else ("t304", j[1], j[3], j[2]))
                out.append({"src": "QA", "kind": kind, "name": name, "seed": seed, "nth": nth, "from": f.get("from"),
                            "to": f.get("to"), "cls": f.get("cls"), "outcome": r["outcome"],
                            "overlap_mm_items": f.get("overlap_mm")})
    return out


def job(c: dict) -> dict:
    import pybullet as pb

    from sixaxis.guard import GuardCell, GuardConfig, scenarios
    from sixaxis.ordercell import OrderCell
    from sixaxis.taskcell import CellConfig

    if c["kind"] == "t208d":
        cell = GuardCell(ccfg=CellConfig(policy="bt", seed=c["seed"], T_m=15.0, t_limit=1.0, seg_fix=False, contact_fix=False),
                         gcfg=GuardConfig(guard=True), inject=tuple(scenarios(c["seed"])["move"]))
    else:
        cell = OrderCell(ccfg=CellConfig(policy="bt", seed=c["seed"], T_m=15.0, n_tray=3, t_limit=1.0, seg_fix=False, contact_fix=False),
                         gcfg=GuardConfig(guard=True), inject=(), program=T304_PROGS[c["name"]])
    try:
        cid = cell.s.cid
        it = min((x for x in cell.items if x.cls == c["cls"]),
                 key=lambda x: np.hypot(*(np.array(pb.getBasePositionAndOrientation(x.body, physicsClientId=cid)[0][:2])
                                          - np.array(c["from"]))))
        p, q = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
        err_from = float(np.hypot(p[0] - c["from"][0], p[1] - c["from"][1]))
        pb.resetBasePositionAndOrientation(it.body, [c["to"][0], c["to"][1], p[2]], q, physicsClientId=cid)
        names = {v: k for k, v in cell.s.wc.bodies.items()}
        items = {x.body: x.cls for x in cell.items}
        res = {}
        for k in range(pb.getNumBodies(physicsClientId=cid)):
            b = pb.getBodyUniqueId(k, physicsClientId=cid)
            if b == it.body or b == cell.s.sim.id or names.get(b) == "bench":
                continue
            cp = pb.getClosestPoints(it.body, b, 0.03, physicsClientId=cid)
            if cp:
                nm = names.get(b) or (f"item:{items[b]}" if b in items else f"body{b}")
                res[nm] = round(float(min(x[8] for x in cp)) * 1e3, 2)
        static = {k: v for k, v in res.items() if not k.startswith("item:")}
        return {**c, "err_from_mm": round(err_from * 1e3, 3), "dist_mm": res,
                "static_min_mm": min(static.values()) if static else None,
                "static_min_body": min(static, key=static.get) if static else None,
                "items_min_mm": min((v for k, v in res.items() if k.startswith("item:")), default=None)}
    finally:
        cell.close()


def main():
    cs = cases()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as p:
        rows = p.map(job, cs)
    pen = [r for r in rows if r["static_min_mm"] is not None and r["static_min_mm"] < 0]
    out = {"n": len(rows), "n_static_overlap": len(pen),
           "by_outcome": {o: [sum(1 for r in rows if r["outcome"] == o and r in pen),
                              sum(1 for r in rows if r["outcome"] == o)] for o in sorted({r["outcome"] for r in rows})},
           "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    for r in rows:
        if r in pen or r["outcome"] != "success":
            print(r["src"], r["kind"], r["name"], r["seed"], r["nth"], r["outcome"], "static",
                  r["static_min_body"], r["static_min_mm"], "items", r["items_min_mm"], "err_from", r["err_from_mm"])
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
