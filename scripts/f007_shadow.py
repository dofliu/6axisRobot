"""F007 關（F006 行為）的班次以只讀方式跑閉包分析（影子模式）：記錄 R 成員進出與班末 F007 稽核會標記的件，
不據此行動（不升級、不改 loadable）——量測舊行為「靜默」留下多少死結件。快取 data/f007_runs/shadow_<seed>.json。

用法：PYTHONPATH=.:scripts python3 scripts/f007_shadow.py 5 [1 ...]
"""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

CACHE = Path("data/f007_runs")


def shadow(seed: int) -> dict:
    out = CACHE / f"shadow_{seed}.json"
    if out.exists():
        return json.loads(out.read_text())
    import pybullet as pb

    from sixaxis.deadlock import DL_ESC, analyse
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig, ShiftFaultCell
    from sixaxis.taskcell import where

    w = time.time()
    c = ShiftFaultCell(scfg=ShiftConfig(seed=seed, T_a=15.0, T_shift=1800.0, deadlock_fix=False, contact_fix=False),
                       fcfg=FaultConfig(rate_h=20.0))
    obs0 = c.observe
    st = {"key": None, "a": None, "keep": None}
    log: list = []

    def observe(bb):
        obs0(bb)
        c._track_dwell()  # 只讀
        tg = c._dl_targets(bb)
        key = (id(c.dets), tuple(id(d) for d, _ in tg))
        if st["key"] != key:
            tid = {id(d) for d, _ in tg}
            st.update(key=key, a=analyse([d for d, _ in tg], [d for d in c.dets if id(d) not in tid], c._static_fp()),
                      keep=c.dets)
        a = st["a"]
        inR = {id(d) for d in a.R}
        for d, it in tg:
            since = getattr(it, "dl_since", None)
            if id(d) in inR and since is None:
                it.dl_since = c.t
                log.append({"t": c.t, "ev": "enter", "cls": it.cls, "body": it.body, "kind": a.status[id(d)],
                            "xy": [float(v) for v in d.xy]})
            elif id(d) not in inR and since is not None:
                log.append({"t": c.t, "ev": "exit", "cls": it.cls, "body": it.body, "dur": c.t - since})
                it.dl_since = None

    c.observe = observe
    try:
        m = c.run()
        stuck = []
        for b in c.s.wc.parts:
            why = c._stuck(b)
            if why is not None:
                p = pb.getBasePositionAndOrientation(b, physicsClientId=c.s.cid)[0]
                it, _ = c._owners(b)
                stuck.append({"body": b, "cls": c._cls_of(b), "why": why, "pos": [float(v) for v in p],
                              "since": getattr(it, "dl_since", None), "where": where(p)})
        r = {"seed": seed, "finished": m["finished"], "sorted": m["sorted"], "operator": [o["why"] for o in m["operator"]],
             "downtime": m["downtime"], "t_end": c.t, "t0": c.t0, "dl": log, "stuck_end": stuck, "DL_ESC": DL_ESC,
             "wall": time.time() - w, "numpy": np.__version__}
    finally:
        c.close()
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, ensure_ascii=False, default=float))
    return r


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1:]] or [5]
    with Pool(len(seeds)) as p:
        for r in p.imap_unordered(shadow, seeds):
            print(r["seed"], r["finished"], r["sorted"], r["operator"], "stuck_end", r["stuck_end"], flush=True)
