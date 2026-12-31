"""T304 高階任務指令：語言層解析正確率 ＋ 工作站執行成功率評估。

用法（需 PYTHONPATH=.）：
  python3 scripts/t304_report.py --lang       # 語言層（數秒）→ data/<TAG>_lang.json
  python3 scripts/t304_report.py --exec       # 9 程式 × 種子 1–12 ＋ 6 不可行程式 × 12（4 行程 ≈ 16 分鐘）→ _exec.json
  python3 scripts/t304_report.py --faults     # P1/P7 × T208d 故障 × 觸發序號（4 行程 ≈ 15 分鐘）→ _faults.json
  python3 scripts/t304_report.py --summary    # 讀 JSON 印出報告表格
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

TAG = "2026-12-07_T304"
DATA = Path("data")
SEEDS = list(range(1, 13))
N_TRAY, T_M = 3, 15.0

PROGS = {
    "P1": "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件",
    "P2": "把藍色物件放到料箱 B，同時把綠色圓柱放到料箱 A",
    "P3": "幫 CNC 加工 2 件，同時分類藍色物件",
    "P4": "幫 CNC 加工 2 件，然後分類藍色物件",
    "P5": "把 1 個綠色圓柱放到料箱 B，然後把一個藍色長方柱放到 A 箱",
    "P6": "補料 1 件，然後幫 CNC 上料 4 件",
    "P7": "Sort all objects while machining 4 parts",
    "P8": "Machine 3 parts, then put the green cylinders into bin B and put the blue blocks into bin A",
    "P9": "Machine 4 parts, then sort all objects",
}
REJECT = {
    "R1": ("幫 CNC 上料 5 件", "INSUFFICIENT"),
    "R2": ("把紅色物件放到料箱 A，同時幫 CNC 上料 4 件", "CONFLICT"),
    "R3": ("把藍色和綠色物件放到料箱 A", "CAPACITY"),
    "R4": ("把紅色物件放到料箱 A，然後幫 CNC 上料 4 件", "INSUFFICIENT"),
    "R5": ("Put 3 blue blocks into bin A", "INSUFFICIENT"),
    "R6": ("把紅色方塊放到料箱 A，然後把所有藍色物件放到料箱 A", "CAPACITY"),
}
FAULT_PROGS = ("P1", "P7")
FAULT_KINDS = ("no_close_tr", "drop", "no_open_tr", "move")
# F001（2026-12-08）之後 `CellConfig.low_release`／`GuardConfig.recount` 預設 True；本報告數字以修正前行為（在搬運高度張爪）產生，
# 為維持可重現固定 False（標稱/拒絕回合不經過該分支，兩者相同）。修正後的比較見 scripts/f001_report.py
F001 = False
F002 = False  # F002（預觸防護下降）之前的行為：重現 T304 報告
F003 = False  # F003（鬆爪接觸修正＋未張開原因判別）之前的行為


# ====================================================================== 語言層
def lang_eval() -> dict:
    from sixaxis.orders import (
        OrderError,
        negative_utterance,
        normalize,
        parse,
        perturb,
        realize,
        sample_program,
        to_text,
    )

    out: dict = {}

    def tryparse(t):
        try:
            return parse(t), None
        except OrderError as e:
            return None, e

    # 1. 手寫語料（開發集）
    corp = json.loads(Path("data/t304_corpus.json").read_text())
    pos_ok = {"zh": [0, 0], "en": [0, 0]}
    fails = []
    for c in corp["positive"]:
        p, e = tryparse(c["text"])
        ok = p == c["gold"]
        pos_ok[c["lang"]][0] += ok
        pos_ok[c["lang"]][1] += 1
        if not ok:
            fails.append({"text": c["text"], "got": p, "err": e.as_dict() if e else None})
    neg = Counter()
    neg_conf = Counter()
    for c in corp["negative"]:
        p, e = tryparse(c["text"])
        got = "ACCEPT" if e is None else e.code
        neg_conf[(c["code"], got)] += 1
        neg["ok" if got == c["code"] else ("accept" if got == "ACCEPT" else "wrong")] += 1
    out["hand"] = {
        "pos": pos_ok,
        "neg": dict(neg),
        "n_neg": len(corp["negative"]),
        "fails": fails,
        "neg_conf": {f"{a}->{b}": n for (a, b), n in neg_conf.items()},
    }

    # 2. 隨機生成：正例（多樣說法）、書寫擾動、正規說法往返
    def gen_pos(seed, n, pert):
        rng = np.random.default_rng(seed)
        res = {"zh": [0, 0], "en": [0, 0]}
        bad, ns, nt, us = [], Counter(), Counter(), []
        for i in range(n):
            lang = "zh" if i % 2 == 0 else "en"
            p = sample_program(rng)
            t = realize(p, rng, lang)
            if pert:
                t = perturb(t, rng, lang)
            w = time.perf_counter()
            q, e = tryparse(t)
            us.append((time.perf_counter() - w) * 1e6)
            ok = q == p
            res[lang][0] += ok
            res[lang][1] += 1
            ns[len(p["stages"])] += 1
            nt[sum(len(s) for s in p["stages"])] += 1
            if not ok and len(bad) < 20:
                bad.append({"text": t, "gold": p, "got": q, "err": e.as_dict() if e else None})
        return {
            "acc": res,
            "fails": bad,
            "stages_hist": dict(ns),
            "tasks_hist": dict(nt),
            "us_median": float(np.median(us)),
            "us_p99": float(np.percentile(us, 99)),
        }

    out["gen"] = gen_pos(304, 10000, False)
    out["pert"] = gen_pos(3041, 4000, True)
    rng = np.random.default_rng(3042)
    canon = {"zh": 0, "en": 0}
    for i in range(2000):
        p = sample_program(rng)
        for lang in canon:
            canon[lang] += parse(to_text(p, lang)) == p
    out["canonical"] = {"n": 2000, **canon}
    # JSON 形式：{"tasks": [...]}（parallel 成組）與正規形 {"stages": ...} 等價
    rng = np.random.default_rng(3043)
    js = 0
    for _ in range(2000):
        p = sample_program(rng)
        tasks = [st[0] if len(st) == 1 else {"parallel": st} for st in p["stages"]]
        js += normalize(json.dumps({"tasks": tasks})) == p and normalize(p) == p
    out["json"] = {"n": 2000, "ok": js}

    # 3. 負例：隨機合法程式中插入一個不合法子句
    rng = np.random.default_rng(3044)
    conf = Counter()
    res = Counter()
    bad = []
    for i in range(8000):
        lang = "zh" if i % 2 == 0 else "en"
        t, code, ci = negative_utterance(rng, lang)
        p, e = tryparse(t)
        got = "ACCEPT" if e is None else e.code
        conf[(lang, code, got)] += 1
        if e is None:
            res["accept"] += 1
        elif e.code == code and e.clause == ci:
            res["ok"] += 1
        elif e.code == code:
            res["code_ok_clause_wrong"] += 1
        else:
            res["wrong_code"] += 1
        if (e is None or e.code != code or e.clause != ci) and len(bad) < 20:
            bad.append(
                {"text": t, "code": code, "clause": ci, "got": got, "got_clause": e.clause if e else None}
            )
    out["neg"] = {
        "n": 8000,
        **dict(res),
        "fails": bad,
        "conf": {f"{lang}|{a}->{b}": n for (lang, a, b), n in sorted(conf.items())},
    }
    return out


# ====================================================================== 執行
def _slim(m: dict) -> dict:
    drop = ("skills", "stage_log", "plan", "tick_ms", "faults")
    s = {k: v for k, v in m.items() if k not in drop}
    s["skills"] = [
        {k: r.get(k) for k in ("action", "stage", "ok", "t0", "t1", "src", "cls", "lost", "escalated")}
        for r in m.get("skills", [])
    ]
    if "stage_log" in m:
        s["stage_log"] = [{k: v for k, v in st.items() if k != "decisions"} for st in m["stage_log"]]
        s["decisions"] = [[(round(t, 2), a, st) for t, a, st in sl["decisions"]] for sl in m["stage_log"]]
    if "plan" in m:
        s["plan_skills"] = m["plan"]["skills"]
        s["plan_stages"] = [st["skills"] for st in m["plan"]["stages"]]
    if "tick_ms" in m:
        s["tick_ms_med"] = float(np.median(m["tick_ms"])) if m["tick_ms"] else None
        s["tick_ms_max"] = float(np.max(m["tick_ms"])) if m["tick_ms"] else None
    if "faults" in m:
        s["faults"] = m["faults"]
    return s


def job(a):
    from sixaxis.guard import CellFault
    from sixaxis.ordercell import run_order

    kind, name, seed, extra = a
    if kind == "nominal":
        m = run_order(PROGS[name], seed=seed, n_tray=N_TRAY, T_m=T_M, f001=F001, f002=F002, f003=F003, f006=False, f013=False)
    elif kind == "reject":
        m = run_order(REJECT[name][0], seed=seed, n_tray=N_TRAY, T_m=T_M, f001=F001, f002=F002, f003=F003, f006=False, f013=False)
        m["expect_code"] = REJECT[name][1]
    else:
        fk, nth = extra
        base = fk.replace("_tr", "")
        m = run_order(PROGS[name], seed=seed, n_tray=N_TRAY, T_m=T_M, faults=[CellFault(base, nth=nth)],
                      f001=F001, f002=F002, f003=F003, f005=False, f006=False, f013=False)
        m["fault"], m["nth"] = fk, nth
    m["name"], m["kind"] = name, kind
    return _slim(m)


def n_events(name: str) -> dict:
    """觸發事件數（標稱）：夾爪閉合＝張開＝抬升＝Σ 技能數；取料區下降＝sort＋refill＋取料區上料。"""
    from sixaxis.orders import Inventory, normalize, plan_program

    inv = Inventory(bench={"red": 1, "blue": 2, "green": 2}, tray=N_TRAY)
    pl = plan_program(normalize(PROGS[name]), inv)
    sk = pl.skills
    grips = sum(sk.values())
    bench = sk["sort"] + sk["refill"] + sum(s.from_bench for s in pl.stages)
    return {"no_close_tr": grips, "drop": grips, "no_open_tr": grips, "move": bench}


def run_jobs(jobs, path: Path):
    t0 = time.time()
    res = []
    with Pool(4) as p:
        for i, m in enumerate(p.imap_unordered(job, jobs)):
            res.append(m)
            print(
                f"[{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {m['kind']} {m['name']} s{m['seed']} "
                f"{m.get('fault', '')}{m.get('nth', '')} → {m['outcome']} T={m['makespan']:.1f} "
                f"wall={m['wall_s']:.1f}",
                flush=True,
            )
    res.sort(key=lambda m: (m["kind"], m["name"], m.get("fault", ""), m.get("nth", 0), m["seed"]))
    path.write_text(
        json.dumps(
            {"tag": TAG, "wall_total_s": time.time() - t0, "results": res}, ensure_ascii=False, default=str
        )
    )
    print("wrote", path, f"{time.time() - t0:.0f}s")


# ====================================================================== 摘要
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summary():
    from scipy import stats

    L = json.loads((DATA / f"{TAG}_lang.json").read_text())
    print("## 語言層")
    h = L["hand"]
    print(f"手寫正例 zh {h['pos']['zh']} en {h['pos']['en']}；負例 {h['neg']} / {h['n_neg']}")
    for k in ("gen", "pert"):
        g = L[k]
        n = sum(v[1] for v in g["acc"].values())
        ok = sum(v[0] for v in g["acc"].values())
        lo, hi = wilson(ok, n)
        print(
            f"{k}: {ok}/{n} ({100 * ok / n:.2f} %, Wilson [{100 * lo:.2f}, {100 * hi:.2f}]) zh {g['acc']['zh']} "
            f"en {g['acc']['en']} 中位 {g['us_median']:.0f} µs p99 {g['us_p99']:.0f} µs stages {g['stages_hist']}"
        )
    print("canonical", L["canonical"], "json", L["json"])
    ng = L["neg"]
    lo, hi = wilson(ng.get("accept", 0), ng["n"])
    print(f"neg: {ng}"[:300], f"誤接受 Wilson 上界 {100 * hi:.3f} %")

    E = json.loads((DATA / f"{TAG}_exec.json").read_text())["results"]
    print("\n## 標稱執行")
    print(
        "| 程式 | n | 成功 | 終態正確 | 拆解正確 | 階段順序 | 完工時間 [s] 平均 ± SD | 各階段 [s] | 誤碰 | wall [s] |"
    )
    for nm in PROGS:
        r_all = [m for m in E if m["kind"] == "nominal" and m["name"] == nm]
        rej_n = [m for m in r_all if m["outcome"] == "rejected"]
        for m in rej_n:
            print(f"  {nm} s{m['seed']} 執行前拒絕：{m['error']['code']} {m['error']['message']}")
        r = [m for m in r_all if m["outcome"] != "rejected"]
        T = np.array([m["makespan"] for m in r])
        st = np.array([m["stage_time"] for m in r])
        print(
            f"| {nm} | {len(r)} | {sum(m['success'] for m in r)} | {sum(m['goal_ok'] for m in r)} | "
            f"{sum(m['decomp_ok'] for m in r)} | {sum(m['order_ok'] for m in r)} | {T.mean():.1f} ± {T.std(ddof=1):.1f} | "
            f"{' / '.join(f'{x:.1f}' for x in st.mean(0))} | {sum(len(m['disturbed']) for m in r)} | "
            f"{np.mean([m['wall_s'] for m in r]):.1f} |"
        )
    allr = [m for m in E if m["kind"] == "nominal" and m["outcome"] != "rejected"]
    k = sum(m["success"] for m in allr)
    lo, hi = wilson(k, len(allr))
    print(f"全部 {k}/{len(allr)}，Wilson [{100 * lo:.1f}, {100 * hi:.1f}] %")
    for a, b in (("P3", "P4"), ("P7", "P9")):
        ta = {m["seed"]: m["makespan"] for m in E if m["name"] == a and m["outcome"] != "rejected"}
        tb = {m["seed"]: m["makespan"] for m in E if m["name"] == b and m["outcome"] != "rejected"}
        s = sorted(set(ta) & set(tb))
        d = np.array([tb[x] - ta[x] for x in s])
        tt = stats.ttest_rel([tb[x] for x in s], [ta[x] for x in s])
        wx = stats.wilcoxon(d)
        ci = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
        print(
            f"{b}（依序）− {a}（並行）：{d.mean():.1f} ± {d.std(ddof=1):.1f} s，95 % CI [{ci[0]:.1f}, {ci[1]:.1f}]，"
            f"配對 t p = {tt.pvalue:.2g}，Wilcoxon p = {wx.pvalue:.2g}，並行較快 {int((d > 0).sum())}/{len(d)}"
        )
        # 週期模型（T112/T208a：側工作 ≤ 加工窗即不延長週期）預測：
        #   並行完工時間 ≈ 依序時的「只加工」階段時間；節省 ≈ 依序時的側工作階段時間
        st_b = {m["seed"]: m["stage_time"] for m in E if m["name"] == b and m["outcome"] != "rejected"}
        side = np.array([st_b[x][1] for x in s])
        tend_only = np.array([st_b[x][0] for x in s])
        par = np.array([ta[x] for x in s])
        print(
            f"  模型：節省 {d.mean():.2f} s vs 依序側工作階段 {side.mean():.2f} s（比 {np.mean(d / side):.3f}，"
            f"逐種子差 {np.mean(d - side):+.2f} ± {np.std(d - side, ddof=1):.2f} s）；並行 − 只加工階段 "
            f"{np.mean(par - tend_only):+.2f} ± {np.std(par - tend_only, ddof=1):.2f} s"
        )
    rej = [m for m in E if m["kind"] == "reject"]
    print("\n## 不可行指令（拒絕）")
    for nm in REJECT:
        r = [m for m in rej if m["name"] == nm]
        print(
            f"{nm} {REJECT[nm][1]}: 拒絕 {sum(m['outcome'] == 'rejected' for m in r)}/{len(r)}，碼正確 "
            f"{sum(m.get('error', {}).get('code') == m['expect_code'] for m in r)}，手臂技能數 "
            f"{sum(m.get('n_skills', 0) for m in r)}，例：{r[0].get('error', {}).get('message')}"
        )
    tick = [m["tick_ms_med"] for m in allr if m.get("tick_ms_med") is not None]
    print(
        f"tick 中位 {np.median(tick):.2f} ms；parse {np.median([m['parse_ms'] for m in allr]):.3f} ms；"
        f"plan {np.median([m['plan_ms'] for m in allr]):.3f} ms"
    )

    fp = DATA / f"{TAG}_faults.json"
    if fp.exists():
        F = json.loads(fp.read_text())["results"]
        print("\n## 故障注入")
        print("| 程式 | 故障 | n | 觸發 | 成功 | 升級 | 靜默 | 停機 | 恢復事件 | 完工時間 [s] |")
        for nm in FAULT_PROGS:
            for fk in FAULT_KINDS:
                r = [m for m in F if m["name"] == nm and m["fault"] == fk]
                if not r:
                    continue
                oc = Counter(m["outcome"] for m in r)
                fired = sum(any(f.get("fired") for f in m.get("faults", [])) for m in r)
                rec = sum(len(m["recoveries"]) for m in r)
                print(
                    f"| {nm} | {fk} | {len(r)} | {fired} | {oc['success']} | {oc['escalated']} | {oc['silent']} | "
                    f"{oc['halted']} | {rec} | {np.mean([m['makespan'] for m in r]):.1f} |"
                )
        k = sum(m["outcome"] == "success" for m in F)
        lo, hi = wilson(k, len(F))
        print(
            f"全部 {k}/{len(F)}，Wilson [{100 * lo:.1f}, {100 * hi:.1f}]；silent {sum(m['outcome'] == 'silent' for m in F)}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", action="store_true")
    ap.add_argument("--exec", action="store_true")
    ap.add_argument("--faults", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    if a.lang:
        t = time.time()
        L = lang_eval()
        L["wall_s"] = time.time() - t
        (DATA / f"{TAG}_lang.json").write_text(json.dumps(L, ensure_ascii=False, indent=1, default=str))
        print("lang done", f"{L['wall_s']:.1f}s")
    if a.exec:
        jobs = [
            ("nominal", nm, s, None)
            for s in SEEDS
            for nm in ("P7", "P9", "P6", "P8", "P1", "P4", "P3", "P2", "P5")
        ]
        jobs += [("reject", nm, s, None) for s in SEEDS for nm in REJECT]
        run_jobs(jobs, DATA / f"{TAG}_exec.json")
    if a.faults:
        jobs = []
        for nm in FAULT_PROGS:
            ne = n_events(nm)
            for fk in FAULT_KINDS:
                jobs += [("fault", nm, nth, (fk, nth)) for nth in range(1, ne[fk] + 1)]
        jobs.sort(key=lambda j: j[1] != "P7")
        run_jobs(jobs, DATA / f"{TAG}_faults.json")
    if a.summary:
        summary()


if __name__ == "__main__":
    main()
