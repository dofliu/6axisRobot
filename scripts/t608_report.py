"""T608 LLM 高階指令前端：回應收集、語言層評估與工作站執行。

用法（需 PYTHONPATH=.）：
  python3 scripts/t608_report.py --collect --gguf <檔> --sets dev,test,t304   # 以本機模型收集回應 → data/t608_cache/<模型>.jsonl
  python3 scripts/t608_report.py --collect --claude <模型名> --sets test      # 以雲端 Claude 收集（需 ANTHROPIC_API_KEY，會計費）
  python3 scripts/t608_report.py --exec        # 語句 → 工作站執行（numpy 2.4.6，4 行程）→ data/t608_exec.json
  python3 scripts/t608_report.py --analyse     # 只讀快取，重算全部數字（數秒，不需要模型）
  python3 scripts/t608_report.py --dev         # 開發集逐句列出（調整提示詞與檢查規則時用）

語料：data/t608_corpus.jsonl（dev 40／test 240；語意規格 docs/llm/T608_SEMANTICS.md）、data/t304_corpus.json（T304 手寫 86 句）、
T304 產生器負例（`t304neg`：文法讀不懂而會送進 LLM 的句子）。
判準（測試集收集前提交，見 `CRITERIA`）。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from sixaxis.llmfront import (  # noqa: E402
    FINAL_PREREG,
    CachedBackend,
    FrontConfig,
    LlamaCppBackend,
    compare,
    evidence,
    prompt_sha,
    translate,
)
from sixaxis.orders import Inventory, negative_utterance, plan_program  # noqa: E402

TAG = "2026-12-31_T608a"
CORPUS, CACHE = Path("data/t608_corpus.jsonl"), Path("data/t608_cache")
OUT = Path("docs/test-reports/data") / f"{TAG}.json"
N_T304NEG, N_FRESH, N_HALF = 60, 40, 30


# ====================================================================== 語料
def load_set(name: str) -> list[dict]:
    if name in ("dev", "test"):
        rows = [json.loads(ln) for ln in CORPUS.read_text(encoding="utf-8").splitlines()]
        return [r for r in rows if r["split"] == name]
    if name == "t304":
        c = json.loads(Path("data/t304_corpus.json").read_text(encoding="utf-8"))
        pos = [{"id": f"T{i + 1:02d}", "lang": r["lang"], "text": r["text"], "gold": r["gold"], "tag": "t304"}
               for i, r in enumerate(c["positive"])]
        return pos + [{"id": f"M{i + 1:02d}", "lang": r["lang"], "text": r["text"], "gold": None, "tag": r["code"]}
                      for i, r in enumerate(c["negative"])]
    if name in ("t304neg", "fresh"):
        # t304neg：提交版會送進 LLM 的句子；fresh：看到 t304neg 結果、改為 FINAL_CODES 之後，以新種子產生的 SYNTAX 句子
        # （其他碼由文法直接拒絕，不需要 LLM）
        fresh = name == "fresh"
        rng, out, seen, i = np.random.default_rng([608, 5 if fresh else 3]), [], set(), 0
        while len(out) < (N_FRESH if fresh else N_T304NEG):
            t, code, _ = negative_utterance(rng, "zh" if i % 2 == 0 else "en")
            i += 1
            if (code != "SYNTAX" if fresh else code in FINAL_PREREG) or t in seen:
                continue
            seen.add(t)
            out.append({"id": f"{'H' if fresh else 'G'}{len(out) + 1:02d}", "lang": "zh" if i % 2 else "en", "text": t, "gold": None, "tag": code})
        return out
    raise ValueError(name)


def cache_path(name: str) -> Path:
    return CACHE / f"{name}.jsonl"


# ====================================================================== 收集
def collect(a):
    if a.gguf:
        inner = LlamaCppBackend(a.gguf, n_threads=a.threads)
        path = cache_path(Path(a.gguf).stem)
    else:
        from sixaxis.llmfront import AnthropicBackend

        inner = AnthropicBackend(a.claude, effort=a.effort)
        path = cache_path(f"{a.claude}_{a.effort}")
    b = CachedBackend(a.cache or path, inner)
    t0 = time.time()
    for name in a.sets.split(","):
        rows = half(load_set(name)) if a.half else load_set(name)
        for i, r in enumerate(rows):
            rep = b.complete(r["text"])
            if (i + 1) % 20 == 0 or i + 1 == len(rows):
                print(f"[{name} {i + 1}/{len(rows)}] {time.time() - t0:.0f} s，上一句 {rep.wall_s:.1f} s", flush=True)


# ====================================================================== 評估
def judge(rows, backend, cfg) -> list[dict]:
    out = []
    for r in rows:
        q = translate(r["text"], backend, cfg)
        out.append({"id": r["id"], "lang": r["lang"], "tag": r["tag"], "pos": r["gold"] is not None, "src": q.source,
                    "code": q.code, "issues": q.issues, "res": compare(q.program, r["gold"])})
    return out


def wilson(k, n):
    from sixaxis.stats import wilson as w

    lo, hi = w(k, n)[-2:]
    return [100 * lo, 100 * hi]


def rates(J: list[dict]) -> dict:
    P, N = [j for j in J if j["pos"]], [j for j in J if not j["pos"]]
    c = Counter(j["res"] for j in P)
    fa = sum(j["res"] == "content" for j in N)
    d = {"n_pos": len(P), **{k: c[k] for k in ("exact", "order", "content", "reject")}, "n_neg": len(N), "false_accept": fa}
    if P:
        d["exact_pct"], d["exact_ci"] = 100 * c["exact"] / len(P), wilson(c["exact"], len(P))
    if N:
        d["fa_pct"], d["fa_ci"] = 100 * fa / len(N), wilson(fa, len(N))
    w = c["content"] + fa
    d["wrong"], d["wrong_pct"], d["wrong_ci"] = w, 100 * w / len(J), wilson(w, len(J))
    return d


CONFIGS = {
    "LLM": FrontConfig(grammar_first=False, evidence_gate=False),
    "LLM+證據": FrontConfig(grammar_first=False, evidence_gate=True),
    "文法+LLM": FrontConfig(grammar_first=True, evidence_gate=False, final_codes=FINAL_PREREG),
    "完整": FrontConfig(final_codes=FINAL_PREREG),  # 提交版；判準以此判定
}
FIXED = FrontConfig()  # 看到結果後的預設值：文法的語意碼一律為最終決定


# ====================================================================== 變異測試（不需要 LLM）
MUTATIONS = {
    "count_change": "件數改成別的數字", "count_to_all": "件數改成全部", "all_to_count": "全部改成 1 件",
    "dest_swap": "料箱 A／B 對調（一個任務）", "class_change": "類別換掉（一個任務）", "drop_task": "漏掉一個任務",
    "add_task": "多出一個沒說過的任務", "time_change": "等待時間改掉", "merge_stages": "依序變同時", "split_stage": "同時變依序",
    "reverse_stages": "階段先後顛倒",
}


def mutate(prog: dict, kind: str, rng) -> dict | None:
    """正確程式 → 只錯一處的程式；不適用 → None。"""
    q = json.loads(json.dumps(prog))
    S = q["stages"]
    loc = [(i, j) for i, st in enumerate(S) for j in range(len(st))]

    def pick(f):
        c = [(i, j) for i, j in loc if f(S[i][j])]
        return c[int(rng.integers(len(c)))] if c else None

    if kind in ("count_change", "count_to_all", "all_to_count"):
        ij = pick(lambda t: t["task"] != "wait" and (t["count"] is None) == (kind == "all_to_count"))
        if ij is None:
            return None
        t = S[ij[0]][ij[1]]
        t["count"] = {"count_to_all": None, "all_to_count": 1}.get(kind, (t["count"] or 0) % 6 + 1)
    elif kind == "dest_swap":
        ij = pick(lambda t: t["task"] == "move" and t["to"] != "tray")
        if ij is None:
            return None
        t = S[ij[0]][ij[1]]
        t["to"] = "binB" if t["to"] == "binA" else "binA"
    elif kind == "class_change":
        ij = pick(lambda t: t["task"] == "move" and t["to"] != "tray")
        if ij is None:
            return None
        t = S[ij[0]][ij[1]]
        t["cls"] = str(rng.choice([c for c in ("red", "blue", "green") if c != t["cls"]]))
    elif kind == "time_change":
        ij = pick(lambda t: t["task"] == "wait")
        if ij is None:
            return None
        S[ij[0]][ij[1]]["T"] *= 2
    elif kind == "drop_task":
        if len(loc) < 2:
            return None
        i, j = loc[int(rng.integers(len(loc)))]
        del S[i][j]
        q["stages"] = [st for st in S if st]
    elif kind == "add_task":
        have = {(t.get("cls"), t["task"]) for st in S for t in st}
        new = [t for t in ({"task": "move", "cls": "green", "to": "binB", "count": None}, {"task": "tend", "count": 1},
                           {"task": "move", "cls": "blue", "to": "binA", "count": None}) if (t.get("cls"), t["task"]) not in have]
        if not new:
            return None
        S.append([new[int(rng.integers(len(new)))]])
    elif len(S) < 2 and kind in ("merge_stages", "reverse_stages"):
        return None
    elif kind == "merge_stages":
        k = int(rng.integers(len(S) - 1))
        S[k : k + 2] = [S[k] + S[k + 1]]
    elif kind == "reverse_stages":
        S.reverse()
    elif kind == "split_stage":
        c = [i for i, st in enumerate(S) if len(st) > 1]
        if not c:
            return None
        k = c[int(rng.integers(len(c)))]
        S[k : k + 1] = [[t] for t in S[k]]
    return None if compare(q, prog) == "exact" else q


def mutation_table(rows: list[dict]) -> dict:
    """答案程式各錯一處時，字面證據擋下的比例；另列正確程式被誤擋的比例。"""
    rng = np.random.default_rng([608, 4])
    P = [r for r in rows if r["gold"]]
    out = {"n": len(P), "false_alarm": [r["id"] for r in P if evidence(r["text"], r["gold"])]}
    for k in MUTATIONS:
        n = c = 0
        for r in P:
            q = mutate(r["gold"], k, rng)
            if q is not None:
                n += 1
                c += bool(evidence(r["text"], q))
        out[k] = {"n": n, "caught": c, "ci": wilson(c, n) if n else None}
    return out


# ====================================================================== 工作站執行
PRIMARY = "Qwen3.5-9B-Q4_K_M"
PREREG = "f36af45"  # 提示詞、檢查規則、語料與判準的提交；之後才開始收集測試集回應
INV0 = Inventory(bench={"red": 1, "blue": 2, "green": 2}, tray=3)  # T304 場景的標稱庫存


def exec_job(a) -> dict:
    """一句測試語句 → 完整流程 → 工作站（操作員確認以「複誦與答案相符」模擬；相符與否都執行並記錄）。"""
    from sixaxis.llmfront import run_llm_order
    from sixaxis.orders import expected_final

    r, seed = a
    t0 = time.perf_counter()
    m = run_llm_order(r["text"], CachedBackend(cache_path(PRIMARY)), seed, confirm=lambda q: True, cfg=CONFIGS["完整"], n_tray=3, T_m=15.0)
    d = {"id": r["id"], "seed": seed, "outcome": m["outcome"], "layer": m["layer"], "source": m["source"],
         "res": compare(m["program"], r["gold"]), "error": m.get("error"), "wall_s": time.perf_counter() - t0}
    if m["layer"] == "cell" and m["outcome"] != "rejected":
        want = {f"{k}@{w}": n for (k, w), n in sorted(expected_final(plan_program(r["gold"], INV0)).items())}
        d |= {"makespan": m["makespan"], "goal_ok": m["goal_ok"], "intent_ok": m["final"] == want, "decomp_ok": m["decomp_ok"],
              "order_ok": m["order_ok"], "n_skills": sum(sum(c.values()) for c in m["skills_done"]),
              "disturbed": len(m["disturbed"]), "alarms": len(m["alarms"])}
    else:
        d["n_skills"] = len(m.get("skills", []))
    return d


def run_exec(n_proc: int = 4):
    """測試集所有「答案在標稱庫存下可行」的正例，加上可行性不足的正例（應在手臂移動前拒絕）；種子輪流取 1–12。"""
    from multiprocessing import Pool

    jobs = []
    for i, r in enumerate(x for x in load_set("test") if x["gold"]):
        jobs.append((r, i % 12 + 1))
    t0, out = time.time(), []
    with Pool(n_proc) as p:
        for d in p.imap_unordered(exec_job, jobs):
            out.append(d)
            print(f"[{len(out)}/{len(jobs)} {time.time() - t0:.0f}s] {d['id']} {d['outcome']} {d.get('makespan', '')}", flush=True)
    out.sort(key=lambda d: d["id"])
    Path("data/t608_exec.json").write_text(
        json.dumps({"primary": PRIMARY, "numpy": np.__version__, "runs": out}, ensure_ascii=False, indent=0), encoding="utf-8")


# ====================================================================== 判準（測試集收集前提交）
SECOND = ("Qwen3.5-4B-Q4_K_M",)  # 比較用：同一家族較小的模型（原訂的 2B 因時間不足未執行）
CRITERIA = {
    "L1": "主要模型的完整流程在 120 句測試正例上完全正確 ≥ 70 %，而且高於只用 T304 文法（McNemar p < 0.05）",
    "L2": "完整流程在 240 句測試句上「接受了內容錯誤的程式」（應拒絕卻接受，或任務、件數、目的地、時間不對）≤ 2 %",
    "L3": "字面證據檢查使內容錯誤的接受顯著減少（與沒有檢查的 LLM 比較，McNemar p < 0.05），且正例完全正確的比例損失 ≤ 5 個百分點",
    "L4": "T304 語料不退步：手寫正例 50/50、手寫負例 36 句與產生器負例 60 句誤接受 0",
    "L5": "工作站執行：接受且可行的程式全部完成、終態等於語句的意思；資源不足的程式在手臂移動前拒絕（技能數 0）",
}


def half(rows: list[dict]) -> list[dict]:
    """比較用模型只評估的一半測試集（事先決定）：正例、負例各取排序後的奇數位（60＋60 句）。
    容器重啟後時間不足，實際只跑其中各前 30 句（與結果無關的縮減）。"""
    P, N = [r for r in rows if r["gold"]], [r for r in rows if not r["gold"]]
    return P[::2][:N_HALF] + N[::2][:N_HALF]


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    from scipy.stats import binomtest

    from sixaxis.stats import paired_diff_ci

    n10, n01 = sum(x and not y for x, y in zip(a, b, strict=True)), sum(y and not x for x, y in zip(a, b, strict=True))
    d = paired_diff_ci(n10, n01, len(a))
    return {"n": len(a), "a_only": n10, "b_only": n01, "p": float(binomtest(n10, n10 + n01).pvalue) if n10 + n01 else 1.0,
            "diff_ci": d}


def analyse() -> dict:
    sets = {k: load_set(k) for k in ("test", "t304", "t304neg")}
    wrong = lambda J: [j["res"] == "content" for j in J]  # noqa: E731
    exact = lambda J: [j["res"] == "exact" for j in J if j["pos"]]  # noqa: E731
    D: dict = {"tag": TAG, "criteria": CRITERIA, "prompt_sha": prompt_sha(), "prereg": PREREG, "primary": PRIMARY, "models": {}, "sets": {}}
    D["sets"] = {k: {"n": len(v), "pos": sum(r["gold"] is not None for r in v)} for k, v in sets.items()}
    g = {k: judge(v, None, FrontConfig()) for k, v in sets.items()}
    D["grammar"] = {k: rates(J) for k, J in g.items()}
    D["grammar_codes_test_pos"] = dict(Counter(j["code"] or "ACCEPT" for j in g["test"] if j["pos"]))
    J = {}
    for stem in (PRIMARY, *SECOND):
        b = CachedBackend(cache_path(stem))
        M = {"name": b.name, "params": b.params, "rates": {}}
        for k, rows in sets.items():
            if stem != PRIMARY and k != "test":
                continue
            rows = half(rows) if stem in SECOND else rows
            for c, cfg in CONFIGS.items():
                J[stem, k, c] = judge(rows, b, cfg)
                M["rates"].setdefault(k, {})[c] = rates(J[stem, k, c])
        R = [b.complete(r["text"]) for r in (half(sets["test"]) if stem in SECOND else sets["test"])]
        M["latency"] = {"median": float(np.median([r.wall_s for r in R])), "p90": float(np.percentile([r.wall_s for r in R], 90)),
                        "out_tokens": float(np.mean([r.usage["out"] for r in R])), "in_tokens": float(np.mean([r.usage["in"] for r in R]))}
        full, raw = J[stem, "test", "完整"], J[stem, "test", "LLM"]
        M["gate"] = {"wrong": mcnemar(wrong(raw), wrong(full)), "exact": mcnemar(exact(raw), exact(full))}
        ev = J[stem, "test", "LLM+證據"]
        M["gate_evidence"] = {"wrong": mcnemar(wrong(raw), wrong(ev)), "exact": mcnemar(exact(raw), exact(ev))}
        M["issues_neg"] = dict(Counter(i.split(":")[0] if not i.startswith("stop") else i for j in full if not j["pos"] for i in j["issues"]).most_common())
        M["issues_pos_lost"] = [{"id": a["id"], "issues": a["issues"]} for a, r in zip(full, raw, strict=True)
                                if a["pos"] and r["res"] == "exact" and a["res"] != "exact"]
        D["models"][stem] = M
    # 看到結果後的修正（FIXED）：同一批快取重算，另以新種子的句子驗證
    b = CachedBackend(cache_path(PRIMARY))
    sets["fresh"] = load_set("fresh")
    D["fixed"] = {k: rates(judge(v, b, FIXED)) for k, v in sets.items()}
    D["fixed"]["fresh_llm"] = rates(judge(sets["fresh"], b, CONFIGS["LLM"]))
    t3n = {r["id"]: r["text"] for r in sets["t304neg"]}
    D["t304neg_wrong"] = [{"id": j["id"], "text": t3n[j["id"]], "readback": translate(t3n[j["id"]], b, CONFIGS["完整"]).readback, "code": j["tag"]}
                          for j in J[PRIMARY, "t304neg", "完整"] if j["res"] == "content"]
    fr = {r["id"]: r["text"] for r in sets["fresh"]}
    seen = {r["text"] for k in ("test", "t304", "t304neg") for r in sets[k]} | {r["text"] for r in load_set("dev")}
    D["fresh_repeat"] = sum(t in seen for t in fr.values())
    D["fresh_wrong"] = [{"id": j["id"], "text": fr[j["id"]], "readback": translate(fr[j["id"]], b, FIXED).readback}
                        for j in judge(sets["fresh"], b, FIXED) if j["res"] == "content"]
    D["fixed_lost"] = [r["id"] for r in sets["test"] if r["gold"] and translate(r["text"], b, CONFIGS["完整"]).ok and not translate(r["text"], b, FIXED).ok]
    # 同一半測試集上比較模型大小
    H, D["model_scaling"] = half(sets["test"]), []
    for stem in (*SECOND[::-1], PRIMARY):
        b = CachedBackend(cache_path(stem))
        e = {"label": stem.split("-Q")[0], "latency": float(np.median([b.complete(r["text"]).wall_s for r in H]))}
        D["model_scaling"].append(e | {c: rates(judge(H, b, CONFIGS[c])) for c in ("LLM", "完整")})
    # 主要模型的細目
    full, raw = J[PRIMARY, "test", "完整"], J[PRIMARY, "test", "LLM"]
    rows = {r["id"]: r for r in sets["test"]}
    D["vs_grammar"] = mcnemar(exact(full), exact(g["test"]))
    D["by_lang"] = {ln: rates([j for j in full if j["lang"] == ln]) for ln in ("zh", "en")}
    D["by_tag"] = {str(t): rates([j for j in full if j["tag"] == t]) for t in sorted({str(j["tag"]) for j in full}, key=str)
                   for t in [int(t) if t.isdigit() else t]}
    D["neg_by_rule"] = {str(k): {"n": sum(j["tag"] == k for j in full), "llm": sum(j["tag"] == k and j["res"] == "content" for j in raw),
                                 "full": sum(j["tag"] == k and j["res"] == "content" for j in full)} for k in range(1, 11)}
    b = CachedBackend(cache_path(PRIMARY))
    D["wrong_full"], D["order_full"] = [], []
    for j in full:
        if j["res"] in ("content", "order"):
            q = translate(rows[j["id"]]["text"], b, CONFIGS["完整"])
            D["wrong_full" if j["res"] == "content" else "order_full"].append(
                {"id": j["id"], "text": rows[j["id"]]["text"], "readback": q.readback, "pos": j["pos"], "source": q.source})
    D["wrong_llm"] = []  # 沒有檢查時接受的錯誤，附完整流程擋下的原因
    for j, z in zip(raw, full, strict=True):
        if j["res"] == "content":
            q = translate(rows[j["id"]]["text"], b, CONFIGS["LLM"])
            D["wrong_llm"].append({"id": j["id"], "text": rows[j["id"]]["text"], "readback": q.readback, "pos": j["pos"], "source": q.source,
                                   "blocked_by": z["issues"] or [z["code"]] if z["res"] == "reject" else None})
    # 內容錯誤的提案中，資源規劃也擋不住（標稱庫存下會真的執行）的數目
    hz = {}
    for c in ("LLM", "完整"):
        n = 0
        for j in J[PRIMARY, "test", c]:
            if j["res"] == "content":
                n += translate(rows[j["id"]]["text"], b, CONFIGS[c], INV0).ok
        hz[c] = n
    D["would_run"] = hz
    D["source_test"] = dict(Counter(f"{j['src']}:{'ok' if j['code'] is None else j['code']}" for j in full))
    D["mutation"] = mutation_table(sets["test"])
    E = json.loads(Path("data/t608_exec.json").read_text(encoding="utf-8")) if Path("data/t608_exec.json").exists() else None
    if E:
        X = E["runs"]
        ran = [x for x in X if x["layer"] == "cell" and x["outcome"] != "rejected"]
        rej = [x for x in X if x["layer"] == "cell" and x["outcome"] == "rejected"]
        D["exec"] = {"numpy": E["numpy"], "n": len(X), "front_rejected": sum(x["layer"] == "front" for x in X), "ran": len(ran),
                     "success": sum(x["outcome"] == "success" for x in ran), "goal_ok": sum(x["goal_ok"] for x in ran),
                     "intent_ok": sum(x["intent_ok"] for x in ran), "disturbed": sum(x["disturbed"] for x in ran),
                     "skills": sum(x["n_skills"] for x in ran), "plan_rejected": len(rej),
                     "plan_codes": dict(Counter(x["error"]["code"] for x in rej)), "skills_rejected": sum(x["n_skills"] for x in rej),
                     "makespan": [min(x["makespan"] for x in ran), max(x["makespan"] for x in ran)],
                     "not_ok": [x for x in ran if x["outcome"] != "success" or not x["intent_ok"]]}
    P = D["models"][PRIMARY]
    f = P["rates"]["test"]["完整"]
    t3, tn = P["rates"]["t304"]["完整"], P["rates"]["t304neg"]["完整"]
    D["verdict"] = {
        "L1": f["exact_pct"] >= 70 and D["vs_grammar"]["p"] < 0.05 and D["vs_grammar"]["a_only"] > D["vs_grammar"]["b_only"],
        "L2": f["wrong_pct"] <= 2.0,
        "L3": P["gate_evidence"]["wrong"]["p"] < 0.05 and P["gate_evidence"]["wrong"]["a_only"] > P["gate_evidence"]["wrong"]["b_only"]
        and P["rates"]["test"]["LLM"]["exact_pct"] - P["rates"]["test"]["LLM+證據"]["exact_pct"] <= 5.0,
        "L4": t3["exact"] == 50 and t3["false_accept"] == 0 and tn["false_accept"] == 0,
        "L5": bool(E) and all(x["outcome"] == "success" and x["intent_ok"] for x in ran if x["res"] in ("exact", "order"))
        and D["exec"]["skills_rejected"] == 0,
    }
    OUT.write_text(json.dumps(D, ensure_ascii=False, indent=1), encoding="utf-8")
    return D


def dev_listing(path: str):
    b = CachedBackend(path)
    for r in load_set("dev"):
        q = translate(r["text"], b)
        raw = translate(r["text"], b, CONFIGS["LLM"])
        a, z = compare(raw.program, r["gold"]), compare(q.program, r["gold"])
        want = "exact" if r["gold"] else "reject"
        if a != want or z != want:
            print(f"{r['id']} LLM={a} 完整={z}({q.source}) {q.issues or q.code or ''}\n   {r['text']}\n   {b.complete(r['text']).text}")
    for k, c in CONFIGS.items():
        print(k, rates(judge(load_set("dev"), b, c)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--gguf")
    ap.add_argument("--claude")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sets", default="dev")
    ap.add_argument("--cache")
    ap.add_argument("--dev", metavar="CACHE")
    ap.add_argument("--exec", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--half", action="store_true", help="測試集只收集事先決定的一半（比較用模型）")
    a = ap.parse_args()
    if a.collect:
        collect(a)
    if a.dev:
        dev_listing(a.dev)
    if a.exec:
        run_exec()
    if a.analyse:
        D = analyse()
        print(json.dumps({k: D[k] for k in ("verdict", "grammar", "vs_grammar", "wrong_full", "order_full", "mutation", "would_run")},
                         ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
