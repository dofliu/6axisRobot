"""T504 研究定位與投稿規劃（Phase 9 論文 T801–T803 共用）。

* **投稿目標查證**（`docs/papers/data/venues.json`）：每個期刊／研討會的事實
  （截稿日、篇幅、格式、AI 使用揭露規定、審查方式、範圍）都附來源網址與**逐字原句**
  （查證當天以 WebFetch 讀取官方頁面；官方頁面不可讀時以 WebSearch 摘要，並標 ``websearch-snippet``）。
  `check_venues` 離線檢查：事實值中的數字須出現在原句中（含英文數字詞）、截稿日為 ISO 日期且原句含同一日期
  （日期與標籤在頁面上分開顯示時，另記頁面顯示的日期字串 ``shown``）、
  2027 年的值未公布時只能標 ``precedent``（上一屆規則）或 ``unconfirmed``。
  角色：首選／備選／出版者規定／排除（附排除理由）。
  官方網站對腳本請求回 403（ieee.org、ieee-ras.org、acm.org），所以不做腳本式重抓；
  原句是唯一的證據，入庫供審查。
* **新穎性缺口**：T501–T503 文獻回顧第 4 節定位表的每一列對應到論文（`ROW_PAPERS`），依定位關鍵詞
  （沿用／同類／延伸／未見報告；T501 為一致／矛盾判定）彙總（`positioning_inventory`）。
* **預算與時程估計**（`t602_budget`、`schedule`）：T602 的訓練預算由 `models/*_log.json` 的最終模型核·時推得；
  其餘 ROADMAP 項目以「每項開發執行次數」的假設值排程（假設列於 `RUN_ASSUMPTIONS`，報告中逐項說明）。
* **論文文件檢查**（`check_doc`）：沿用 T404 的數值溯源規則
  （`sixaxis.finalreport.verify`，出處＝句內/區塊/表說連結）、
  連結與錨點存在、``[@key]`` 引用都在 `docs/literature/refs.bib`。

`PLAN.md` 的 ``<!-- auto:NAME -->`` 段落由 `render` 產生（`scripts/t504_plan.py`）。
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from collections import Counter
from pathlib import Path

from sixaxis import docsite as ds
from sixaxis import finalreport as fr
from sixaxis import literature as lit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAPERS = DOCS / "papers"
PLAN = PAPERS / "PLAN.md"
VENUES = PAPERS / "data" / "venues.json"
OUTLINES = {p: PAPERS / p / "OUTLINE.md" for p in ("P1", "P2", "P3")}

FACT_TYPES = ("deadline", "length", "format", "ai_policy", "review", "scope", "dates")
STATUS = ("confirmed", "precedent", "unconfirmed")
METHODS = ("webfetch", "websearch-snippet")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


# ---------------------------------------------------------------- 投稿目標查證
def load_venues(path: Path = VENUES) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _date_in_quote(iso: str, quote: str) -> bool:
    """ISO 日期 → 原句須含同一日期（2027-03-01、March 1, 2027、1 March 2027、Mar 1 2027 等寫法）。"""
    d = dt.date.fromisoformat(iso)
    q = re.sub(r"\s+", " ", quote)
    if iso in q:
        return True
    mon = MONTHS[d.month - 1]
    pats = [rf"\b{mon[:3]}[a-z]*\.? {d.day}(?:st|nd|rd|th)?,? {d.year}\b",
            rf"\b{d.day}(?:st|nd|rd|th)? {mon[:3]}[a-z]*\.?,? {d.year}\b"]
    return any(re.search(p, q, flags=re.I) for p in pats)


def check_venues(v: dict) -> list[str]:
    """離線檢查查證紀錄的完整性與「值 ⊂ 原句」。"""
    errs = []
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v.get("accessed", "")):
        errs.append("缺查證日期 accessed")
    ids = [x["id"] for x in v["venues"]]
    if len(ids) != len(set(ids)):
        errs.append("venue id 重複")
    for x in v["venues"]:
        if not x.get("papers") or not set(x["papers"]) <= set(OUTLINES):
            errs.append(f"{x['id']}：papers 欄須為 P1/P2/P3")
        if x.get("role") not in ROLE:
            errs.append(f"{x['id']}：role 須為 {tuple(ROLE)}")
        for f in x["facts"]:
            tag = f"{x['id']}.{f.get('type')}"
            if f.get("type") not in FACT_TYPES:
                errs.append(f"{tag}：未知事實類型")
            if f.get("status") not in STATUS:
                errs.append(f"{tag}：status 須為 {STATUS}")
                continue
            if not f.get("value"):
                errs.append(f"{tag}：缺 value")
            if f["status"] == "unconfirmed":
                if not f.get("note"):
                    errs.append(f"{tag}：unconfirmed 須在 note 說明嘗試過的來源")
                continue
            if not str(f.get("url", "")).startswith("https://"):
                errs.append(f"{tag}：缺 https 來源網址")
            if f.get("method") not in METHODS:
                errs.append(f"{tag}：method 須為 {METHODS}")
            q = f.get("quote", "")
            # 截稿日常為表格儲存格（「Wed 10 Mar 2027」），允許較短的原句
            if len(q) < (10 if f["type"] == "deadline" else 20):
                errs.append(f"{tag}：原句過短或缺漏")
            if f["status"] == "precedent" and not f.get("edition"):
                errs.append(f"{tag}：precedent 須註明沿用哪一屆（edition）")
            if f["type"] == "deadline":
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", f["value"]):
                    errs.append(f"{tag}：截稿日須為 ISO 日期")
                elif not _date_in_quote(f["value"], q + " " + f.get("shown", "")):
                    errs.append(f"{tag}：原句（或頁面上緊鄰的日期 shown）不含日期 {f['value']}")
                continue
            ref = lit.ref_numbers(q)
            for tok, val in lit.claim_numbers(f["value"]):
                if not lit._has(ref, val):
                    errs.append(f"{tag}：值的數字 {tok} 不在原句中")
    for p in OUTLINES:
        prim = [x for x in v["venues"] if p in x["papers"] and x["role"] == "primary"]
        if not prim:
            errs.append(f"{p}：沒有 primary 投稿目標")
        pol = [f for x in v["venues"] if p in x["papers"] for f in x["facts"]
               if f["type"] == "ai_policy" and f["status"] == "confirmed"]
        if not pol:
            errs.append(f"{p}：沒有已查證的 AI 使用揭露規定")
    return errs


def _esc(s: str) -> str:
    return s.replace("|", "\\|")


def venue_rows(v: dict) -> list[dict]:
    out = []
    for x in v["venues"]:
        for f in x["facts"]:
            out.append({"venue": x["name"], "papers": "、".join(x["papers"]), "role": x["role"], **f})
    return out


ROLE = {"primary": "首選", "alternate": "備選", "policy": "出版者規定", "excluded": "排除"}
STAT = {"confirmed": "已查證", "precedent": "沿用上一屆", "unconfirmed": "未查到"}
FACT_ZH = {"deadline": "截稿", "length": "篇幅", "format": "格式", "ai_policy": "AI 揭露", "review": "審查",
           "scope": "範圍", "dates": "會期"}


def venue_table(v: dict) -> str:
    rows = ["| 投稿目標 | 論文 | 角色 | 事實 | 值 | 狀態 | 來源 |", "|---|---|---|---|---|---|---|"]
    for r in venue_rows(v):
        src = f"[{r['method']}]({r['url']})" if r.get("url") else "—"
        ed = f"（{r['edition']}）" if r["status"] == "precedent" else ""
        rows.append(f"| {_esc(r['venue'])} | {r['papers']} | {ROLE[r['role']]} | {FACT_ZH[r['type']]} | "
                    f"{_esc(r['value'])} | {STAT[r['status']]}{ed} | {src} |")
    return "\n".join(rows)


def venue_stats(v: dict) -> dict:
    rows = venue_rows(v)
    return {"venues": len(v["venues"]), "facts": len(rows),
            "by_status": dict(Counter(r["status"] for r in rows)),
            "by_method": dict(Counter(r["method"] for r in rows if r.get("method"))),
            "by_type": dict(Counter(r["type"] for r in rows))}


# ---------------------------------------------------------------- 新穎性缺口：定位表彙總
LIT_MD = {"T501": "T501_trad_vs_rl.md", "T502": "T502_judgement_safety.md",
          "T503": "T503_sim_repro_agents.md"}
# 定位表列 → 論文（T501 #10 的退路監督器同屬 P1；T502 #10、T503 #1–4 的模擬器假象同屬 P3；
# T503 #9 數值函式庫版本同屬 P3）
ROW_PAPERS: dict[str, dict[int, tuple[str, ...]]] = {
    "T501": {i: ("P2",) for i in range(1, 13)} | {10: ("P2", "P1")},
    "T502": {i: ("P1",) for i in range(1, 11)} | {10: ("P1", "P3")},
    "T503": {1: ("P2", "P3"), 2: ("P1", "P3"), 3: ("P2", "P3"), 4: ("P2",), 5: ("P2",), 6: ("P2",),
             7: ("P2",),
             8: ("P2",), 9: ("P2", "P3"), 10: ("P1",), 11: ("P2",), 12: ("P3",), 13: ("P3",), 14: ("P3",),
             15: ("P3",), 16: ("P3",)},
}
NOVELTY = ("沿用", "同類", "延伸", "未見報告")
AGREEMENT = ("一致", "矛盾")


def positioning_rows(task: str) -> list[dict]:
    """文獻回顧第 4 節表格列：編號、判定欄、引用鍵。"""
    md = (DOCS / "literature" / LIT_MD[task]).read_text(encoding="utf-8")
    sec = re.split(r"(?m)^## ", md)
    sec4 = next(p for p in sec if p.startswith("4."))
    out = []
    for r in sec4.splitlines():
        if not re.match(r"\|\s*\d+\s*\|", r):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", r)[1:-1]]
        out.append({"task": task, "n": int(cells[0]), "verdict": cells[3], "keys": lit.cited_keys(r),
                    "papers": list(ROW_PAPERS[task][int(cells[0])])})
    return out


def positioning_inventory() -> dict:
    rows = [r for t in LIT_MD for r in positioning_rows(t)]
    per = {}
    for p in OUTLINES:
        rs = [r for r in rows if p in r["papers"]]
        per[p] = {"rows": len(rs),
                  "novelty": {w: sum(w in r["verdict"] for r in rs if r["task"] != "T501") for w in NOVELTY},
                  "agreement": {w: sum(w in r["verdict"] for r in rs if r["task"] == "T501")
                                for w in AGREEMENT},
                  "keys": len({k for r in rs for k in r["keys"]})}
    return {"rows": len(rows), "by_task": dict(Counter(r["task"] for r in rows)), "per_paper": per,
            "detail": rows}


def inventory_table(inv: dict) -> str:
    out = ["| 論文 | 對應定位表列 | 沿用 | 同類 | 延伸 | 未見報告 | T501 一致／矛盾 | 引用文獻（不重複） |",
           "|---|---:|---:|---:|---:|---:|---|---:|"]
    for p, d in inv["per_paper"].items():
        nv, ag = d["novelty"], d["agreement"]
        out.append(f"| {p} | {d['rows']} | {nv['沿用']} | {nv['同類']} | {nv['延伸']} | {nv['未見報告']} | "
                   f"{ag['一致']}／{ag['矛盾']} | {d['keys']} |")
    return "\n".join(out)


# ---------------------------------------------------------------- T602 預算與時程估計
RUN_MIN = 40  # CLAUDE.md：RL 訓練單次執行上限約 40 分鐘
CORES = 4  # 雲端容器 nproc（t202/t205 訓練腳本 4 組各 1 核平行）
RUNS_PER_DAY = 2  # 排程：每日兩次開發執行（另一次為驗證與整備）
T602_TASKS = {"place": "T204 place（SAC＋示範）", "randplace": "T205 randplace（DR）"}
T602_MULT = (2, 4, 8)
T602_SEEDS = 3


def t602_budget(ledger: dict, cores: int = CORES, run_min: float = RUN_MIN) -> dict:
    """T602：每個任務以最終模型的平均每種子核·時為 1×，3 種子放大到 2×／4×／8×。

    * ``separate``：每個預算點各自從頭訓練 → Σ_m m × 3 × base。
    * ``incremental``：每個種子一路訓練到 8×，在 1×／2×／4×／8× 存 checkpoint 評估（SAC 續訓會重新收集示範，
      `rltrain.train(resume=True)`；回放緩衝不入檔，接續點的學習曲線可能有折點，需在報告說明）→ 8 × 3 × base。
    執行次數＝核·時 ÷（核心數 × 每次訓練分鐘 / 60），不含評估與報告。"""
    out = {}
    for t in T602_TASKS:
        fin = ledger[t]["final"]
        base = fin["core_h"] / fin["n_runs"]
        steps = fin["timesteps"] / fin["n_runs"]
        sep = sum(T602_MULT) * T602_SEEDS * base
        inc = max(T602_MULT) * T602_SEEDS * base
        out[t] = {"base_core_h_per_seed": round(base, 2), "base_steps_per_seed": int(round(steps)),
                  "final_runs": fin["n_runs"], "separate_core_h": round(sep, 1),
                  "incremental_core_h": round(inc, 1)}
    per_run = cores * run_min / 60.0
    tot_sep = sum(o["separate_core_h"] for o in out.values())
    tot_inc = sum(o["incremental_core_h"] for o in out.values())
    return {"tasks": out, "core_h_per_run": round(per_run, 2),
            "separate_core_h": round(tot_sep, 1), "incremental_core_h": round(tot_inc, 1),
            "separate_runs": math.ceil(tot_sep / per_run), "incremental_runs": math.ceil(tot_inc / per_run)}


def budget_table(b: dict) -> str:
    out = ["| 任務 | 最終模型數 | 1× 每種子步數 | 1× 每種子核·時 | 各預算點分開訓練（核·時） "
           "| 一路訓練到 8×＋checkpoint（核·時） |",
           "|---|---:|---:|---:|---:|---:|"]
    for t, o in b["tasks"].items():
        out.append(f"| {T602_TASKS[t]} | {o['final_runs']} | {o['base_steps_per_seed']} | "
                   f"{o['base_core_h_per_seed']} | "
                   f"{o['separate_core_h']} | {o['incremental_core_h']} |")
    out.append(f"| **合計** | | | | **{b['separate_core_h']}**（{b['separate_runs']} 次執行） | "
               f"**{b['incremental_core_h']}**（{b['incremental_runs']} 次執行） |")
    return "\n".join(out)


# 每項開發執行次數（假設值；理由寫在報告）。未列者＝1。T602 由 t602_budget（incremental）＋評估 1 次。
RUN_ASSUMPTIONS = {
    "T603": (3, "3 種子從頭訓練（T302b 等預算約 1.2 核·時/種子）＋4 條件評估"),
    "T604": (3, "3 種子 DR 訓練＋T303 延遲／頻寬／質量掃描重跑（T303 約 70 分鐘/4 行程）"),
    "T711": (2, "題庫 ≥ 60 題＋教師手冊＋網站"),
    "T801": (2, "IEEE 雙欄研討會稿：Markdown＋LaTeX、圖表、自我審查"),
    "T802": (3, "期刊長度"),
    "T803": (2, "git 歷史指標萃取＋撰寫"),
}


def remaining_leaves(roadmap: str, skip: tuple[str, ...] = ()) -> list[str]:
    _, tasks = ds.parse_roadmap(roadmap)
    return [t.id for t in tasks if not t.children and t.status != "done" and t.id not in skip]


def runs_for(tid: str, budget: dict) -> int:
    if tid == "T602":
        return budget["incremental_runs"] + 1
    return RUN_ASSUMPTIONS.get(tid, (1, ""))[0]


def schedule(order: list[str], budget: dict, start: dt.date, per_day: int = RUNS_PER_DAY) -> list[dict]:
    """依順序把每項的執行次數排到「第 k 次開發執行」→ 日期
    （每天 per_day 次，start 為下一次開發執行的日期）。"""
    k, out = 0, []
    for tid in order:
        n = runs_for(tid, budget)
        out.append({"id": tid, "runs": n, "first_run": k + 1, "last_run": k + n,
                    "start": (start + dt.timedelta(days=k // per_day)).isoformat(),
                    "end": (start + dt.timedelta(days=(k + n - 1) // per_day)).isoformat()})
        k += n
    return out


def suggested_order(current: list[str], first: tuple[str, ...]) -> list[str]:
    """把 first 中的項目依序移到最前面，其餘維持 ROADMAP 順序（不刪除任何項目）。"""
    rest = [t for t in current if t not in first]
    return [t for t in first if t in current] + rest


def schedule_table(cur: list[dict], sug: list[dict], focus: tuple[str, ...]) -> str:
    c, s = {r["id"]: r for r in cur}, {r["id"]: r for r in sug}
    out = ["| 項目 | 估計執行次數 | 目前順序：第幾次執行（預估日期） | 建議順序：第幾次執行（預估日期） |",
           "|---|---:|---|---|"]
    def span(r):
        k = str(r["first_run"]) if r["runs"] == 1 else f"{r['first_run']}–{r['last_run']}"
        d = r["start"] if r["start"] == r["end"] else f"{r['start']} 至 {r['end']}"
        return f"{k}（{d}）"

    for tid in focus:
        out.append(f"| {tid} | {c[tid]['runs']} | {span(c[tid])} | {span(s[tid])} |")
    tot = cur[-1]["last_run"]
    out.append(f"| 全部剩餘 {len(cur)} 項 | {tot} | 最後一項完成 {cur[-1]['end']} | "
               f"最後一項完成 {sug[-1]['end']} |")
    return "\n".join(out)


# ---------------------------------------------------------------- 論文文件檢查
def check_doc(path: Path, root: Path = ROOT) -> dict:
    """數值溯源（T404 規則，出處相對 path 所在目錄）、連結與錨點、文獻鍵都在 refs.bib。"""
    text = path.read_text(encoding="utf-8")
    base = path.parent
    cs, struct = fr.claims(text, base)
    trace = struct + [f"第 {c.line} 行：數字 {c.token} 不在出處 {'、'.join(p.name for p in c.sources)} 中"
                      for c in cs if not c.found]
    links, lstat = fr.check_links(text, base, root)
    keys = lit.cited_keys(fr.strip_code(text))
    bib = {e["key"] for e in lit.parse_bib(lit.BIB.read_text(encoding="utf-8"))}
    return {"claims": len(cs), "trace_errors": trace, "link_errors": links, "links": lstat,
            "cited_keys": sorted(set(keys)), "missing_keys": sorted(set(keys) - bib),
            "perturbation": fr.perturbation_control(text, base)}


# ---------------------------------------------------------------- 自動段落
_AUTO = re.compile(r"(<!--\s*auto:([\w-]+)\s*-->\n)(.*?)(<!--\s*/auto:\2\s*-->)", re.S)


def render(text: str, sections: dict[str, str]) -> str:
    def sub(m):
        if m.group(2) not in sections:
            raise ValueError(f"未知的自動段落 {m.group(2)}")
        return m.group(1) + sections[m.group(2)].rstrip("\n") + "\n" + m.group(4)
    return _AUTO.sub(sub, text)
