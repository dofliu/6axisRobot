"""T504 研究定位與投稿規劃：投稿目標查證紀錄、PLAN／大綱的溯源與連結、快照與自動段落、估計公式（離線）。"""

import copy
import datetime as dt
import json
import re
import sys
from pathlib import Path

import pytest

from sixaxis import literature as lit
from sixaxis import papers as pp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
DATA = pp.ROOT / "docs" / "test-reports" / "data" / "2026-12-19_T504.json"


@pytest.fixture(scope="module")
def venues():
    return pp.load_venues()


@pytest.fixture(scope="module")
def snap():
    return json.loads(DATA.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 查證紀錄
def test_venues_valid(venues):
    assert pp.check_venues(venues) == []
    st = pp.venue_stats(venues)
    assert st["by_status"].get("confirmed", 0) >= 8
    # 每篇論文：首選目標的截稿或篇幅、以及 AI 揭露規定都有紀錄
    for p in pp.OUTLINES:
        facts = [f for x in venues["venues"] if p in x["papers"] for f in x["facts"]]
        assert {f["type"] for f in facts} >= {"length", "ai_policy"}, p


def test_check_venues_negative(venues):
    """負對照：值的數字不在原句、截稿日與原句不符、precedent 缺 edition、unconfirmed 缺 note、
    http 網址、未知方法、過短原句 → 都要報錯。"""
    base = copy.deepcopy(venues)
    x = base["venues"][0]
    good = {"type": "length", "status": "confirmed", "value": "8 pages", "url": "https://example.org/cfp",
            "method": "webfetch", "quote": "The page limit is 8 pages including references."}
    x["facts"] = [good]
    assert pp.check_venues(base) == [] or all("沒有" in e for e in pp.check_venues(base))
    cases = [
        ({"value": "9 pages"}, "不在原句"),
        ({"type": "deadline", "value": "2027-03-02", "quote": "Submission deadline: March 1, 2027 (AoE)"},
         "不含日期"),
        ({"type": "deadline", "value": "March 1", "quote": "Paper submission deadline: March 1, 2027"},
         "ISO"),
        ({"status": "precedent"}, "edition"),
        ({"status": "unconfirmed", "note": ""}, "note"),
        ({"url": "http://example.org"}, "https"),
        ({"method": "memory"}, "method"),
        ({"quote": "short"}, "過短"),
    ]
    for patch, msg in cases:
        v = copy.deepcopy(base)
        v["venues"][0]["facts"] = [{**good, **patch}]
        errs = pp.check_venues(v)
        assert any(msg in e for e in errs), (patch, errs)


def test_date_in_quote():
    assert pp._date_in_quote("2027-03-01", "Paper submission deadline: March 1, 2027")
    assert pp._date_in_quote("2027-03-01", "deadline 1 March 2027 (23:59 AoE)")
    assert pp._date_in_quote("2027-03-01", "Mar 1 2027")
    assert pp._date_in_quote("2027-03-01", "due 2027-03-01")
    assert not pp._date_in_quote("2027-03-01", "March 11, 2027")
    assert not pp._date_in_quote("2027-03-01", "March 1, 2026")


# ------------------------------------------------------------------ PLAN 與大綱
@pytest.mark.parametrize("name", ["PLAN", "P1", "P2", "P3"])
def test_docs_traceable(name):
    path = pp.PLAN if name == "PLAN" else pp.OUTLINES[name]
    r = pp.check_doc(path)
    assert r["trace_errors"] == [], r["trace_errors"][:5]
    assert r["link_errors"] == [], r["link_errors"]
    assert r["missing_keys"] == []
    assert r["claims"] > 0 and r["cited_keys"]


def test_plan_up_to_date_and_complete(snap, venues):
    import t504_plan

    text = pp.PLAN.read_text(encoding="utf-8")
    assert pp.render(text, t504_plan.sections(snap, venues)) == text, "執行 scripts/t504_plan.py"
    assert snap["venue_stats"] == pp.venue_stats(venues)
    assert not re.search(r"\b(VENUE_\w+|CLOSEST_SECTION|SCHEDULE_ADVICE|DECISIONS)\b", text)
    for p in ("P1", "P2", "P3"):  # 每篇：題目、主張、貢獻、證據、新實驗、限制、投稿目標
        sec = re.search(rf"(?ms)^## \d\. {p}：.*?(?=^## )", text).group(0)
        for k in ("主張", "貢獻聲明", "既有證據", "需要的新實驗", "限制", "投稿目標"):
            assert k in sec, (p, k)
        outline = pp.OUTLINES[p].read_text(encoding="utf-8")
        assert "VENUE_LINE" not in outline and "暫定題目" in outline and "摘要草稿" in outline
        assert len(outline.splitlines()) <= 45  # 1 頁大綱


def test_phase7_items_referenced_exist():
    """PLAN／大綱提到的 T6xx–T8xx 都是 ROADMAP 的項目（不自行新增或刪除項目）。"""
    ids = {t.id for t in pp.ds.parse_roadmap((pp.DOCS / "ROADMAP.md").read_text(encoding="utf-8"))[1]}
    for path in [pp.PLAN, *pp.OUTLINES.values()]:
        text = path.read_text(encoding="utf-8")
        refs = set(re.findall(r"(?<![A-Za-z0-9])(T[6-8]\d\d[a-z]?)(?![0-9a-z])", text))
        assert refs and refs <= ids, (path.name, refs - ids)


# ------------------------------------------------------------------ 快照與估計公式
def test_snapshot_schedule_consistent(snap):
    for key in ("schedule_current", "schedule_suggested"):
        s = snap[key]
        assert [r["id"] for r in s if r["id"] in snap["remaining"]] == [r["id"] for r in s]
        assert sorted(r["id"] for r in s) == sorted(snap["remaining"])  # 只調順序，不刪項目
        k = 0
        for r in s:
            assert r["first_run"] == k + 1 and r["last_run"] == k + r["runs"]
            start = dt.date.fromisoformat(snap["start"]) + dt.timedelta(days=k // snap["runs_per_day"])
            assert r["start"] == start.isoformat()
            k += r["runs"]
    sug = [r["id"] for r in snap["schedule_suggested"]]
    assert sug[:len(snap["suggested_first"])] == snap["suggested_first"]
    dl = dt.date.fromisoformat(snap["deadline_p1"])
    for name, key in (("current", "schedule_current"), ("suggested", "schedule_suggested")):
        end = next(r["end"] for r in snap[key] if r["id"] == "T801")
        assert snap["slack_days_p1"][name] == (dl - dt.date.fromisoformat(end)).days
    assert "T504" not in snap["remaining"]


def test_t602_budget_formula(snap):
    b = snap["budget"]
    for t, o in b["tasks"].items():
        # 1× 每種子核·時在 JSON 中四捨五入到 0.01，總和到 0.1：比較每種子平均
        assert o["incremental_core_h"] / (8 * 3) == pytest.approx(o["base_core_h_per_seed"], abs=0.006)
        assert o["separate_core_h"] / ((2 + 4 + 8) * 3) == pytest.approx(o["base_core_h_per_seed"], abs=0.006)
    assert b["core_h_per_run"] == pytest.approx(pp.CORES * pp.RUN_MIN / 60, abs=0.01)
    assert b["incremental_runs"] == -(-b["incremental_core_h"] // b["core_h_per_run"])
    # 合成帳本：base = 平均每種子核·時
    led = {t: {"final": {"core_h": 3.0, "n_runs": 3, "timesteps": 300}} for t in pp.T602_TASKS}
    r = pp.t602_budget(led, cores=2, run_min=60)
    assert r["tasks"]["place"]["incremental_core_h"] == 24.0 and r["incremental_runs"] == 24


def test_inventory_matches_literature(snap):
    """定位表彙總與三份文獻回顧第 4 節一致；每列都有對應論文。"""
    inv = pp.positioning_inventory()
    assert inv["rows"] == snap["inventory"]["rows"] == sum(len(v) for v in pp.ROW_PAPERS.values())
    assert inv["per_paper"] == snap["inventory"]["per_paper"]
    for r in inv["detail"]:
        assert r["papers"] and set(r["keys"]) <= lit.all_bib_keys()


def test_suggested_order_keeps_items():
    cur = ["A", "B", "C", "D"]
    assert pp.suggested_order(cur, ("C", "X", "A")) == ["C", "A", "B", "D"]
