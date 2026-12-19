"""Phase 6 文獻（T501–T504）：refs.bib 格式與鍵唯一、md 引用的鍵都在 bib、bib 與查核紀錄一致、
文獻回顧 md 的自動段落為最新、敘述的數字可溯源；查核器本身的規則與負對照（離線，不連網）。"""

import json
import re

import pytest

from sixaxis import literature as lit

TASKS = sorted(p.name.split("_")[0] for p in (lit.LIT / "data").glob("*_sources.json"))


@pytest.fixture(scope="module")
def bib():
    return lit.parse_bib(lit.BIB.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 實際檔案
def test_bib_format_and_unique_keys(bib):
    assert lit.check_bib(bib) == []
    keys = [e["key"] for e in bib]
    assert len(keys) == len(set(keys)) >= 30


def test_bib_generated_from_verify_records(bib):
    """refs.bib 未被手動改寫：與查核紀錄重新產生的內容相同，且每筆的標題/年份/DOI/第一作者等於權威紀錄。"""
    assert lit.BIB.read_text(encoding="utf-8") == lit.render_bib(), "執行 scripts/lit_write.py"
    recs = {}
    for f in lit.verify_files():
        for v in json.loads(f.read_text(encoding="utf-8"))["results"]:
            if v["status"] == "pass":
                recs[v["key"]] = v
    assert set(recs) == {e["key"] for e in bib}
    for e in bib:
        v = recs[e["key"]]
        r = v["records"][v["primary"]]
        assert lit.norm_title(e["fields"]["title"]) == lit.norm_title(r["title"]), e["key"]
        assert e["fields"]["year"] == str(r["year"]), e["key"]
        assert e["fields"].get("doi", "") == r.get("doi", "") or v["primary"] != "doi"
        first = re.split(r"\s+and\s+", e["fields"]["author"])[0]
        assert lit.norm_name(r["authors"][0]["family"]) in lit.norm_name(first), e["key"]
        assert all(q["url"] in e["fields"]["note"] for q in v["queries"] if q["result"] == "match")


def test_every_cited_key_in_bib(bib):
    keys = {e["key"] for e in bib}
    mds = sorted(lit.LIT.glob("*.md"))
    assert mds
    for md in mds:
        cited = lit.cited_keys(md.read_text(encoding="utf-8"))
        assert cited, md.name
        assert set(cited) <= keys, (md.name, sorted(set(cited) - keys))


@pytest.mark.parametrize("task", TASKS)
def test_task_validates_and_up_to_date(task):
    assert lit.validate_task(task) == []
    md = lit.task_md(task).read_text(encoding="utf-8")
    assert lit.render_task_md(task, md) == md, f"自動段落過期：scripts/lit_write.py {task}"


@pytest.mark.parametrize("task", TASKS)
def test_verify_record_consistency(task):
    """通過＝至少一個權威紀錄三項皆符合；剔除的鍵不在 bib；統計與逐筆結果一致。"""
    ver = lit.load_verify(task)
    bibkeys = lit.all_bib_keys()
    for v in ver["results"]:
        matched = [q for q in v["queries"] if q["result"] == "match"]
        assert (v["status"] == "pass") == bool(matched), v["key"]
        for q in matched:
            assert q["title_ratio"] >= lit.TITLE_MIN and q["author_ok"] and q["year_ok"]
        if v["status"] == "reject":
            assert v["key"] not in bibkeys and v["reasons"]
        assert all(e["found"] for e in v["evidence"]) or v["status"] == "reject"
    st = ver["stats"]
    assert st["pass"] + st["reject"] == st["candidates"] == len(ver["results"])
    assert st["queries"] == sum(st["query_results"].values()) == sum(st["queries_by_kind"].values())
    assert st["live_run"]["http_live"] >= st["queries"]  # 最終紀錄來自實際連網查核（每個識別碼至少一次請求）


def test_t501_requirements():
    """T501 完成條件：≥ 30 篇已查核文獻、2015–2026 為主、每篇有貢獻與關係、指出與 T207/T303 的一致或矛盾。"""
    src, ver = lit.load_sources("T501"), lit.load_verify("T501")
    V = {v["key"]: v for v in ver["results"]}
    md = lit.task_md("T501").read_text(encoding="utf-8")
    cited = set(lit.cited_keys(md))
    passed = [k for k, v in V.items() if v["status"] == "pass"]
    assert len(set(passed) & cited) >= 30
    years = [V[k]["records"][V[k]["primary"]]["year"] for k in passed]
    assert sum(2015 <= y <= 2026 for y in years) / len(years) >= 0.8
    assert len(src["categories"]) >= 5
    sec4 = md.split("## 4.")[1].split("## 5.")[0]
    for tid in ("T207a", "T207b", "T207c", "T303"):
        assert tid in sec4 or tid in md.split("## 5.")[0]
    assert "矛盾" in sec4 and "一致" in sec4
    rep = (lit.ROOT / "docs" / "test-reports" / "2026-12-18_T501.md").read_text(encoding="utf-8")
    st = ver["stats"]
    for n in (st["candidates"], st["queries"], st["pass"], st["reject"]):
        assert re.search(rf"(?<!\d){n}(?!\d)", rep)


def test_t502_requirements():
    """T502 完成條件：≥ 30 篇已查核文獻（2015–2026 為主）、每篇有貢獻與關係、
    第 4 節整理 T208/T301/T305/T306 的方法在文獻中的定位、併入 refs.bib。"""
    src, ver = lit.load_sources("T502"), lit.load_verify("T502")
    V = {v["key"]: v for v in ver["results"]}
    md = lit.task_md("T502").read_text(encoding="utf-8")
    assert lit.task_md("T502").name == "T502_judgement_safety.md"
    cited = set(lit.cited_keys(md))
    passed = [k for k, v in V.items() if v["status"] == "pass"]
    assert len(set(passed) & cited) >= 30
    years = [V[k]["records"][V[k]["primary"]]["year"] for k in passed]
    assert sum(2015 <= y <= 2026 for y in years) / len(years) > 0.5
    assert sum(y >= 2024 for y in years) >= 3  # 含近年研究
    assert len(src["categories"]) >= 5
    bibkeys = {e["key"] for e in lit.parse_bib(lit.BIB.read_text(encoding="utf-8"))}
    assert set(passed) <= bibkeys
    sec4 = md.split("## 4.")[1].split("## 5.")[0]
    for tid in ("T208a", "T208b", "T208c", "T208d", "T301", "T305a", "T305b", "T306a", "T306b"):
        assert f"[{tid}](../test-reports/" in sec4, tid
    rows = [r for r in sec4.splitlines() if re.match(r"\|\s*\d+\s*\|", r)]
    assert len(rows) >= 9 and all("[@" in r for r in rows)
    for r in rows:  # 每列的引用都已查核且在 bib
        assert set(lit.cited_keys(r)) <= bibkeys
    rep = (lit.ROOT / "docs" / "test-reports" / "2026-12-18_T502.md").read_text(encoding="utf-8")
    st = ver["stats"]
    for n in (st["candidates"], st["queries"], st["pass"], st["reject"]):
        assert re.search(rf"(?<!\d){n}(?!\d)", rep)


def test_bib_shared_keys_stable():
    """跨任務共用 refs.bib：每個鍵只屬於一個任務的查核紀錄；T501 條目不受 T502 新規則影響
    （與 T501 查核紀錄重新產生的內容相同）。"""
    owners: dict[str, list[str]] = {}
    for f in lit.verify_files():
        ver = json.loads(f.read_text(encoding="utf-8"))
        for v in ver["results"]:
            if v["status"] == "pass":
                owners.setdefault(v["key"], []).append(ver["task"])
    assert all(len(t) == 1 for t in owners.values()), {k: t for k, t in owners.items() if len(t) > 1}
    bib = lit.BIB.read_text(encoding="utf-8")
    ver = lit.load_verify("T501")
    for v in ver["results"]:
        if v["status"] == "pass":
            assert lit.bib_entry(v["key"], v, ver["date"]) in bib, v["key"]


# ------------------------------------------------------------------ 查核器規則（合成資料）
def _rec(title="Domain randomization for transferring deep neural networks", fam="Tobin", years=(2017,)):
    return {"title": title, "authors": [{"family": fam, "given": "Josh"}],
            "years": list(years), "year": years[0]}


def test_compare_rules():
    exp = {"title": "Domain Randomization for Transferring Deep Neural Networks",
           "author": "Tobin", "year": 2017}
    assert lit.compare(exp, _rec())["ok"]
    assert not lit.compare(exp, _rec(title="Dynamics randomization for robot control"))["ok"]
    assert not lit.compare(exp, _rec(fam="Peng"))["ok"]
    assert not lit.compare(exp, _rec(years=(2018,)))["ok"]
    assert not lit.compare(dict(exp, author="Tob"), _rec())["ok"]  # 姓氏須相等，不接受子字串
    assert lit.compare({"title": "Sim2Real", "author": "Höfer", "year": 2021},
                       _rec(title="Sim2Real", fam="Hofer", years=(2021,)))["author_ok"]


def test_verify_candidate_offline(monkeypatch):
    """識別碼不符 → 只剔除該識別碼；全部不符 → 整筆剔除；查無 → not_found。"""
    good, bad = _rec(), _rec(title="Something else entirely")

    def fake_lookup(kind, ident, cache=None):
        q = {"kind": kind, "id": ident, "url": f"https://x/{ident}", "status": 200 if ident != "nf" else 404}
        rec = {"good": good, "bad": bad}.get(ident)
        q["found"] = rec is not None
        return q, rec

    monkeypatch.setattr(lit, "lookup", fake_lookup)
    exp = {"title": good["title"], "author": "Tobin", "year": 2017}
    v = lit.verify_candidate({"key": "k", "doi": "good", "arxiv": "bad", "expect": exp})
    assert v["status"] == "pass" and v["primary"] == "doi" and v["rejected_ids"] == ["arxiv:bad"]
    v = lit.verify_candidate({"key": "k", "doi": "bad", "arxiv": "nf", "expect": exp})
    assert v["status"] == "reject" and {q["result"] for q in v["queries"]} == {"mismatch", "not_found"}


def test_parsers_on_fixtures():
    msg = {"type": "proceedings-article", "title": ["A <i>Title</i>"], "DOI": "10.1/ABC",
           "author": [{"family": "Doe", "given": "J."}, {"name": "OpenAI"}],
           "issued": {"date-parts": [[2019, 11]]}, "published-print": {"date-parts": [[2020, 1]]},
           "container-title": ["Proc. X"], "page": "3-20"}
    r = lit.parse_crossref(msg)
    assert r["title"] == "A Title" and r["year"] == 2020 and r["years"] == [2019, 2020]
    assert r["doi"] == "10.1/abc"
    assert r["authors"][1]["org"]
    xml = ('<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"><entry>'
           "<id>http://arxiv.org/abs/1703.06907v1</id><published>2017-03-20T00:00:00Z</published>"
           "<title>Domain  Randomization</title><summary>We find 1.5cm.</summary>"
           "<author><name>Josh Tobin</name></author><arxiv:primary_category term='cs.RO'/></entry></feed>")
    a = lit.parse_arxiv(xml)[0]
    assert a["id"] == "1703.06907" and a["title"] == "Domain Randomization"
    assert a["authors"][0]["family"] == "Tobin"
    page = ('<meta name="citation_title" content="T"><meta name="citation_author" content="Haarnoja, Tuomas">'
            '<meta name="citation_author" content="Aurick Zhou">'
            '<meta name="citation_publication_date" content="2018/07/03">'
            '<meta name="citation_conference_title" content="ICML">'
            '<meta name="citation_firstpage" content="1861">'
            '<meta name="citation_lastpage" content="1870">')
    m = lit.parse_meta(page, "https://proceedings.mlr.press/v80/haarnoja18b.html")
    assert m["year"] == 2018 and m["volume"] == "80" and m["pages"] == "1861--1870"
    assert m["authors"][1]["family"] == "Zhou" and m["authors"][1]["full"] == "Aurick Zhou"


def test_bib_parser_and_checker_negative():
    ok = "@article{doe2020x,\n  author = {Doe, J.},\n  title = {{T}},\n  journal = {J},\n  year = {2020},\n" \
         "  note = {Verified 2026-12-18 via https://api.crossref.org/works/10.1/a}\n}\n"
    assert lit.check_bib(lit.parse_bib(ok)) == []
    assert any("鍵重複" in e for e in lit.check_bib(lit.parse_bib(ok + ok)))
    assert any("note" in e for e in lit.check_bib(lit.parse_bib(ok.replace("Verified", "Seen"))))
    bad_doi = ok.replace("  year", "  doi = {11.2/x},\n  year")
    assert any("DOI" in e for e in lit.check_bib(lit.parse_bib(bad_doi)))
    no_journal = ok.replace("  journal = {J},\n", "")
    assert any("缺欄位 journal" in e for e in lit.check_bib(lit.parse_bib(no_journal)))
    with pytest.raises(ValueError):
        lit.parse_bib(ok.replace("{{T}}", "{{T}"))


def test_number_rules():
    ref = lit.ref_numbers("over 580k grasp attempts, 96% success, four tasks, 800,000 grasps, "
                          "3 million problems")
    for tok, v in lit.claim_numbers("58 萬次、96 %、4 個任務、80 萬次、300 多萬個"):
        assert lit._has(ref, v), tok
    assert not lit._has(ref, lit.claim_numbers("97 %")[0][1])
    assert lit.claim_numbers("T207a 與 TD3、s1 不算") == []
    assert [t for t, _ in lit.claim_numbers("交互作用 -1.5 ± 3.6 pp")] == ["1.5", "3.6"]


def test_perturbation_control():
    """負對照：把 T501 每個「可比較數據」的第一個數字 +1 → 必須全部被抓到。"""
    src = lit.load_sources("T501")
    n = caught = 0
    for c in src["candidates"]:
        for e in c.get("evidence", []):
            nums = lit.claim_numbers(e["data"])
            if not nums:
                continue
            tok, val = nums[0]
            n += 1
            caught += not lit._has(lit.ref_numbers(e["quote"]), val + 1)
    assert n >= 20 and caught == n


def test_crossref_year_from_container_title():
    """Crossref 紀錄沒有任何日期欄位時，年份取自同一紀錄論文集名稱中唯一的四位數年份；
    有日期時不使用；名稱有兩個年份時不猜。"""
    base = {"type": "proceedings-article", "title": ["Actuator failure detection"],
            "author": [{"family": "De Luca"}],
            "issued": {"date-parts": [[None]]}}
    r = lit.parse_crossref(dict(base, **{"container-title": [
        "2003 IEEE International Conference on Robotics and Automation (Cat. No.03CH37422)"]}))
    assert r["years"] == [2003] and r["year"] == 2003 and r["year_source"] == "container-title"
    r = lit.parse_crossref(dict(base, **{"container-title": ["Proc. X"],
                                         "event": {"name": "IEEE ICRA 2005"}}))
    assert r["years"] == [2005]
    r = lit.parse_crossref(dict(base, **{"container-title": ["2005 and 2006 joint workshop"]}))
    assert r["years"] == [] and r["year"] is None
    r = lit.parse_crossref(dict(base, issued={"date-parts": [[2004, 1]]},
                                **{"container-title": ["2003 IEEE International Conference"]}))
    assert r["years"] == [2004] and r["year_source"] == "date"
    assert not lit.compare({"title": "Actuator failure detection", "author": "De Luca", "year": 2003},
                           lit.parse_crossref(dict(base, **{"container-title": ["Proc. X"]})))["year_ok"]


def test_book_entry_and_venue_abbr():
    rec = {"source": "crossref", "type": "reference-book", "title": "Behavior Trees in Robotics and AI",
           "authors": [{"family": "Colledanchise", "given": "Michele"}], "years": [2018], "year": 2018,
           "venue": "", "venues": [], "volume": "", "number": "", "pages": "", "publisher": "CRC Press",
           "doi": "10.1201/9780429489105"}
    v = {"primary": "doi", "records": {"doi": rec},
         "queries": [{"kind": "doi", "url": "https://api.crossref.org/works/10.1201/9780429489105",
                      "result": "match"}]}
    e = lit.parse_bib(lit.bib_entry("colledanchise2018behavior", v, "2026-12-18"))[0]
    assert e["type"] == "book" and e["fields"]["publisher"] == "CRC Press"
    assert lit.check_bib([e]) == []
    assert lit.short_venue(rec) == "專書（CRC Press）"
    conf = dict(rec, type="proceedings-article",
                venue="2003 IEEE International Conference on Robotics and Automation (Cat. No.03CH37422)")
    assert lit.short_venue(conf) == "ICRA"
    v05 = "Proceedings of the 2005 IEEE International Conference on Robotics and Automation"
    assert lit.short_venue(dict(conf, venue=v05)) == "ICRA"
    v17 = "2017 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)"
    assert lit.short_venue(dict(conf, venue=v17)) == "IROS"
    assert lit.short_venue(dict(conf, venue="Some Workshop")) == "Some Workshop"


def test_t503_requirements():
    """T503 完成條件：≥ 25 篇已查核文獻、`T503_sim_repro_agents.md`、併入 refs.bib；
    三個主題（接觸模型/跨引擎、可重現性與統計、LLM 代理）各有文獻；
    第 4 節回答 F003/F005 類模擬器假象是否已被報告。"""
    src, ver = lit.load_sources("T503"), lit.load_verify("T503")
    V = {v["key"]: v for v in ver["results"]}
    md = lit.task_md("T503").read_text(encoding="utf-8")
    assert lit.task_md("T503").name == "T503_sim_repro_agents.md"
    cited = set(lit.cited_keys(md))
    passed = [k for k, v in V.items() if v["status"] == "pass"]
    assert len(set(passed) & cited) >= 25
    years = [V[k]["records"][V[k]["primary"]]["year"] for k in passed]
    assert sum(2015 <= y <= 2026 for y in years) / len(years) > 0.5
    assert sum(y >= 2024 for y in years) >= 3
    cats = {V[k]["cat"] for k in passed}
    assert cats == set(src["categories"]) and len(cats) >= 5
    by_cat = {c: sum(V[k]["cat"] == c for k in passed) for c in cats}
    assert min(by_cat.values()) >= 5, by_cat
    bibkeys = {e["key"] for e in lit.parse_bib(lit.BIB.read_text(encoding="utf-8"))}
    assert set(passed) <= bibkeys
    sec4 = re.split(r"(?m)^## ", md)
    sec4 = next(p for p in sec4 if p.startswith("4."))
    for tid in ("F003", "F005"):
        assert f"[{tid}](../test-reports/" in sec4, tid
    rows = [r for r in sec4.splitlines() if re.match(r"\|\s*\d+\s*\|", r)]
    assert len(rows) >= 10 and all("[@" in r for r in rows)
    for r in rows:
        assert set(lit.cited_keys(r)) <= bibkeys
    verdicts = [re.split(r"(?<!\\)\|", r)[4] for r in rows]  # 定位欄（跳過儲存格內的跳脫 \|）
    assert sum("未見報告" in v for v in verdicts) >= 1  # 明確回答「是否已被報告」
    assert "小結（回答 ROADMAP 問題）" in sec4
    rep = (lit.ROOT / "docs" / "test-reports" / "2026-12-19_T503.md").read_text(encoding="utf-8")
    st = ver["stats"]
    for n in (st["candidates"], st["queries"], st["pass"], st["reject"]):
        assert re.search(rf"(?<!\d){n}(?!\d)", rep)


def test_multiword_surname_rule():
    """T503：arXiv/出版頁只有全名時，多字姓氏（Le Lidec）以全名最後 n 個字比對，仍須完全相等。"""
    rec = {"title": "Contact Models in Robotics: a Comparative Analysis",
           "authors": [{"family": "Lidec", "given": "Quentin Le", "full": "Quentin Le Lidec"}],
           "years": [2023], "year": 2023}
    exp = {"title": rec["title"], "author": "Le Lidec", "year": 2023}
    assert lit.compare(exp, rec)["author_ok"]
    assert not lit.compare(dict(exp, author="De Lidec"), rec)["author_ok"]
    assert not lit.compare(dict(exp, author="Quentin Le Lidec Jr"), rec)["author_ok"]
    no_full = dict(rec, authors=[{"family": "Lidec", "given": "Q."}])
    assert not lit.compare(exp, no_full)["author_ok"]  # 無全名不放寬
    assert lit.compare(dict(exp, author="Lidec"), rec)["author_ok"]  # 單字仍走原規則


def test_short_venue_t503_cases():
    """Springer 非 LNCS 叢書取書名＋叢書簡寫、IEEE S&P 縮寫、全大寫姓氏的顯示；T501 的 LNCS 行為不變。"""
    base = {"source": "crossref", "authors": [{"family": "Kolbert"}], "year": 2017,
            "volume": "", "series": ""}
    spar = dict(base, type="book-chapter", venue="Springer Proceedings in Advanced Robotics",
                venues=["Springer Proceedings in Advanced Robotics",
                        "2016 International Symposium on Experimental Robotics"])
    assert lit.short_venue(spar) == "ISER（SPAR）"
    lncs = dict(base, type="book-chapter", venue="Lecture Notes in Computer Science",
                venues=["Lecture Notes in Computer Science", "Advances in Artificial Life"])
    assert lit.short_venue(lncs) == "Advances in Artificial Life（LNCS）"
    sp = dict(base, type="proceedings-article", venues=[],
              venue="2022 IEEE Symposium on Security and Privacy (SP)")
    assert lit.short_venue(sp) == "IEEE S&P"
    iros = dict(sp, venue="2021 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)")
    assert lit.short_venue(iros) == "IROS"
    up = dict(base, authors=[{"family": "STEWART"}, {"family": "TRINKLE"}], year=1996)
    assert lit.label(up) == "Stewart & Trinkle 1996"
    short = dict(base, authors=[{"family": "LIU"}, {"family": "Ng"}])
    assert lit.label(short) == "LIU & Ng 2017"  # 短的全大寫姓氏不改


def test_t504_closest_work_requirements():
    """T504 補充檢索：每個缺口類別 ≥ 6 篇已查核的最接近研究、與既有 refs.bib 鍵不重複（新增條目）、
    第 4 節每列有判定關鍵詞且引用 T504 文獻、檢索紀錄完整（≥ 50 次搜尋、每次有查詢字串與工具）、
    未列入的候選只留在檢索紀錄（不在 refs.bib）。"""
    src, ver = lit.load_sources("T504"), lit.load_verify("T504")
    V = {v["key"]: v for v in ver["results"]}
    passed = [k for k, v in V.items() if v["status"] == "pass"]
    md = lit.task_md("T504").read_text(encoding="utf-8")
    assert lit.task_md("T504").name == "T504_closest_work.md"
    assert len(set(passed) & set(lit.cited_keys(md))) >= src["min_refs"] >= 20
    by_cat = {c: sum(V[k]["cat"] == c for k in passed) for c in src["categories"]}
    assert min(by_cat.values()) >= 6, by_cat
    earlier = set()
    for t in ("T501", "T502", "T503"):
        earlier |= {v["key"] for v in lit.load_verify(t)["results"]}
    assert not set(passed) & earlier
    sec4 = next(p for p in re.split(r"(?m)^## ", md) if p.startswith("4."))
    rows = [r for r in sec4.splitlines() if re.match(r"\|\s*\d+\s*\|", r)]
    assert len(rows) >= 5
    for r in rows:
        verdict = re.split(r"(?<!\\)\|", r)[4]
        assert any(w in verdict for w in src["verdict_words"]), verdict
        assert set(lit.cited_keys(r)) & set(passed), r[:40]
    log = json.loads((lit.LIT / "data" / "T504_search_log.json").read_text(encoding="utf-8"))
    assert len(log["searches"]) >= 50 and all(s["query"] and s["tool"] for s in log["searches"])
    bibkeys = lit.all_bib_keys()
    titles = {lit.norm_title(V[k]["records"][V[k]["primary"]]["title"]) for k in passed}
    for c in log["also_considered"]:
        assert lit.norm_title(c["title"]) not in titles
    assert set(passed) <= bibkeys
