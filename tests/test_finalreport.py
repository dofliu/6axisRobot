"""T404 技術總報告：數值可溯源、連結/錨點、任務涵蓋、圖表編號、參考文獻、自動段落為最新；
檢查器本身的規則與負對照。"""

from pathlib import Path

import pytest

from sixaxis import docsite as ds
from sixaxis import finalreport as fr

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


@pytest.fixture(scope="module")
def text():
    return fr.REPORT.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def audit(text):
    return fr.audit(text)


# ------------------------------------------------------------------ 實際報告
def test_every_number_traceable(audit):
    """每個含數字的句/表格列都有出處，且每個數值記號都出現在出處檔案中。"""
    assert audit["trace_errors"] == []
    assert audit["claims"] >= 500 and audit["claims_by_class"]["significant"] >= 300
    assert audit["sources_by_kind"].get("report", 0) >= 50


def test_links_and_anchors_exist(audit):
    assert audit["link_errors"] == []
    assert audit["links"]["external"] == 0  # 報告只連 repo 內檔案（GitHub 上相對連結可用）
    assert audit["links"]["images"] == audit["figures"]


def test_every_done_task_covered(audit):
    """每個已完成的 ROADMAP 葉項目在本文出現、且本文連到它的報告。"""
    assert audit["coverage_errors"] == []
    assert audit["coverage"]["done_leaves"] >= 53


def test_figures_tables_references(audit):
    assert audit["caption_errors"] == []
    assert audit["figures"] >= 10 and audit["tables"] >= 10
    assert audit["reference_errors"] == []
    assert audit["refs"]["references"] == audit["refs"]["cited"] >= 30


def test_auto_sections_up_to_date(text):
    assert fr.generate(text) == text, "自動段落過期：執行 PYTHONPATH=. python3 scripts/t404_final.py"


def test_index_appendix_lists_every_report(text):
    rows = ds.parse_index((DOCS / "test-reports" / "INDEX.md").read_text(encoding="utf-8"))
    app = fr.gen_index()
    assert len([x for x in app.splitlines() if x.startswith("| 20")]) == len(rows)
    for r in rows:
        assert f"(test-reports/{r.file})" in app
        for m in r.media:
            assert f"]({m})" in app and (DOCS / m).is_file()
    for png in (DOCS / "media").glob("*.png"):  # 每張圖檔都被指派到某份報告
        assert app.count(f"](media/{png.name})") == 1, png.name


def test_report_media_exist():
    for name in ("architecture", "phase2", "trad_vs_rl"):
        p = DOCS / "media" / f"2026-12-16_T404_{name}.png"
        assert p.is_file() and p.stat().st_size < 2_000_000


def test_perturbation_control(text):
    """負對照：significant 記號（小數、科學記號或 ≥ 3 位）改最後一位後多數不再出現在出處中。"""
    pc = fr.perturbation_control(text)
    sig = pc["by_class"]["significant"]
    assert sig["total"] >= 300 and sig["caught"] / sig["total"] >= 0.6
    assert pc["total"] == sum(v["total"] for v in pc["by_class"].values())


# ------------------------------------------------------------------ 檢查器規則（合成資料）
def test_number_tokens_and_exemptions():
    s = ("T002 與 UR5 的 J2、2.5D 視覺、2026-12-16、Phase 1–5、§5.5、第 3 章、1.4 節、"
         "表 12、圖 3、式 (1)、[12, 14]、`x = 7.77`、$\\theta = 9.99$、<!-- 4.44 -->，"
         "量測 1.226 N、±29 %、30,000 步、4.02e-08 m、−0.4 mm。")
    assert fr.numbers(s) == ["1.226", "29", "30000", "4.02e-08", "0.4"]
    assert fr.numbers("1. 第一項 3 件") == ["3"]  # 清單編號不算
    assert fr.numbers("[文字 5.5](x.md)") == ["5.5"]  # 連結文字算、網址不算
    assert fr.numbers("![圖](a/2026_9.png)") == []


def test_perturb():
    assert fr.perturb("1.226") == "1.227"
    assert fr.perturb("22.09") == "22.00"
    assert fr.perturb("4.02e-08") == "4.03e-08"
    assert fr.perturb("708") == "709"
    assert fr.token_class("7") == "small" and fr.token_class("12") == "small"
    assert all(fr.token_class(t) == "significant" for t in ("123", "0.5", "1e-3"))


def _write(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    return p


def test_claims_sources_and_errors(tmp_path):
    _write(tmp_path, "a.md", "結果 1.226 N 與 30/30、表格 4.5 | 6.75\n")
    _write(tmp_path, "b.md", "另一份 8.88\n")
    doc = (
        "段落 1.226 N（[A](a.md)）。另一句 8.88（[B](b.md)）。\n\n"  # 逐句出處
        "- 上層項目（[A](a.md)）\n  - 子項目 30/30\n\n"  # 子項目繼承上層連結
        "**表 1**：說明（[A](a.md)）\n\n| x | y |\n|---|---|\n| 4.5 | 6.75 |\n\n"  # 表格列繼承表說連結
        "錯誤 1.227（[A](a.md)）。\n\n"  # 不在出處
        "沒有出處 3.14。\n\n"  # 沒有連結
        "壞連結 2.5（[C](c.md)）。\n"
    )
    cs, errs = fr.claims(doc, tmp_path)
    found = {(c.token, c.found) for c in cs}
    want = {("1.226", True), ("8.88", True), ("30", True), ("4.5", True), ("6.75", True), ("1.227", False)}
    assert want <= found
    # 逐句出處：8.88 只對 b.md 查核
    assert [c.sources for c in cs if c.token == "8.88"][0] == [tmp_path / "b.md"]
    assert any("沒有出處連結" in e and "3.14" in e for e in errs)
    assert any("出處檔案不存在" in e for e in errs)
    v = fr.verify(doc, tmp_path)
    assert any("1.227" in e for e in v)


def test_nocheck_and_code_blocks_skipped(tmp_path):
    doc = "<!-- nocheck -->\n數字 9.99 不檢查\n<!-- /nocheck -->\n\n```\n7.77\n```\n\n# 標題 5.55\n"
    cs, errs = fr.claims(doc, tmp_path)
    assert cs == [] and errs == []


def test_references_check(tmp_path):
    _write(tmp_path, "use.md", "依 Hogan 1985 的阻抗控制\n")
    good = ("本文 [1] 與 [2]。\n\n<!-- bib -->\n[1] Hogan, N. Impedance. 1985. — [U](use.md)\n\n"
            "[2] Hogan, N. Part II. 1985. — [U](use.md)\n<!-- /bib -->\n")
    assert fr.check_references(good, tmp_path)[0] == []
    bad = ("本文 [1] 與 [3]。\n\n<!-- bib -->\n[1] Hogan, N. — [U](use.md)\n\n"
           "[2] Craig, J. — [U](use.md)\n<!-- /bib -->\n")
    errs = fr.check_references(bad, tmp_path)[0]
    assert any("[3] 不在文獻清單" in e for e in errs)
    assert any("文獻 [2] 未被引用" in e for e in errs)
    assert any("Craig" in e for e in errs)  # 第一作者不在所附專案檔案


def test_captions_check():
    ok = "![a](x.png)\n\n**圖 1**：說明\n\n**表 1**：表\n\n| a |\n|---|\n| 1 |\n"
    e, figs, tabs = fr.captions(ok)
    assert e == [] and figs == [(1, "說明", "x.png")] and tabs == [(1, "表")]
    bad = "![a](x.png)\n\n**圖 2**：說明\n\n![b](y.png)\n\n文字\n"
    e, _, _ = fr.captions(bad)
    assert any("不連續" in x for x in e) and any("圖片 2 張但圖說 1 個" in x for x in e)


def test_links_check(tmp_path):
    _write(tmp_path, "m.md", "# 標題一\n\n## 2. 第二節（T1）\n")
    doc = "# 本文\n\n[a](m.md#2-第二節t1)、[b](m.md#不存在)、[c](#本文)、[d](#沒有)、[e](missing.md)\n"
    errs, st = fr.check_links(doc, tmp_path, root=tmp_path)
    assert st["relative"] == 3
    want = ["錨點不存在：m.md#不存在", "錨點不存在：#沒有", "連結目標不存在：missing.md"]
    assert sorted(errs) == sorted(want)


def test_generate_replaces_only_auto_sections():
    doc = ("前文\n<!-- auto:figlist -->\n舊內容\n<!-- /auto:figlist -->\n後文\n\n"
           "![a](x.png)\n\n**圖 1**：說明\n")
    out = fr.generate(doc)
    assert out.startswith("前文\n<!-- auto:figlist -->\n| 編號 |") and out.endswith("**圖 1**：說明\n")
    assert "| 圖 1 | 說明 | [x.png](x.png) |" in out and "舊內容" not in out
    assert fr.generate(out) == out
    with pytest.raises(ValueError):
        fr.generate("<!-- auto:nope -->\n<!-- /auto:nope -->")
