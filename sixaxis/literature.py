"""Phase 6 文獻查核工具（T501–T503 共用）。

規則（CLAUDE.md「Phase 6–9 規則」）：每筆文獻都要以權威來源查核「確實存在且作者／標題／年份／出處一致」，
查不到或不一致就不列入，不得憑記憶補寫書目或 DOI。本模組把這條規則做成可重跑的程序：

1. 候選清單（``docs/literature/data/<Task>_sources.json``，人工撰寫）只給「識別碼＋預期的
   標題／第一作者／年份」；
2. ``verify_candidate`` 對每個識別碼查權威紀錄——DOI → Crossref REST API（``api.crossref.org/works/<doi>``），
   arXiv 編號 → arXiv API（``export.arxiv.org/api/query``），
   無 DOI 的會議/期刊頁（PMLR、JMLR、NeurIPS、OpenReview）
   → 頁面的 Highwire ``citation_*`` meta 標籤；比對標題（正規化後 SequenceMatcher 比值 ≥ ``TITLE_MIN``）、
   第一作者姓氏、年份（∈ 紀錄的 issued/print/online 年份）；
3. 至少一個權威紀錄三項皆符合才「通過」；不符的識別碼被剔除並記錄原因；整筆不通過者不列入；
4. BibTeX 條目**只由權威紀錄產生**（``bib_entry``），``note`` 欄寫查核來源 URL 與日期；
   主紀錄為出版頁 meta 標籤且
   arXiv 紀錄也符合、作者數相同時，作者欄取 arXiv（meta 標籤偶有欄位錯置）；
5. 「可比較數據」引用的英文原句須逐字出現在 arXiv 摘要（arXiv 後設資料為 CC0，可入庫）中
   （``check_evidence``）。

離線檢查（``tests/test_literature.py``）：bib 格式、鍵唯一、md 引用的 ``[@key]`` 都在 bib、
bib 與查核紀錄一致、
證據原句在入庫摘要中、數據欄的數字出現在證據原句中。
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIT = ROOT / "docs" / "literature"
BIB = LIT / "refs.bib"
CACHE = ROOT / "data" / "lit_cache"
UA = "6axisRobot-literature-check/1.0 (research reference verification; python-urllib)"
TITLE_MIN = 0.93  # 正規化標題 SequenceMatcher 比值下限（容許標點、大小寫、冠詞差異）
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"


# ---------------------------------------------------------------- 正規化
def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm_title(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")  # Crossref 標題可能含 <i>、MathML
    s = html.unescape(s)
    s = strip_accents(s).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z]", "", strip_accents(s or "").lower())


def title_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, norm_title(a), norm_title(b)).ratio()


def clean_text(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    return " ".join(html.unescape(s).split())


# ---------------------------------------------------------------- 網路（含快取）
NET = {"live": 0, "cache": 0}  # 本行程的實際連網請求數／快取命中數


def _get(url: str, accept: str = "application/json", cache: Path | None = CACHE, sleep: float = 0.0,
         retries: int = 3) -> tuple[int, str]:
    """GET url → (HTTP 狀態, 內容)。成功的回應存入快取（重跑不重複查詢；快取不入庫）。"""
    key = hashlib.sha256(url.encode()).hexdigest()[:24]
    if cache is not None:
        f = cache / f"{key}.json"
        if f.exists():
            NET["cache"] += 1
            d = json.loads(f.read_text(encoding="utf-8"))
            return d["status"], d["body"]
    NET["live"] += 1
    status, body = 0, ""
    for k in range(retries):
        if sleep:
            time.sleep(sleep)
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                status, body = r.status, r.read().decode("utf-8", "replace")
            break
        except urllib.error.HTTPError as e:
            status, body = e.code, ""
            if e.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:  # 網路暫時錯誤 → 退避重試
            status, body = -1, str(e)
        time.sleep(2 ** (k + 1))
    if cache is not None and status == 200:
        cache.mkdir(parents=True, exist_ok=True)
        (cache / f"{key}.json").write_text(json.dumps({"url": url, "status": status, "body": body}),
                                           encoding="utf-8")
    return status, body


def crossref_url(doi: str) -> str:
    return "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")


def arxiv_url(aid: str) -> str:
    return "https://export.arxiv.org/api/query?id_list=" + aid


# ---------------------------------------------------------------- 權威紀錄 → 統一格式
def _years(msg: dict) -> list[int]:
    ys = []
    for k in ("published-print", "issued", "published-online", "published"):
        dp = (msg.get(k) or {}).get("date-parts") or [[None]]
        if dp and dp[0] and dp[0][0]:
            ys.append(int(dp[0][0]))
    return ys


def parse_crossref(msg: dict) -> dict:
    authors = []
    for a in msg.get("author", []) or []:
        if a.get("family"):
            authors.append({"family": a["family"], "given": a.get("given", "")})
        elif a.get("name"):
            authors.append({"family": a["name"], "given": "", "org": True})
    ys = _years(msg)
    ctitle = msg.get("container-title") or []
    year_src = "date"
    if not ys:
        # 部分舊 IEEE 會議論文（如 ICRA 2003/2005）的 Crossref 紀錄沒有任何出版日期欄位；
        # 此時年份取自同一權威紀錄的會議/論文集名稱（container-title、event.name）中唯一的四位數年份
        cand = {int(m) for t in ctitle + [(msg.get("event") or {}).get("name", "")]
                for m in re.findall(r"(?<!\d)((?:19|20)\d\d)(?!\d)", t or "")}
        if len(cand) == 1:
            ys, year_src = sorted(cand), "container-title"
    return {
        "source": "crossref",
        "type": msg.get("type", ""),
        "title": clean_text((msg.get("title") or [""])[0]),
        "authors": authors,
        "years": sorted(set(ys)),
        "year": ys[0] if ys else None,  # published-print 優先，否則 issued
        "year_source": year_src,
        "venue": clean_text(ctitle[0]) if ctitle else "",
        "venues": [clean_text(c) for c in ctitle],
        "volume": msg.get("volume", ""),
        "number": msg.get("issue", ""),
        "pages": msg.get("page", "") or msg.get("article-number", ""),
        "publisher": msg.get("publisher", ""),
        "doi": (msg.get("DOI") or "").lower(),
    }


def parse_arxiv(xml: str) -> list[dict]:
    root = ET.fromstring(xml)
    out = []
    for e in root.findall(ATOM + "entry"):
        idu = (e.findtext(ATOM + "id") or "").strip()
        m = re.search(r"abs/([^v]+)(v\d+)?$", idu)
        if not m:
            continue
        aid, ver = m.group(1), (m.group(2) or "")
        names = [(a.findtext(ATOM + "name") or "").strip() for a in e.findall(ATOM + "author")]
        authors = []
        for n in names:
            parts = n.split()
            authors.append({"family": parts[-1] if parts else n, "given": " ".join(parts[:-1]), "full": n})
        pub = (e.findtext(ATOM + "published") or "")[:4]
        upd = (e.findtext(ATOM + "updated") or "")[:4]
        cat = e.find(ARXIV_NS + "primary_category")
        out.append({
            "source": "arxiv",
            "id": aid,
            "version": ver,
            "type": "preprint",
            "title": clean_text(e.findtext(ATOM + "title") or ""),
            "authors": authors,
            "years": sorted({int(y) for y in (pub, upd) if y}),
            "year": int(pub) if pub else None,
            "venue": "arXiv",
            "journal_ref": clean_text(e.findtext(ARXIV_NS + "journal_ref") or ""),
            "doi": (e.findtext(ARXIV_NS + "doi") or "").lower(),
            "primary_class": cat.get("term") if cat is not None else "",
            "abstract": clean_text(e.findtext(ATOM + "summary") or ""),
        })
    return out


def parse_meta(page: str, url: str) -> dict:
    """Highwire Press citation_* meta 標籤（PMLR、JMLR、NeurIPS、OpenReview、RSS 等）。"""
    metas: dict[str, list[str]] = {}
    for m in re.finditer(r"<meta\s+[^>]*>", page, flags=re.I):
        tag = m.group(0)
        n = re.search(r'name\s*=\s*"([^"]+)"', tag) or re.search(r"name\s*=\s*'([^']+)'", tag)
        c = re.search(r'content\s*=\s*"([^"]*)"', tag) or re.search(r"content\s*=\s*'([^']*)'", tag)
        if n and c and n.group(1).lower().startswith("citation_"):
            metas.setdefault(n.group(1).lower(), []).append(html.unescape(c.group(1)).strip())
    authors = []
    for a in metas.get("citation_author", []):
        if "," in a:
            fam, giv = [x.strip() for x in a.split(",", 1)]
            authors.append({"family": fam, "given": giv})
        else:
            p = a.split()
            fam, giv = (p[-1], " ".join(p[:-1])) if p else (a, "")
            authors.append({"family": fam, "given": giv, "full": a})
    ys = []
    for k in ("citation_publication_date", "citation_date", "citation_online_date", "citation_year"):
        for v in metas.get(k, []):
            m = re.search(r"(19|20)\d\d", v)
            if m:
                ys.append(int(m.group(0)))
    venue = ""
    for k in ("citation_conference_title", "citation_journal_title", "citation_inbook_title",
              "citation_conference"):
        if metas.get(k):
            venue = metas[k][0]
            break
    vol = (metas.get("citation_volume") or [""])[0]
    series = ""
    m = re.search(r"proceedings\.mlr\.press/v(\d+)/", url)
    if m:  # PMLR 頁面沒有 citation_volume：卷號取自權威頁面 URL
        vol, series = vol or m.group(1), "Proceedings of Machine Learning Research"
    first = (metas.get("citation_firstpage") or [""])[0]
    last = (metas.get("citation_lastpage") or [""])[0]
    return {
        "source": "meta",
        "url": url,
        "type": "journal-article" if metas.get("citation_journal_title") else "proceedings-article",
        "title": clean_text((metas.get("citation_title") or [""])[0]),
        "authors": authors,
        "years": sorted(set(ys)),
        "year": ys[0] if ys else None,
        "venue": venue,
        "volume": vol,
        "series": series,
        "number": (metas.get("citation_issue") or [""])[0],
        "pages": f"{first}--{last}" if first and last else first,
        "publisher": (metas.get("citation_publisher") or [""])[0],
        "doi": (metas.get("citation_doi") or [""])[0].lower(),
        "pdf": (metas.get("citation_pdf_url") or [""])[0],
    }


# ---------------------------------------------------------------- 查詢與比對
def lookup(kind: str, ident: str, cache: Path | None = CACHE) -> tuple[dict, dict | None]:
    """查一個識別碼 → (查詢紀錄, 權威紀錄或 None)。"""
    if kind == "doi":
        url = crossref_url(ident)
        st, body = _get(url, cache=cache)
        rec = parse_crossref(json.loads(body)["message"]) if st == 200 else None
    elif kind == "arxiv":
        url = arxiv_url(ident)
        st, body = _get(url, accept="application/atom+xml", cache=cache, sleep=3.0)
        recs = parse_arxiv(body) if st == 200 else []
        rec = next((r for r in recs if r["id"] == ident), None)
    elif kind == "url":
        url = ident
        st, body = _get(url, accept="text/html", cache=cache, sleep=1.0)
        rec = parse_meta(body, url) if st == 200 else None
        if rec is not None and not rec["title"]:
            rec = None
    else:
        raise ValueError(kind)
    return {"kind": kind, "id": ident, "url": url, "status": st, "found": rec is not None}, rec


def compare(expect: dict, rec: dict) -> dict:
    """預期（標題、第一作者姓氏、年份）vs 權威紀錄。"""
    r = title_ratio(expect["title"], rec["title"])
    fa = rec["authors"][0] if rec["authors"] else {}
    want = norm_name(expect["author"])
    fam = norm_name(fa.get("family", ""))
    a_ok = bool(want) and fam == want
    n = len(expect["author"].split())
    if not a_ok and want and n > 1 and fa.get("full"):
        # T503：arXiv/出版頁只有全名，姓氏取最後一字（"Quentin Le Lidec" → Lidec）；預期為多字姓氏時
        # 改以全名最後 n 個字比對（仍須完全相等，不接受子字串）
        a_ok = norm_name("".join(fa["full"].split()[-n:])) == want
    years = rec.get("years") or ([rec["year"]] if rec.get("year") else [])
    y_ok = int(expect["year"]) in years
    reasons = []
    if r < TITLE_MIN:
        reasons.append(f"標題不符（比值 {r:.3f}：{rec['title'][:80]}）")
    if not a_ok:
        reasons.append(f"第一作者不符（{fa.get('family', '?')}）")
    if not y_ok:
        reasons.append(f"年份不符（紀錄 {years}）")
    return {"title_ratio": round(r, 4), "author_ok": a_ok, "year_ok": y_ok, "ok": not reasons,
            "reasons": reasons}


def verify_candidate(c: dict, cache: Path | None = CACHE) -> dict:
    """一筆候選 → 查核結果（每個識別碼一次查詢）。通過＝至少一個權威紀錄三項皆符合。"""
    queries, records = [], {}
    for kind in ("doi", "url", "arxiv"):
        idents = c.get(kind)
        if not idents:
            continue
        for ident in idents if isinstance(idents, list) else [idents]:
            q, rec = lookup(kind, ident, cache=cache)
            if rec is None:
                q["result"] = "not_found"
                q["reasons"] = [f"查無紀錄（HTTP {q['status']}）"]
            else:
                exp = dict(c["expect"])
                if kind == "arxiv":  # arXiv 首版年份可早於正式出版年份
                    exp["year"] = c["expect"].get("arxiv_year", c["expect"]["year"])
                cmp = compare(exp, rec)
                q.update(cmp)
                q["result"] = "match" if cmp["ok"] else "mismatch"
                if cmp["ok"]:
                    records[kind] = rec
            queries.append(q)
    primary = next((k for k in ("doi", "url", "arxiv") if k in records), None)
    return {
        "key": c["key"],
        "status": "pass" if primary else "reject",
        "primary": primary,
        "queries": queries,
        "records": records,
        "rejected_ids": [f"{q['kind']}:{q['id']}" for q in queries if q["result"] != "match"],
        "reasons": [] if primary else sorted({r for q in queries for r in q.get("reasons", [])}),
    }


def check_evidence(c: dict, v: dict) -> list[dict]:
    """可比較數據的英文原句須逐字（忽略空白）出現在 arXiv 摘要中。"""
    abs_ = (v.get("records", {}).get("arxiv") or {}).get("abstract", "")
    flat = " ".join(abs_.split())
    out = []
    for e in c.get("evidence", []):
        q = " ".join(e["quote"].split())
        out.append({"quote": e["quote"], "found": bool(q) and q in flat})
    return out


# ---------------------------------------------------------------- BibTeX
def _bib_escape(s: str) -> str:
    return s.replace("{", "").replace("}", "").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def _authors(rec: dict) -> str:
    out = []
    for a in rec["authors"]:
        if a.get("org"):
            out.append("{" + a["family"] + "}")
        elif a.get("full"):  # arXiv/meta 只有全名：原樣交給 BibTeX 的 First von Last 解析
            out.append(a["full"])
        elif a.get("given"):
            out.append(f"{a['family']}, {a['given']}")
        else:
            out.append(a["family"])
    return " and ".join(out)


def bib_entry(key: str, v: dict, date: str) -> str:
    """只由權威紀錄產生 BibTeX（不使用候選清單的預期值）。"""
    recs = v["records"]
    rec = recs[v["primary"]]
    ax = recs.get("arxiv")
    arec = rec
    if v["primary"] == "url" and ax and len(ax["authors"]) == len(rec["authors"]):
        # 出版頁 meta 標籤偶有作者欄位錯誤（NeurIPS 2017 HER："Pieter Abbeel, OpenAI"）
        # → 作者數相同時用 arXiv 作者
        arec = ax
    f: dict[str, str] = {"author": _authors(arec), "title": "{" + _bib_escape(rec["title"]) + "}",
                         "year": str(rec["year"])}
    if v["primary"] == "arxiv":
        etype = "misc"
        f.update({"eprint": rec["id"], "archiveprefix": "arXiv", "primaryclass": rec["primary_class"],
                  "howpublished": f"arXiv:{rec['id']}", "url": f"https://arxiv.org/abs/{rec['id']}"})
    elif rec["type"] in BOOK_TYPES:  # 專書（Crossref book/monograph/reference-book）
        etype = "book"
        for k in ("publisher",):
            if rec.get(k):
                f[k] = _bib_escape(str(rec[k]))
        if rec.get("doi"):
            f["doi"] = rec["doi"]
    else:
        venue = rec["venue"]
        conf = venue.startswith("Proceedings of") or "Neural Information Processing Systems" in venue
        etype = "article" if rec["type"] == "journal-article" and not conf else "inproceedings"
        series = rec.get("series", "")
        if rec["type"] == "book-chapter" and len(rec.get("venues", [])) > 1:  # Springer：叢書名＋書名
            series = next((x for x in rec["venues"] if "Lecture Notes" in x), rec["venues"][0])
            venue = next(x for x in rec["venues"] if x != series)
        f["journal" if etype == "article" else "booktitle"] = _bib_escape(venue)
        if series:
            f["series"] = _bib_escape(series)
        for k in ("volume", "number", "pages", "publisher"):
            if rec.get(k):
                val = str(rec[k])
                f[k] = re.sub(r"-+", "--", val) if k == "pages" else _bib_escape(val)
        if rec.get("doi"):
            f["doi"] = rec["doi"]
        if v["primary"] == "url":
            f["url"] = rec["url"]
        if ax:
            f.update({"eprint": ax["id"], "archiveprefix": "arXiv"})
    srcs = [q["url"] for q in v["queries"] if q["result"] == "match"]
    f["note"] = f"Verified {date} via " + " ; ".join(srcs)
    body = ",\n".join(f"  {k} = {{{val}}}" if not val.startswith("{") else f"  {k} = {val}"
                      for k, val in f.items())
    return f"@{etype}{{{key},\n{body}\n}}\n"


def parse_bib(text: str) -> list[dict]:
    """簡易 BibTeX 解析（大括號配對）：[{type, key, fields}]；格式錯誤丟 ValueError。"""
    out, i, n = [], 0, len(text)
    while True:
        m = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,").search(text, i)
        if not m:
            break
        j, depth = m.end(), 1
        start = m.end()
        while j < n and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth:
            raise ValueError(f"大括號不配對：{m.group(2)}")
        body = text[start:j - 1]
        fields, k = {}, 0
        while k < len(body):
            fm = re.compile(r"\s*(\w+)\s*=\s*").match(body, k)
            if not fm:
                if body[k:].strip(" \n,"):
                    raise ValueError(f"欄位格式錯誤：{m.group(2)}：{body[k:k + 40]!r}")
                break
            name, k = fm.group(1).lower(), fm.end()
            if body[k] != "{":
                vm = re.compile(r"([^,\n]+)").match(body, k)
                val, k = vm.group(1).strip(), vm.end()
            else:
                d, s0 = 0, k
                while k < len(body):
                    if body[k] == "{":
                        d += 1
                    elif body[k] == "}":
                        d -= 1
                        if d == 0:
                            k += 1
                            break
                    k += 1
                val = body[s0 + 1:k - 1]
            if name in fields:
                raise ValueError(f"重複欄位 {name}：{m.group(2)}")
            fields[name] = val
            k = body.find(",", k) + 1 if body.find(",", k) >= 0 else len(body)
        out.append({"type": m.group(1).lower(), "key": m.group(2), "fields": fields})
        i = j
    return out


BOOK_TYPES = ("book", "monograph", "reference-book", "edited-book")
REQUIRED = {"book": ("author", "title", "publisher", "year", "note"),
            "article": ("author", "title", "journal", "year", "note"),
            "inproceedings": ("author", "title", "booktitle", "year", "note"),
            "misc": ("author", "title", "year", "eprint", "note")}


def check_bib(entries: list[dict]) -> list[str]:
    errs, seen = [], set()
    for e in entries:
        k = e["key"]
        if k in seen:
            errs.append(f"鍵重複：{k}")
        seen.add(k)
        if not re.fullmatch(r"[a-z][a-z0-9]*\d{4}[a-z0-9]*", k):
            errs.append(f"鍵格式（姓氏＋年份＋關鍵字，小寫）：{k}")
        need = REQUIRED.get(e["type"])
        if need is None:
            errs.append(f"不支援的類型 @{e['type']}：{k}")
            continue
        for f in need:
            if not e["fields"].get(f, "").strip():
                errs.append(f"缺欄位 {f}：{k}")
        y = e["fields"].get("year", "")
        if not re.fullmatch(r"(19|20)\d\d", y):
            errs.append(f"年份格式：{k}：{y}")
        d = e["fields"].get("doi", "")
        if d and not re.fullmatch(r"10\.\d{4,9}/\S+", d):
            errs.append(f"DOI 格式：{k}：{d}")
        if not re.search(r"Verified \d{4}-\d\d-\d\d via https?://", e["fields"].get("note", "")):
            errs.append(f"note 缺查核來源 URL：{k}")
    return errs


def cited_keys(md: str) -> list[str]:
    """Markdown 中 pandoc 式引用 [@a; @b] 的鍵。"""
    keys = []
    md = re.sub(r"`[^`\n]*`", "", md)  # 行內程式碼中的 [@key] 不算引用
    for m in re.finditer(r"\[(@[^\]]+)\]", md):
        keys += re.findall(r"@([A-Za-z0-9_:-]+)", m.group(1))
    return keys


def load_sources(task: str) -> dict:
    return json.loads((LIT / "data" / f"{task}_sources.json").read_text(encoding="utf-8"))


def load_verify(task: str) -> dict:
    return json.loads((LIT / "data" / f"{task}_verify.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 數字溯源
WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"


def _f(s: str) -> float:
    return float(s.replace(",", ""))


def ref_numbers(text: str) -> set[float]:
    """參考文字（英文摘要/原句）中的數值：阿拉伯數字（含 k/thousand/million/billion 倍率）＋英文數字詞。

    寬鬆擷取（參考端寬鬆、敘述端嚴格）。
    """
    out: set[float] = set()
    for m in re.finditer(_NUM + r"(\s*(?:k\b|thousand|million|billion))?", text, flags=re.I):
        v = _f(re.match(_NUM, m.group(0)).group(0))
        out.add(v)
        suf = (m.group(1) or "").strip().lower()
        out.add(v * {"k": 1e3, "thousand": 1e3, "million": 1e6, "billion": 1e9}.get(suf, 1))
    for w in re.findall(r"[A-Za-z]+", text):
        if w.lower() in WORDS:
            out.add(float(WORDS[w.lower()]))
    return out


def claim_numbers(text: str) -> list[tuple[str, float]]:
    """中文敘述中的數值記號（前後接英文字母者不算，如 T207a、TD3、s1；支援「萬」「多萬」）。"""
    out = []
    for m in re.finditer(r"(?<![A-Za-z\d.,])(" + _NUM + r")(?![A-Za-z\d])(\s*多?萬)?", text):
        v = _f(m.group(1)) * (1e4 if m.group(2) else 1)
        out.append((m.group(0).strip(), v))
    return out


def _has(vals: set[float], v: float) -> bool:
    return any(abs(v - x) <= 1e-9 * max(1.0, abs(x)) for x in vals)


def link_targets(text: str, links: dict) -> list[str]:
    return [links[t] for t in re.findall(r"\{([A-Z]\d{3}[a-z]?)\}", text) if t in links]


def expand_links(text: str, links: dict, base: str = "../test-reports/") -> str:
    return re.sub(r"\{([A-Z]\d{3}[a-z]?)\}", lambda m: f"[{m.group(1)}]({base}{links[m.group(1)]})"
                  if m.group(1) in links else m.group(0), text)


def file_has_number(text: str, tok: str) -> bool:
    t = re.escape(tok.replace(" ", ""))
    return re.search(r"(?<![\d.])" + t + r"(?!\d)", text) is not None


# ---------------------------------------------------------------- 文獻回顧 md 的自動段落
VENUE_ABBR = [
    ("Robotics: Science and Systems", "RSS"), ("The International Journal of Robotics Research", "IJRR"),
    ("Advances in Neural Information Processing Systems", "NeurIPS"),
    ("International Conference on Machine Learning", "ICML"), ("Conference on Robot Learning", "CoRL"),
    ("Journal of Machine Learning Research", "JMLR"),
    ("Annual Review of Control, Robotics, and Autonomous Systems", "Annu. Rev. Control Robot. Auton. Syst."),
    ("Proceedings of the AAAI Conference on Artificial Intelligence", "AAAI"),
    ("Proceedings of the Fourteenth International Conference on Artificial Intelligence and Statistics",
     "AISTATS"),
    ("IEEE Transactions on Automation Science and Engineering", "IEEE T-ASE"),
    ("IEEE Transactions on Evolutionary Computation", "IEEE TEVC"),
    ("Robotics and Autonomous Systems", "RAS"), ("Frontiers in Robotics and AI", "Front. Robot. AI"),
    # T503
    ("International Journal for Numerical Methods in Engineering", "Int. J. Numer. Methods Eng."),
    ("Computer Methods in Applied Mechanics and Engineering", "Comput. Methods Appl. Mech. Eng."),
    ("Proceedings of the National Academy of Sciences", "PNAS"),
    ("Journal of the American Statistical Association", "JASA"),
    ("Journal of the Royal Statistical Society Series B: Statistical Methodology", "J. R. Stat. Soc. B"),
    ("ACM Transactions on Software Engineering and Methodology", "ACM TOSEM"),
    ("IEEE Transactions on Software Engineering", "IEEE TSE"),
]

# Springer 叢書（book-chapter 的 container-title 之一）→ 簡寫；書名另取
SERIES_ABBR = {"Lecture Notes in Computer Science": "LNCS",
               "Springer Proceedings in Advanced Robotics": "SPAR"}
# 論文集名稱結尾括號縮寫的修正（IEEE S&P 的論文集名稱以 "(SP)" 結尾）
ACRONYM_FIX = {"SP": "IEEE S&P"}


CONF_ABBR = {
    "IEEE International Conference on Robotics and Automation": "ICRA",
    "IEEE/RSJ International Conference on Intelligent Robots and Systems": "IROS",
    "IEEE International Conference on Automation Science and Engineering": "CASE",
    "ACM SIGPLAN International Conference on Software Language Engineering": "SLE",
    "International Conference on Software Engineering: Software Engineering in Practice": "ICSE-SEIP",
    "IEEE Transactions on Robotics": "IEEE T-RO",
    "IEEE Robotics and Automation Letters": "IEEE RA-L",
    "IEEE Transactions on Dependable and Secure Computing": "IEEE TDSC",
    "IEEE Transactions on Industrial Informatics": "IEEE TII",
    "International Symposium on Experimental Robotics": "ISER",
}


def short_venue(rec: dict) -> str:
    if rec["source"] == "arxiv":
        return f"arXiv:{rec['id']}"
    if rec.get("type") in BOOK_TYPES:
        return f"專書（{rec.get('publisher', '')}）"
    v = rec["venue"]
    suffix = ""
    if rec["type"] == "book-chapter" and len(rec.get("venues", [])) > 1:  # Springer：叢書名＋書名
        series = next((x for x in rec["venues"] if x in SERIES_ABBR), None)
        if series is None:  # 舊規則：非 LNCS 名稱者為書名
            v = next((x for x in rec["venues"] if "Lecture Notes" not in x), v)
            suffix = "（LNCS）"
        else:
            v = next(x for x in rec["venues"] if x != series)
            suffix = f"（{SERIES_ABBR[series]}）"
    m = re.search(r"\(([A-Za-z/-]+)\)\s*$", v)
    if m and re.match(r"(19|20)\d\d ", v):
        v = ACRONYM_FIX.get(m.group(1), m.group(1))
    for full, ab in VENUE_ABBR:
        if v.startswith(full):
            v = ab + v[len(full):]
            break
    else:  # 無縮寫後綴的會議全名（如舊 IEEE 論文集）：去掉 Proceedings of the／年份／屆次／目錄編號後整名比對
        core = re.sub(r"^Proceedings of the\s+", "", v)
        core = re.sub(r"^(?:19|20)\d\d\s+", "", core)
        core = re.sub(r"^\d+(?:st|nd|rd|th)\s+", "", core)
        core = re.sub(r"\s*\(Cat\. No\.[^)]*\)\s*$", "", core)
        v = CONF_ABBR.get(core, v)
    if rec.get("series", "").startswith("Proceedings of Machine Learning Research") and rec.get("volume"):
        v += f"（PMLR {rec['volume']}）"
    return v + suffix


def label(rec: dict) -> str:
    a = rec["authors"]
    def fam_of(x):  # Crossref 偶有全大寫姓氏（STEWART）：顯示時轉為首字大寫
        f = x["family"]
        return f.title() if f.isupper() and len(f) > 3 else f

    fam = fam_of(a[0]) if a else "?"
    more = " et al." if len(a) > 2 else (" & " + fam_of(a[1]) if len(a) == 2 else "")
    return f"{fam}{more} {rec['year']}"


def cand_hash(c: dict) -> str:
    keep = {k: c.get(k) for k in ("key", "doi", "arxiv", "url", "expect")}
    keep["evidence"] = [e["quote"] for e in c.get("evidence", [])]
    return hashlib.sha256(json.dumps(keep, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def task_md(task: str) -> Path:
    return LIT / load_sources(task)["md"]


def _esc(s: str) -> str:
    return s.replace("|", "\\|")


def render_sections(task: str) -> dict[str, str]:
    src, ver = load_sources(task), load_verify(task)
    V = {v["key"]: v for v in ver["results"]}
    links = src.get("links", {})
    secs: dict[str, str] = {}
    passed = [c for c in src["candidates"] if V[c["key"]]["status"] == "pass"]
    st = ver["stats"]
    live = st.get("live_run", {})
    secs["stats"] = "\n".join([
        "| 項目 | 數量 |", "|---|---|",
        f"| 候選文獻 | {st['candidates']} |",
        f"| 識別碼查詢（DOI {st['queries_by_kind']['doi']}／arXiv {st['queries_by_kind']['arxiv']}／"
        f"出版頁 {st['queries_by_kind']['url']}） | {st['queries']} |",
        f"| 查詢結果：符合／不符／查無 | {st['query_results']['match']}／{st['query_results']['mismatch']}／"
        f"{st['query_results']['not_found']} |",
        f"| **通過（列入）** | **{st['pass']}** |",
        f"| 剔除（整筆不列入） | {st['reject']} |",
        f"| 通過條目中被剔除的次要識別碼 | {st['rejected_ids']} |",
        f"| 可比較數據原句：逐字見於 arXiv 摘要 | {st['evidence_found']}/{st['evidence']} |",
        f"| 連網查核：HTTP 請求／耗時 | {live.get('http_live', '—')}／{live.get('seconds', '—')} s |",
    ])
    # 年份 × 類別
    cats = src["categories"]
    bins = [(0, 2014, "≤ 2014"), (2015, 2017, "2015–17"), (2018, 2020, "2018–20"), (2021, 2023, "2021–23"),
            (2024, 2100, "2024–")]
    rows = ["| 類別 | " + " | ".join(b[2] for b in bins) + " | 合計 |", "|---" * (len(bins) + 2) + "|"]
    tot = [0] * len(bins)
    for k, name in cats.items():
        ys = [V[c["key"]]["records"][V[c["key"]]["primary"]]["year"] for c in passed if c["cat"] == k]
        cnt = [sum(lo <= y <= hi for y in ys) for lo, hi, _ in bins]
        tot = [a + b for a, b in zip(tot, cnt)]
        rows.append(f"| {k} {name} | " + " | ".join(str(x) for x in cnt) + f" | {len(ys)} |")
    rows.append("| 合計 | " + " | ".join(str(x) for x in tot) + f" | {sum(tot)} |")
    secs["years"] = "\n".join(rows)
    # 各類別文獻表
    for k in cats:
        rows = ["| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |", "|---|---|---|---|---|"]
        for c in passed:
            if c["cat"] != k:
                continue
            v = V[c["key"]]
            rec = v["records"][v["primary"]]
            ev = "；".join(f"{e['data']}<sup>[E]</sup>" for e in c.get("evidence", [])) or "—"
            rows.append(f"| {label(rec)} [@{c['key']}] | {_esc(short_venue(rec))} | {_esc(c['contrib'])} | "
                        f"{_esc(expand_links(c['relation'], links))} | {_esc(ev)} |")
        secs[f"cat:{k}"] = "\n".join(rows)
    # 剔除紀錄
    rows = ["| 候選 | 識別碼 | 結果 | 原因 | 處置 |", "|---|---|---|---|---|"]
    for c in src["candidates"]:
        v = V[c["key"]]
        for q in v["queries"]:
            if q["result"] == "match":
                continue
            act = "整筆不列入" if v["status"] == "reject" else "只剔除此識別碼（其他權威紀錄符合）"
            rows.append(f"| `{c['key']}` | {q['kind']}:{q['id']} | {q['result']} | "
                        f"{_esc('；'.join(q.get('reasons', [])))} | {act} |")
    secs["rejects"] = "\n".join(rows)
    # 證據原句
    out = []
    for c in passed:
        if not c.get("evidence"):
            continue
        ax = V[c["key"]]["records"].get("arxiv")
        out.append(f"- [@{c['key']}]（arXiv:{ax['id']}{ax.get('version', '')} 摘要）")
        for e in c["evidence"]:
            out.append(f"  - {e['data']}：“{e['quote']}”")
    secs["evidence"] = "\n".join(out)
    # 非 arXiv 摘要依據
    out = [f"- [@{c['key']}]：{c['basis']}" for c in passed if c.get("basis")]
    secs["basis"] = "\n".join(out) if out else "（無）"
    return secs


def render_task_md(task: str, md: str) -> str:
    secs = render_sections(task)

    def rep(m):
        name = m.group(1)
        if name not in secs:
            return m.group(0)
        return f"<!-- auto:{name} -->\n{secs[name]}\n<!-- /auto:{name} -->"

    return re.sub(r"<!-- auto:([\w:]+) -->.*?<!-- /auto:\1 -->", rep, md, flags=re.S)


def verify_files() -> list[Path]:
    return sorted((LIT / "data").glob("*_verify.json"))


def render_bib() -> str:
    """所有任務查核紀錄的通過條目 → refs.bib（依鍵排序；同鍵跨任務須為同一權威紀錄）。"""
    entries: dict[str, tuple[str, str]] = {}
    for f in verify_files():
        ver = json.loads(f.read_text(encoding="utf-8"))
        for v in ver["results"]:
            if v["status"] != "pass":
                continue
            e = bib_entry(v["key"], v, ver["date"])
            if v["key"] in entries and entries[v["key"]][1].split("note =")[0] != e.split("note =")[0]:
                raise ValueError(f"同鍵不同紀錄：{v['key']}（{entries[v['key']][0]} vs {ver['task']}）")
            entries.setdefault(v["key"], (ver["task"], e))
    head = ("% 6axisRobot Phase 6 已查核參考文獻\n"
            "% 自動產生：PYTHONPATH=. python3 scripts/lit_write.py <Task>\n"
            "% 每筆只由權威紀錄（Crossref／arXiv API／出版頁 citation_* 標籤）產生，note 欄為查核來源 URL。\n"
            "% 請勿手動編輯；查核紀錄見 docs/literature/data/<Task>_verify.json。\n\n")
    return head + "\n".join(entries[k][1] for k in sorted(entries))


def validate_task(task: str) -> list[str]:
    """離線檢查：查核紀錄與候選清單一致、敘述完整、證據逐字、數字可溯源、md 引用正確。"""
    src, ver = load_sources(task), load_verify(task)
    errs: list[str] = []
    V = {v["key"]: v for v in ver["results"]}
    links = src.get("links", {})
    if set(V) != {c["key"] for c in src["candidates"]}:
        errs.append("查核紀錄與候選清單的鍵不一致：重跑 scripts/lit_verify.py")
    reports = ROOT / "docs" / "test-reports"
    for c in src["candidates"]:
        v = V.get(c["key"])
        if v is None:
            continue
        if v.get("src_hash") != cand_hash(c):
            errs.append(f"{c['key']}：候選（識別碼/預期/證據）在查核後改過，需重跑 lit_verify")
        if v["status"] != "pass":
            continue
        if not c.get("contrib") or not c.get("relation"):
            errs.append(f"{c['key']}：缺一句話貢獻或與本專案的關係")
        ax = (v["records"].get("arxiv") or {}).get("abstract", "")
        if not ax and not c.get("basis"):
            errs.append(f"{c['key']}：無 arXiv 摘要時須寫 basis（內容依據）")
        if c.get("evidence") and not ax:
            errs.append(f"{c['key']}：證據原句需要 arXiv 摘要")
        for e, chk in zip(c.get("evidence", []), v.get("evidence", [])):
            if not chk["found"]:
                errs.append(f"{c['key']}：證據原句不在 arXiv 摘要中：{e['quote'][:50]}")
            ref = ref_numbers(e["quote"])
            for tok, val in claim_numbers(e["data"]):
                if not _has(ref, val):
                    errs.append(f"{c['key']}：數據「{tok}」不在證據原句中")
        if ax:  # 貢獻句的數字須見於 arXiv 摘要
            ref = ref_numbers(ax)
            for tok, val in claim_numbers(c["contrib"]):
                if not _has(ref, val):
                    errs.append(f"{c['key']}：貢獻句數字「{tok}」不在 arXiv 摘要中")
        tg = link_targets(c["relation"], links)
        for t in re.findall(r"\{([A-Z]\d{3}[a-z]?)\}", c["relation"]):
            if t not in links or not (reports / links[t]).exists():
                errs.append(f"{c['key']}：關係句連結 {{{t}}} 無對應報告")
        nums = claim_numbers(re.sub(r"\{[A-Z]\d{3}[a-z]?\}", " ", c["relation"]))
        if nums and not tg:
            errs.append(f"{c['key']}：關係句有數字但沒有報告連結")
        texts = [(reports / t).read_text(encoding="utf-8") for t in tg if (reports / t).exists()]
        for tok, _ in nums:
            if not any(file_has_number(tx, tok.replace("萬", "").replace("多", "").strip()) for tx in texts):
                errs.append(f"{c['key']}：關係句數字「{tok}」不在所連報告中")
    md = task_md(task).read_text(encoding="utf-8") if task_md(task).exists() else ""
    cited = set(cited_keys(md))
    passed = {k for k, v in V.items() if v["status"] == "pass"}
    if len(passed & cited) < src.get("min_refs", 0):
        errs.append(f"引用的已查核文獻 {len(passed & cited)} < {src.get('min_refs')}")
    for k in cited - passed:
        if k not in all_bib_keys():
            errs.append(f"md 引用未通過查核或不在 bib 的鍵：{k}")
    return errs


def all_bib_keys() -> set[str]:
    keys = set()
    for f in verify_files():
        res = json.loads(f.read_text(encoding="utf-8"))["results"]
        keys |= {v["key"] for v in res if v["status"] == "pass"}
    return keys
