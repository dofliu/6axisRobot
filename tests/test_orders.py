"""T304 高階指令語言層與規劃（不需物理）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sixaxis.orders import (
    Inventory,
    OrderError,
    expected_final,
    move,
    negative_utterance,
    normalize,
    parse,
    perturb,
    plan_program,
    realize,
    sample_program,
    split_clauses,
    tend,
    to_text,
    wait,
    zh_int,
)

CORPUS = Path(__file__).resolve().parents[1] / "data" / "t304_corpus.json"


def S(*st):
    return {"stages": [list(x) for x in st]}


def _inv(red=1, blue=2, green=2, tray=3):
    return Inventory(bench={"red": red, "blue": blue, "green": green}, tray=tray)


def _code(text):
    with pytest.raises(OrderError) as e:
        parse(text)
    return e.value


# ---------------------------------------------------------------------- 語言
def test_roadmap_example():
    assert parse("把紅色物件放到料箱 A，然後幫 CNC 上料 3 件") == S([move("red", "binA")], [tend(3)])
    # 簡體／全形寫法相同
    assert parse("把红色物件放到料箱Ａ，然后帮ＣＮＣ上料３件") == S([move("red", "binA")], [tend(3)])


def test_connectives_define_stages():
    a, b = "幫CNC加工2件", "分類藍色物件"
    seq = S([tend(2)], [move("blue", "binA")])
    par = S([tend(2), move("blue", "binA")])
    for sep in ("，然後", "，接著", "，再", "；", "。", "，完成後", "然後"):
        assert parse(a + sep + b) == seq, sep
    for sep in ("，同時", "，並", "，並且", "同時", "，順便"):
        assert parse(a + sep + b) == par, sep
    assert parse("一邊加工2件一邊分類藍色物件") == par
    assert parse("Machine 2 parts, then sort the blue blocks") == seq
    assert parse("Machine 2 parts while sorting the blue blocks") == par
    assert parse("machine 2 parts and sort the blue blocks") == par
    # 名詞片語中的 and（後接顏色）不是子句連接詞
    assert parse("put the blue and green objects into bin B") == S(
        [move("blue", "binB"), move("green", "binB")]
    )
    assert [r for r, _ in split_clauses("A，同時B，然後C")[1]] == ["seq", "par", "seq"]


def test_numbers_and_quantities():
    assert [zh_int(s) for s in ("3", "三", "兩", "二", "十", "十二", "二十", "九十九")] == [
        3,
        3,
        2,
        2,
        10,
        12,
        20,
        99,
    ]
    # 「零件」是名詞，不是 0 件（隨機往返測試曾抓到此錯誤）
    assert parse("幫CNC上料五件零件") == S([tend(5)])
    assert parse("把兩個藍色長方柱放到A箱") == S([move("blue", "binA", 2)])
    assert parse("put a blue block into bin A") == S([move("blue", "binA", 1)])
    # 未給數量＝全部
    assert (
        parse("把藍色物件放到料箱 A") == parse("把全部藍色物件放到料箱A") == S([move("blue", "binA", None)])
    )
    assert parse("等待2.5秒") == S([wait(2.5)])


@pytest.mark.parametrize(
    "text,code",
    [
        ("把黃色方塊放到料箱A", "UNKNOWN_OBJECT"),
        ("把紅色圓柱放到料箱A", "UNKNOWN_OBJECT"),
        ("把藍色物件放到料箱C", "INVALID_DEST"),
        ("把綠色圓柱放到料盤", "INVALID_DEST"),
        ("把藍色物件放到輸送帶", "INVALID_DEST"),
        ("分類紅色物件", "INVALID_DEST"),
        ("幫CNC上料", "MISSING"),
        ("把紅色方塊送進CNC加工", "MISSING"),
        ("幫CNC上料30件", "RANGE"),
        ("等待0秒", "RANGE"),
        ("把2個藍色和綠色物件放到料箱A", "AMBIGUOUS"),
        ("幫我整理一下", "SYNTAX"),
        ("把藍色物件放旁邊", "SYNTAX"),
        ("Tend the CNC", "MISSING"),
        ("Load parts into the CNC", "MISSING"),
        ("Sort the blue blocks and go faster", "SYNTAX"),
    ],
)
def test_language_errors(text, code):
    assert _code(text).code == code


def test_error_points_to_clause():
    e = _code("幫CNC加工2件，然後把黃色物件放到料箱A，同時等待2秒")
    assert e.code == "UNKNOWN_OBJECT" and e.clause == 1


def test_hand_corpus():
    corp = json.loads(CORPUS.read_text())
    assert len(corp["positive"]) >= 50 and len(corp["negative"]) >= 30
    for c in corp["positive"]:
        assert parse(c["text"]) == c["gold"], c["text"]
    for c in corp["negative"]:
        assert _code(c["text"]).code == c["code"], c["text"]


def test_generated_paraphrases_roundtrip():
    rng = np.random.default_rng(12)
    for i in range(600):
        lang = "zh" if i % 2 == 0 else "en"
        p = sample_program(rng)
        t = realize(p, rng, lang)
        assert parse(t) == p, t
        t2 = perturb(t, rng, lang)
        assert parse(t2) == p, t2
        assert parse(to_text(p, lang)) == p


def test_generated_negatives_never_accepted():
    rng = np.random.default_rng(13)
    for i in range(600):
        lang = "zh" if i % 2 == 0 else "en"
        t, code, ci = negative_utterance(rng, lang)
        e = _code(t)
        assert (e.code, e.clause) == (code, ci), t


def test_json_forms():
    p = S([move("red", "binA")], [tend(3), move("blue", "binB", 1)])
    assert normalize(p) == p
    js = {
        "tasks": [
            {"task": "move", "cls": "red", "to": "binA", "count": "all"},
            {
                "parallel": [
                    {"task": "tend", "count": 3},
                    {"task": "move", "cls": "blue", "to": "binB", "count": 1},
                ]
            },
        ]
    }
    assert normalize(js) == p and normalize(json.dumps(js)) == p
    # 語法糖：sort（預設料箱）、refill（＝紅色 → 料盤）
    assert normalize([{"task": "sort"}]) == S([move("blue", "binA"), move("green", "binB")])
    assert normalize([{"task": "refill", "count": 1}]) == S([move("red", "tray", 1)])
    for bad, code in (
        ([{"task": "fly"}], "SYNTAX"),
        ([{"task": "tend", "count": 2, "speed": 1}], "SYNTAX"),
        ([{"task": "tend", "count": 0}], "RANGE"),
        ([{"task": "move", "cls": "blue"}], "MISSING"),
        ([{"task": "move", "cls": "blue", "to": "tray"}], "INVALID_DEST"),
        ([], "SYNTAX"),
        ("{bad json", "SYNTAX"),
    ):
        with pytest.raises(OrderError) as e:
            normalize(bad)
        assert e.value.code == code


# ---------------------------------------------------------------------- 規劃
def test_plan_roadmap_example_skills_and_final_state():
    pl = plan_program(parse("把紅色物件放到料箱 A，然後幫 CNC 上料 3 件"), _inv())
    assert [dict(s.skills) for s in pl.stages] == [{"sort": 1}, {"load": 3, "unload": 3}]
    assert pl.stages[1].from_tray == 3 and pl.stages[1].from_bench == 0
    assert dict(expected_final(pl)) == {
        ("red_raw", "binA"): 1,
        ("red_fin", "belt"): 3,
        ("blue", "bench"): 2,
        ("green", "bench"): 2,
    }


@pytest.mark.parametrize(
    "text,code,stage",
    [
        ("幫 CNC 上料 5 件", "INSUFFICIENT", 0),
        ("把紅色物件放到料箱 A，同時幫 CNC 上料 4 件", "CONFLICT", 0),
        ("把紅色物件放到料箱 A，然後幫 CNC 上料 4 件", "INSUFFICIENT", 1),
        ("幫 CNC 上料 4 件，然後把紅色物件放到料箱 A", "INSUFFICIENT", 1),
        ("把藍色和綠色物件放到料箱 A", "CAPACITY", 0),
        ("把紅色方塊放到料箱 A，然後把所有藍色物件放到料箱 A", "CAPACITY", 1),
        ("Put 3 blue blocks into bin A", "INSUFFICIENT", 0),
        ("把所有藍色物件放到料箱A，同時把所有藍色物件放到料箱B", "CONFLICT", 0),
        ("把1個藍色物件放到料箱A，同時把2個藍色物件放到料箱B", "CONFLICT", 0),
        ("補料 2 件", "INSUFFICIENT", 0),
    ],
)
def test_plan_rejections(text, code, stage):
    with pytest.raises(OrderError) as e:
        plan_program(parse(text), _inv())
    assert (e.value.code, e.value.stage) == (code, stage)


def test_plan_raw_allocation():
    # 料盤優先；後續階段要用的紅色方塊不提前上料
    pl = plan_program(parse("幫 CNC 上料 3 件，然後把紅色方塊放到料箱 B"), _inv())
    assert (pl.stages[0].from_tray, pl.stages[0].from_bench) == (3, 0)
    pl = plan_program(parse("幫 CNC 上料 4 件"), _inv())
    assert (pl.stages[0].from_tray, pl.stages[0].from_bench) == (3, 1)
    # 同階段補料的方塊算料盤來源（取料區直接上料 0）
    pl = plan_program(parse("幫 CNC 上料 2 件，同時補料 1 件"), _inv(tray=1))
    assert (pl.stages[0].from_tray, pl.stages[0].from_bench, pl.stages[0].refill) == (2, 0, 1)
    # 「全部」依前面階段後的庫存具體化
    pl = plan_program(parse("把1個藍色物件放到料箱A，然後把藍色物件放到料箱B"), _inv())
    assert pl.stages[1].moves == [("blue", "binB", 1)]
    assert pl.stages[1].inv_after.bins == {"binA": 1, "binB": 1}
    pl = plan_program(parse("加工全部胚料"), _inv())
    assert pl.stages[0].tend == 4


# QA 2026-12-07 保留語料（scripts/qa_t304_heldout.py）中的對抗句：不在文法內的語意（否定、條件、來源料箱、
# 相對位置、時間單位、序數、倒裝時序、例外、比例、範圍、重複、附帶限制）必須拒絕，不得默默解讀成別的任務。
@pytest.mark.parametrize(
    "text",
    [
        "不要把藍色物件放到料箱 A",
        "別分類綠色物件",
        "把藍色物件放到料箱 A 旁邊",
        "把料箱 A 的藍色物件移到料箱 B",
        "如果料盤是空的，就補料 1 件",
        "等待 2 分鐘",
        "把第二個藍色物件放到料箱 A",
        "在分類藍色物件之前，先幫 CNC 加工 2 件",
        "加工 2 件之前先分類藍色物件",
        "除了藍色物件以外，其他都分類",
        "幫 CNC 上料三到四件",
        "幫 CNC 上料 3 件，但不要用料盤的胚料",
        "把紅色方塊放到料箱 A 兩次",
        "Do not put the blue blocks into bin A",
        "Move the blue blocks from bin A to bin B",
        "Wait 5 minutes",
        "Put the second blue block into bin A",
        "Wait 3 seconds after loading 2 parts into the CNC",
        "Sort the blue blocks after machining 2 parts",
        "Sort everything except the blue blocks",
        "Load 3 parts into the CNC but not from the tray",
        "Put the blue blocks into bin A unless bin A is full",
    ],
)
def test_heldout_adversarial_rejected(text):
    with pytest.raises(OrderError):
        parse(text)


def test_color_disjunction_is_set_union():
    # 「藍色或綠色物件」＝顏色謂詞的析取＝兩類物件的聯集（與「和」相同）；帶件數時無法分配 → AMBIGUOUS
    both = [[move("blue", "binA"), move("green", "binA")]]
    for t in ("把藍色或綠色物件放到料箱 A", "Put the blue or green objects into bin A",
              "把藍色和綠色物件放到料箱 A"):
        assert parse(t)["stages"] == both
    for t in ("把 2 個藍色或綠色物件放到料箱 A", "Put 2 blue or green objects into bin A"):
        with pytest.raises(OrderError) as e:
            parse(t)
        assert e.value.code == "AMBIGUOUS"
