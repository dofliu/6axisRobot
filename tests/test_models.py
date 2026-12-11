"""T401 model 層：已訓練模型的同種子回歸（相對報告 JSON 的逐回合紀錄）。

各任務原有的門檻測試（test_rltrain/test_rlpick/test_rlplace/test_rlrand/test_rlobst）只檢查「最佳模型」的
20 回合成功率 ≥ 固定門檻；本檔把**所有已提交、有 200 情境報告紀錄的模型**接上報告數字：
在報告的 200 組測試情境（種子 1000–1199，與訓練/評估種子不重疊）中取前 20 組重跑，
與報告 JSON 記錄的同一種子成功旗標比較。

判準（evaluate 確定性：同種子、同程式、同 numpy 版本應逐回合相同）：
  * numpy 版本有快照時**逐回合完全相同**：2.4.6＝報告原始版本（T401 實測 20 模型 × 20 種子與報告 0 翻轉）；
    2.5.3＝容器預裝版本，相對報告的翻轉種子由 T401 實測記錄在 `2026-12-11_T401.json` 的 `regress`
    （pytest 內與獨立執行 20/20 相同）。期望值＝報告旗標在記錄的翻轉種子上取反。
  * 其他 numpy 版本：成功數 ≥ 參考 − TOL（2）且逐回合翻轉 ≤ MAX_FLIPS（4）。依據：唯一的跨版本資料
    （2.4.6 → 2.5.3）中每個模型翻轉 ≤ 2、成功數最多少 1，界限取其兩倍；
    策略被程式改動破壞（成功數大幅下降）仍會失敗。
所以這是「環境／控制／策略包裝程式改動後，已訓練模型的行為是否仍與報告一致」的回歸，而不是能力門檻
（例如 sac_pick_s1 的參考成功數本來就是 0，門檻只保證不改變）。

參考來源：T207a（`compare.RL_MODELS` 14 個模型，`compare.run_compare_episode`）、
T205 最終（無 DR 組 3 個模型在 DR 測試環境 "test"）、T302b（感知組 3 個模型在真值觀測條件 "gt"）。
"""

import functools
import json
from pathlib import Path

import numpy as np
import pytest

from sixaxis import compare as C

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MODELS = ROOT / "models"
SEEDS = list(range(1000, 1020))
TOL = 2
MAX_FLIPS = 4
KNOWN = DATA / "2026-12-11_T401.json"  # regress[numpy 版本][task-name]["flips"]：相對報告紀錄的翻轉種子

SOURCES = {
    "T207a": "2026-12-02_T207a.json",
    "T205": "2026-11-29_T205_final.json",
    "T302b": "2026-12-07_T302b.json",
}


@functools.lru_cache(maxsize=None)
def _json(src):
    return json.loads((DATA / SOURCES[src]).read_text())


def _ref(src, task, name):
    d = _json(src)
    rows = {"T207a": lambda: d["results"][task][name],
            "T205": lambda: d["per_episode"][name]["test"],
            "T302b": lambda: d["results"]["gt"][name]}[src]()
    return {int(r["seed"]): bool(r["success"]) for r in rows if int(r["seed"]) in SEEDS}


@functools.lru_cache(maxsize=None)
def _known():
    return json.loads(KNOWN.read_text()).get("regress", {}) if KNOWN.exists() else {}


def expected(task, name, src, version):
    """(期望成功旗標, 是否逐回合精確)。有該 numpy 版本的快照時，期望＝報告旗標在快照翻轉種子上取反。"""
    ref = _ref(src, task, name)
    rec = _known().get(version, {}).get(f"{task}-{name}")
    if rec is None:
        return ref, False
    flips = set(rec["flips"])
    return {s: (not v) if s in flips else v for s, v in ref.items()}, True


CASES = [(task, name, "T207a") for task, names in C.RL_MODELS.items() for name in names]
CASES += [("randplace", f"sac_rand_nodr_demo_s{i}", "T205") for i in range(3)]
CASES += [("randplace", f"sac_percept_s{i}", "T302b") for i in range(3)]


def test_reference_rows_complete():
    """參考 JSON 對每個案例都有 20 個種子；兩個已知 numpy 版本都有每個案例的快照，且 2.4.6 與報告 0 翻轉
    （不讀模型檔，屬 fast 層）。"""
    for task, name, src in CASES:
        assert sorted(_ref(src, task, name)) == SEEDS, (task, name, src)
        for ver in ("2.4.6", "2.5.3"):
            exp, exact = expected(task, name, src, ver)
            assert exact and sorted(exp) == SEEDS, (task, name, ver)
        assert expected(task, name, src, "2.4.6")[0] == _ref(src, task, name)
        exp, ref = expected(task, name, src, "2.5.3")[0], _ref(src, task, name)
        assert [s for s in SEEDS if exp[s] != ref[s]] == _known()["2.5.3"][f"{task}-{name}"]["flips"]
    assert expected("reach", "sac_ee", "T207a", "0.0.0") == (_ref("T207a", "reach", "sac_ee"), False)


@pytest.mark.model
@pytest.mark.parametrize("task,name,src", CASES, ids=[f"{t}-{n}" for t, n, _ in CASES])
def test_same_seed_regression(task, name, src, record_property):
    if not (MODELS / f"{name}_best.zip").exists():
        pytest.skip(f"models/{name}_best.zip 不存在")
    import torch

    nth = torch.get_num_threads()
    torch.set_num_threads(1)  # 與報告評估相同（單執行緒推論）；結束後還原，不影響之後的測試
    ref = _ref(src, task, name)
    env, pol = C.make(task, name)
    try:
        got = {s: bool(C.run_compare_episode(task, env, pol, s)["success"]) for s in SEEDS}
    finally:
        env.close()
        torch.set_num_threads(nth)
    flips = [s for s in SEEDS if got[s] != ref[s]]
    n_ref, n_got = sum(ref.values()), sum(got.values())
    exp, exact = expected(task, name, src, np.__version__)
    record_property("ref_success", n_ref)
    record_property("got_success", n_got)
    record_property("flips", json.dumps(flips))
    record_property("mode", f"exact-{np.__version__}" if exact else "tolerance")
    if exact:
        diff = [s for s in SEEDS if got[s] != exp[s]]
        assert not diff, f"{name}: numpy {np.__version__} 快照逐回合不符 {diff}（相對報告翻轉 {flips}）"
    else:
        assert n_got >= n_ref - TOL, f"{name}: 成功 {n_got}/20 < 參考 {n_ref}/20 − {TOL}（翻轉 {flips}）"
        assert len(flips) <= MAX_FLIPS, f"{name}: 翻轉 {flips}"
