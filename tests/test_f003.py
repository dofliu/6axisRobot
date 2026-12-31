"""F003：鬆爪時指墊–物件接觸鎖死（PyBullet 持久流形過期法向）修正與未張開原因判別。"""

import pytest

pytest.importorskip("pybullet")

from sixaxis.contactfix import COS_STALE, lock_predicted, release_trial, wrap_deg  # noqa: E402
from sixaxis.guard import run_guard_cell  # noqa: E402


def test_wrap_and_prediction():
    assert wrap_deg(190.0) == pytest.approx(-170.0)
    assert wrap_deg(-181.0) == pytest.approx(179.0)
    assert not lock_predicted(85.0) and lock_predicted(95.0) and lock_predicted(-180.0)
    assert not lock_predicted(180.0, has_stale=False)
    assert -0.05 < COS_STALE < 0.0


def test_no_stale_point_without_large_rotation():
    """|Δψ| ≤ 90°：舊點法向與指墊夾角 < 90°，不算反向、不鎖死；修正不動作，結果與關閉時逐位元相同。"""
    a = release_trial("cube", 85.0, yaw_off_deg=0.8, fix=False)
    b = release_trial("cube", 85.0, yaw_off_deg=0.8, fix=True)
    assert a["n_stale"] == 0 and not a["locked"] and 60.0 < a["max_angle_deg"] < 90.0
    assert b["purges"] == 0
    for k in ("stroke_open_mm", "obj_dxy_mm", "obj_shift_mm", "max_angle_deg"):
        assert a[k] == b[k]
    c = release_trial("cube", 0.0, yaw_off_deg=0.8, fix=False)
    assert c["max_angle_deg"] < 3.0  # 不轉：所有內面接觸法向 ≈ n_face（符號慣例檢查）


def test_lock_with_stale_points_on_both_pads_and_fix():
    """seed 51 機制的受控重現：藍柱以 60 mm 方向夾持、持物轉 180° → 兩指各有反向舊點、張開被鎖死
    （行程停在夾持值）；修正後清除一次、正常張開、物件不被帶動。"""
    a = release_trial("block60", 180.0, yaw_off_deg=0.8, fix=False)
    assert a["both_pads"] and a["max_angle_deg"] > 170.0
    assert a["locked"] and a["stroke_open_mm"] == pytest.approx(a["stroke_hold_mm"], abs=0.3)
    b = release_trial("block60", 180.0, yaw_off_deg=0.8, fix=True)
    assert b["purges"] == 1 and not b["locked"] and b["obj_dxy_mm"] < 0.5


def test_one_pad_stale_drags_object():
    """只有一指有反向舊點：不鎖死但張開時物件被那一指拖走（放置誤差）；修正後 < 0.5 mm。"""
    a = release_trial("block40", 180.0, yaw_off_deg=0.0, fix=False)
    assert not a["both_pads"] and a["n_stale"] > 0 and not a["locked"] and a["obj_dxy_mm"] > 5.0
    b = release_trial("block40", 180.0, yaw_off_deg=0.0, fix=True)
    assert b["purges"] == 1 and b["obj_dxy_mm"] < 0.5


@pytest.mark.slow
def test_seed51_cell_fix_and_jam_diagnosis():
    """T208d 推移 seed 51（QA 重現指令）：
    F003 前：料箱鬆爪鎖死 → no_open → gripper_fault（誤診）；
    F003：鬆爪前清除反向舊點 → 正常張開、藍柱進料箱 A、無 no_open；
    舊接觸模型＋新判別：驅動器朝張開方向飽和且兩指墊受力 → jammed → 以 part_jammed（夾爪正常）升級。
    固定 f004=False：此情境在 F002 行為下發現（補料預觸中止後同一 tick 以舊影像分類藍柱、持物轉 178.7°）；
    F004 中止後先重拍，藍柱改以不需大轉角的方式取放，不再產生反向舊點（見 test_seed51_f004_no_lock）。"""
    old = run_guard_cell(51, "move", guard=True, f003=False, t_limit=25.0, f004=False, f005=False,
                         f006=False, f013=False)
    assert old["gripper_fault"] == "no_open" and [o["why"] for o in old["operator"]] == ["gripper_fault"]
    new = run_guard_cell(51, "move", guard=True, t_limit=25.0, f004=False, f005=False, f006=False, f013=False)
    assert len(new["release_purges"]) == 1 and new["release_purges"][0]["max_angle_deg"] > 170.0
    assert not any(a["kind"] in ("no_open", "jammed") for a in new["alarms"]) and new["gripper_fault"] is None
    assert sum(f["cls"] == "blue" and f["where"] == "binA" for f in new["final"]) >= 1
    jam = run_guard_cell(51, "move", guard=True, release_fix=False, t_limit=25.0, f004=False, f005=False,
                         f006=False, f013=False)
    assert jam["gripper_fault"] == "jammed"
    assert [o["why"] for o in jam["operator"]] == ["part_jammed"]
    assert any(a["kind"] == "jammed" and a["effort_N"] < -25.0 for a in jam["alarms"])
    assert not any(a["kind"] == "no_open" for a in jam["alarms"])


@pytest.mark.slow
def test_injected_no_open_stays_driver_fault():
    """注入「驅動器無回應」（第 1 次張開指令被忽略 D 秒）：出力仍朝閉合方向 → 判為 no_open（原 T208d 路徑），
    不是 jammed；F003 開/關逐位元相同。"""
    a = run_guard_cell(1, "no_open_tr", guard=True, t_limit=20.0)
    b = run_guard_cell(1, "no_open_tr", guard=True, f003=False, t_limit=20.0)
    kinds = [x["kind"] for x in a["alarms"]]
    assert "no_open" in kinds and "jammed" not in kinds
    assert a["release_purges"] == []
    for k in ("makespan", "alarms", "recoveries", "final", "skills"):
        assert a[k] == b[k]
