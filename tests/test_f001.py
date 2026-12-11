"""F001：抓取置中檢查失敗時不在搬運高度張爪——下降到物件最低點離台面 RELEASE_GAP 後才張爪、退離後重拍。"""

from __future__ import annotations

import inspect

import numpy as np
import pybullet as pb
import pytest
from scipy.spatial.transform import Rotation as Rot

from sixaxis import scene as S
from sixaxis.guard import GuardCell, GuardConfig, run_guard_cell
from sixaxis.ordercell import run_order
from sixaxis.robot import rotz
from sixaxis.sorting import CLASSES, Z_CLEAR, grasp_candidates
from sixaxis.taskcell import RELEASE_GAP, CellConfig, TaskCell, lowest_offset, where


def test_lowest_offset_matches_vertex_and_rim_sampling():
    """支撐函數閉式解 vs 頂點枚舉（長方體）／底面與頂面圓周密集取樣（圓柱），隨機姿態。"""
    rng = np.random.default_rng(1)
    for cls in ("red", "blue", "green"):
        sp = CLASSES[cls].spec
        for R in Rot.random(50, random_state=rng).as_matrix():
            if sp.shape == "box":
                h = np.array(sp.size) / 2
                pts = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
            else:
                r, l = sp.size[0], sp.size[1] / 2
                th = np.linspace(0, 2 * np.pi, 7200, endpoint=False)
                ring = np.c_[r * np.cos(th), r * np.sin(th)]
                pts = np.r_[np.c_[ring, np.full(len(th), l)], np.c_[ring, np.full(len(th), -l)]]
            ref = -min((R @ p)[2] for p in pts)
            assert lowest_offset(sp, R) == pytest.approx(ref, abs=1e-6)
    assert lowest_offset(CLASSES["green"].spec, np.eye(3)) == pytest.approx(0.03)  # 直立：半長
    lying = Rot.from_euler("x", 90, degrees=True).as_matrix()
    assert lowest_offset(CLASSES["green"].spec, lying) == pytest.approx(0.025)  # 倒下：半徑


def test_flag_defaults_and_plumbing():
    assert CellConfig().low_release is True
    assert GuardConfig().recount is True
    assert inspect.signature(run_guard_cell).parameters["f001"].default is True
    assert inspect.signature(run_order).parameters["f001"].default is True


def _tilted_pick(low_release: bool, tilt_deg: float = 25.0, cls: str = "red"):
    """取料區物件繞夾爪閉合軸傾斜 tilt（暫時以固定約束撐住，抬升時解除）→ 夾穩但置中檢查（傾角 > 5°）失敗。"""
    c = TaskCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=300.0, low_release=low_release))
    bb: dict = {}
    c.observe(bb)
    det = next(d for d in bb["dets"] if d.cls == cls)
    it = c._item(bb, det)
    g = grasp_candidates(det, [(o.poly, o.top) for o in c.dets if o is not det])[0]
    cid = c.s.cid
    pos, q = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
    R0 = np.array(pb.getMatrixFromQuaternion(q)).reshape(3, 3)
    Rt = Rot.from_rotvec(np.radians(tilt_deg) * rotz(g.psi)[:, 1]).as_matrix() @ R0
    zc = S.BENCH_TOP + lowest_offset(CLASSES[cls].spec, Rt) + 0.001
    qt = Rot.from_matrix(Rt).as_quat()
    pb.resetBasePositionAndOrientation(it.body, [pos[0], pos[1], zc], qt, physicsClientId=cid)
    cons = pb.createConstraint(it.body, -1, -1, -1, pb.JOINT_FIXED, [0, 0, 0], [0, 0, 0],
                               [pos[0], pos[1], zc], childFrameOrientation=qt, physicsClientId=cid)
    orig = c._lin_z

    def lin_z(z, tag):
        if tag == "lift":
            pb.removeConstraint(cons, physicsClientId=cid)
        return orig(z, tag)

    c._lin_z = lin_z
    ok, _ = c._pick_bench(det, it)
    return c, it, ok, pos


@pytest.mark.slow
def test_centering_failure_puts_object_back_low():
    """新行為：張爪時物件最低點離台面 ≤ RELEASE_GAP（＋容差）；傾角小於翻倒角（方塊 45°）
    → 放回後自行回正、留在原處台面上；夾爪張開、TCP 回到搬運高度、下次觀測重拍。
    舊行為（旗標 False）在搬運高度張爪（最低點離台面 > 10 cm）。"""
    c, it, ok, pos0 = _tilted_pick(True)
    try:
        assert not ok
        rec = c.pick_release[-1]
        assert rec["mode"] == "low" and rec["grip_ok"] and rec["tilt_deg"] == pytest.approx(25.0, abs=1.0)
        assert rec["z_low_mm"] > 100.0  # 抬升後（置中檢查當下）
        assert 0.0 <= rec["gap_mm"] <= RELEASE_GAP * 1e3 + 1.0  # 張爪當下
        c.s.wait(1.0)
        p, q = pb.getBasePositionAndOrientation(it.body, physicsClientId=c.s.cid)
        R = np.array(pb.getMatrixFromQuaternion(q)).reshape(3, 3)
        assert np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))) < 1.0  # 回正
        assert p[2] == pytest.approx(S.BENCH_TOP + 0.025, abs=1e-3)  # 立在台面上
        assert np.hypot(p[0] - pos0[0], p[1] - pos0[1]) < 0.02 and where(p) == "bench"  # 原處附近
        assert np.mean(c.s.g.finger_pos()) < 0.002 and not c.ex.holding
        assert c.tcp()[2] == pytest.approx(Z_CLEAR, abs=2e-3)
        assert c._dirty is False  # _pick_bench 不重拍；_fail（技能層）標記重拍
        c._fail(next(x for x in c.items if x is it))
        assert c._dirty is True
    finally:
        c.close()
    c, it, ok, _ = _tilted_pick(False)
    try:
        rec = c.pick_release[-1]
        assert not ok and rec["mode"] == "clear" and rec["grip_ok"] and "gap_mm" not in rec
        assert rec["z_low_mm"] > 100.0  # 舊行為：在搬運高度張爪
    finally:
        c.close()


def test_grip_miss_opens_in_place():
    """閉合落空（指間沒有物件）時不下降：閉著的指頭下降可能撞到被推開的物件。
    F002 起預設的閉合前指間檢查會在閉合前就拒絕（jaw_absent），此處以 pretouch=False 單獨檢驗 F001 分支；
    F002 對同一情境的行為見 tests/test_f002.py::test_jaw_check_rejects_object_out_of_jaw。"""
    c = TaskCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=300.0, pretouch=False))
    try:
        bb: dict = {}
        c.observe(bb)
        det = next(d for d in bb["dets"] if d.cls == "red")
        it = c._item(bb, det)
        g = grasp_candidates(det, [(o.poly, o.top) for o in c.dets if o is not det])[0]
        cid = c.s.cid
        pos, q = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
        d = 0.06 * rotz(g.psi)[:2, 0]  # 沿指墊寬度方向移出 6 cm（指墊半寬 10 mm）
        xy = [pos[0] + d[0], pos[1] + d[1], pos[2]]
        pb.resetBasePositionAndOrientation(it.body, xy, q, physicsClientId=cid)
        ok, _ = c._pick_bench(det, it)
        rec = c.pick_release[-1]
        assert not ok and rec["mode"] == "clear" and not rec["grip_ok"]
        assert c.tcp()[2] == pytest.approx(Z_CLEAR, abs=2e-3)
    finally:
        c.close()


@pytest.mark.slow
def test_recount_after_pick_fail_escalates_missing_object():
    """取料失敗後重拍清點：物件離開視野（滾落台面）→ 升級 part_lost、該物件標記遺失；
    物件仍在（一致偵測數足夠）→ 不升級；recount=False（修正前）→ 靜默從黑板消失。"""
    for recount, gone in ((True, True), (True, False), (False, True)):
        c = GuardCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=300.0),
                      gcfg=GuardConfig(guard=True, recount=recount))
        try:
            bb: dict = {}
            c.observe(bb)
            it = next(x for x in c.items if x.cls == "green")
            n0 = sum(1 for d in bb["sortable"] if d.cls == "green")
            if gone:  # 例如倒下後滾出台面
                cid = c.s.cid
                pb.resetBasePositionAndOrientation(it.body, [1.2, 0.9, 0.03], [0, 0, 0, 1],
                                                   physicsClientId=cid)
            c._fail(it)
            c.observe(bb)
            lost = [o for o in c.operator if o["why"] == "part_lost"]
            n1 = sum(1 for d in bb["sortable"] if d.cls == "green")
            if recount and gone:
                assert len(lost) == 1 and lost[0]["after"] == "pick_fail" and lost[0]["cls"] == "green"
                assert lost[0]["n_det"] == n0 - 1 and lost[0]["n_exp"] == n0
                assert it.done and it.lost and n1 == n0 - 1
            elif recount:
                assert not lost and not it.done and n1 == n0
            else:
                assert not c.operator and not it.done and n1 == n0 - 1  # 舊行為：不升級
        finally:
            c.close()


def test_recount_keeps_replaced_object_when_other_one_is_missing():
    """缺的是同類別的另一件（例如被推倒/滾走），失敗物件已放回抓取點：
    只升級（which = other），不放棄失敗物件；
    同一缺件不重複升級。"""
    c = GuardCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=300.0), gcfg=GuardConfig(guard=True))
    try:
        bb: dict = {}
        c.observe(bb)
        blues = [x for x in c.items if x.cls == "blue"]
        assert len(blues) == 2
        failed, other = blues
        cid = c.s.cid
        pb.resetBasePositionAndOrientation(other.body, [1.2, 0.9, 0.03], [0, 0, 0, 1], physicsClientId=cid)
        xy = pb.getBasePositionAndOrientation(failed.body, physicsClientId=cid)[0][:2]
        c._recount.append((failed, tuple(xy)))  # 等同在 failed 上方取料失敗後呼叫 _fail
        failed.fails += 1
        c._dirty = True
        c.observe(bb)
        lost = [o for o in c.operator if o["why"] == "part_lost"]
        assert len(lost) == 1 and lost[0]["which"] == "other" and lost[0]["cls"] == "blue"
        assert not failed.done and not getattr(failed, "lost", False)
        assert any(c._item(bb, d) is failed for d in bb["sortable"])  # 仍可重抓
        c._recount.append((failed, tuple(xy)))  # 再失敗一次：缺件已升級過，不重複
        c._dirty = True
        c.observe(bb)
        assert len([o for o in c.operator if o["why"] == "part_lost"]) == 1
    finally:
        c.close()
