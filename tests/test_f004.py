"""F004：預觸中止的抓取角排除（ban）——以預觸命中表面為證據失效、選件與取料一致、中止後結束 tick、升級診斷。"""

import inspect

import numpy as np
import pybullet as pb
import pytest

from sixaxis import bt
from sixaxis import scene as S
from sixaxis.guard import GuardCell, GuardConfig, run_guard_cell
from sixaxis.ordercell import run_order
from sixaxis.shift import ShiftConfig
from sixaxis.sorting import ZONE, grasp_candidates
from sixaxis.taskcell import BAN_ESC, CellConfig, PsiBan, TaskCell


def test_flags_default():
    assert CellConfig().ban_fix is True and ShiftConfig().ban_fix is True
    assert inspect.signature(run_guard_cell).parameters["f004"].default is True
    assert inspect.signature(run_order).parameters["f004"].default is True
    b = PsiBan(0.1, 0.2, 0.3)
    assert b[:3] == (0.1, 0.2, 0.3) and b[2] == 0.3  # 與 F002 (x, y, ψ) 三元組相容


def _cell(cls=TaskCell, ban_fix=True, **kw):
    return cls(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=300.0, ban_fix=ban_fix), **kw)


def _ban_all(c, det, it, pts):
    for g in grasp_candidates(det, c._grasp_others(det)):
        it.bad_psi.append(PsiBan(float(det.xy[0]), float(det.xy[1]), g.psi, c.t - 1.0, pts, "descent"))


def _target(c, bb):
    """取料區一件可抓物件與另一件鄰物（皆有抓取候選）。"""
    det = next(d for d in bb["dets"] if d.cls in ("blue", "green") and c._grasp_psi(d) is not None)
    other = next(d for d in bb["dets"] if d is not det)
    return det, c._item(bb, det), other, c._item(bb, other)


def test_ban_expires_only_when_hit_surface_is_gone():
    """命中點落在鄰物頂面：新影像中鄰物仍在 → 排除有效；鄰物移走後的新影像 → 排除失效、自物件移除並記錄。
    命中點在空台面上方（表面不存在）→ 第一張新影像即失效。"""
    c = _cell()
    try:
        bb: dict = {}
        c.observe(bb)
        det, it, other, oit = _target(c, bb)
        psi = c._grasp_psi(det)
        on = (float(other.xy[0]), float(other.xy[1]), float(other.top))  # 鄰物頂面
        it.bad_psi.append(PsiBan(float(det.xy[0]), float(det.xy[1]), psi, c.t - 1.0, (on,), "descent"))
        assert c._banned(it, det, psi) and c._banned(it, det, psi + np.pi)  # mod π
        assert c._grasp_psi(det) != pytest.approx(psi)
        # 偵測位置不同（≥ 5 mm）→ 不適用（F002 規則）
        far = type(det)(**{**det.__dict__, "xy": det.xy + np.array([0.006, 0.0])})
        assert not c._banned(it, far, psi)
        # 鄰物移走 → 新影像 → 表面已移走 → 失效
        pb.resetBasePositionAndOrientation(oit.body, [1.5, 1.5, 0.2], [0, 0, 0, 1], physicsClientId=c.s.cid)
        c._dirty = True
        bb = {}
        c.observe(bb)
        det2 = min(bb["dets"], key=lambda d: np.hypot(*(d.xy - det.xy)))
        assert np.hypot(*(det2.xy - det.xy)) < 0.005
        assert not c._banned(it, det2, psi)
        assert it.bad_psi == [] and c.ban_log[-1]["ev"] == "expire" and c.ban_log[-1]["why"] == "surface_gone"
        assert c._grasp_psi(det2) is not None
    finally:
        c.close()


@pytest.mark.slow
def test_selection_matches_execution_and_all_banned_is_not_a_failure():
    """全部候選被排除（命中表面＝目標自身頂面，仍在）：F004 選件看不到它（`_grasp_psi` None、`_all_banned`），
    取料不動手臂、不計中止/失敗，技能回 RUNNING（結束本次 tick）。
    F002 行為：選件仍選中它、取料 0 s 失敗計入 fails。"""
    for fix in (True, False):
        c = _cell(ban_fix=fix)
        try:
            bb: dict = {}
            c.observe(bb)
            det, it, _, _ = _target(c, bb)
            on = (float(det.xy[0]), float(det.xy[1]), float(det.top))
            _ban_all(c, det, it, (on,))
            t0, q0 = c.t, c.s.sim.get_state()[0].copy()
            ok, _ = c._pick_bench(det, it)
            assert not ok and c.t == t0 and np.array_equal(c.s.sim.get_state()[0], q0)
            c._pick_failed(it)
            if fix:
                assert c._grasp_psi(det) is None and c._all_banned(det)
                assert it.fails == 0 and it.aborts == 0 and c.ban_log[-1]["ev"] == "skip"
                assert c._skill_status(False) is bt.Status.RUNNING
                assert c._skill_status(False) is False  # 只結束一次
            else:
                assert c._grasp_psi(det) is not None and not c._all_banned(det)
                assert it.fails == 1 and c._skill_status(False) is False
        finally:
            c.close()


def test_loadable_and_capacity_skip_banned_red():
    c = _cell()
    try:
        bb: dict = {}
        c.observe(bb)
        red = bb["bench_red"][0]
        it = c._item(bb, red)
        on = (float(red.xy[0]), float(red.xy[1]), float(red.top))
        assert c.loadable(bb) == bb["bench_red"] and c.raw_available(bb)
        _ban_all(c, red, it, (on,))
        assert red not in c.loadable(bb)
        W, _ = c.side_capacity({**bb, "t_rem": 10.0})
        assert np.isfinite(W)
    finally:
        c.close()


def test_guard_escalates_pretouch_blocked_after_ban_esc():
    """只因排除而無候選持續 > BAN_ESC → 一次 pretouch_blocked（附命中點）；排除失效後計時重設。"""
    c = _cell(GuardCell, gcfg=GuardConfig(guard=True))
    try:
        bb: dict = {}
        c.observe(bb)
        det, it, _, _ = _target(c, bb)
        on = (float(det.xy[0]), float(det.xy[1]), float(det.top))
        _ban_all(c, det, it, (on,))
        c.observe(bb)
        assert it.ban_since == pytest.approx(c.t)
        assert not any(o["why"] == "pretouch_blocked" for o in c.operator)
        it.ban_since = c.t - BAN_ESC - 0.1
        c.observe(bb)
        c.observe(bb)
        calls = [o for o in c.operator if o["why"] == "pretouch_blocked"]
        assert len(calls) == 1 and calls[0]["body"] == it.body and calls[0]["pts"] == [list(on)]
        it.bad_psi.clear()
        c.observe(bb)
        assert it.ban_since is None and it.ban_escalated is False
    finally:
        c.close()


def test_abort_bookkeeping_unchanged_without_bans():
    """F002 中止簿記（無排除時）不受 F004 影響；中止後技能結束本次 tick。"""
    c = _cell(GuardCell, gcfg=GuardConfig(guard=True))
    try:
        it = c.items[0]
        c._aborted = True
        c._pick_failed(it)
        assert it.aborts == 1 and it.fails == 0 and c._skill_status(False) is bt.Status.RUNNING
        c._pick_failed(it)
        assert it.fails == 1 and c._skill_status(False) is False
    finally:
        c.close()


def test_camera_keeps_depth_for_queries():
    c = _cell()
    try:
        c._camera()
        P = c._cam_img["P"]
        assert P.shape == (c.cam.size, c.cam.size, 3) and c._cam_img["t"] == c.t
        # 空台面上方 3 cm 的點：表面不存在；台面上的點：存在（取離所有偵測最遠的取料區角落）
        corners = [(x, y) for x in (ZONE[0] + 0.005, ZONE[1] - 0.005)
                   for y in (ZONE[2] + 0.005, ZONE[3] - 0.005)]
        x, y = max(corners, key=lambda p: min(np.hypot(p[0] - d.xy[0], p[1] - d.xy[1]) for d in c.dets))
        assert not c._surface_present((x, y, S.BENCH_TOP + 0.03))
        assert c._surface_present((x, y, S.BENCH_TOP))
        assert c._surface_present((5.0, 5.0, 0.5))  # 影像外 → 保守視為仍在
    finally:
        c.close()


@pytest.mark.slow
def test_no_ban_episode_identical_to_f003():
    """無預觸中止的回合：F004 開/關逐位元相同（T208d 標稱 seed 1，前 40 s）。"""
    a = run_guard_cell(1, "nominal", guard=True, t_limit=40.0)
    b = run_guard_cell(1, "nominal", guard=True, t_limit=40.0, f004=False)
    assert a["skills"] == b["skills"] and a["makespan"] == b["makespan"] and a["bans"] == []


@pytest.mark.slow
def test_seed51_f004_no_lock():
    """T208d 推移 seed 51（F003 情境）在 F004 預設下：補料指間拒絕後結束 tick、重拍再分類，藍柱進料箱 A、
    無反向舊點清除、無夾爪故障；排除記錄 1 筆。
    固定 f005=False：F005 前的注入器（落點與治具重疊＝F003 情境）；f006=False：F006 前的相機。"""
    m = run_guard_cell(51, "move", guard=True, t_limit=25.0, f005=False, f006=False, f013=False)
    assert m["gripper_fault"] is None and m["release_purges"] == []
    assert [b["ev"] for b in m["bans"]] == ["add"]
    sk = [(s["action"], s["ok"]) for s in m["skills"]]
    assert sk[:3] == [("load", True), ("refill", False), ("sort", True)]
    # 中止後不在同一 tick 接著分類（F002：分類 t0 = 補料 t1；F004：下一次 tick 先重拍）
    assert m["skills"][2]["t0"] > m["skills"][1]["t1"] + 0.5
    assert sum(f["cls"] == "blue" and f["where"] == "binA" for f in m["final"]) >= 1


@pytest.mark.slow
def test_t305b_regression_replay_170s():
    """迴歸案例（T305b λ_f = 20、seed 1、前 170 s）：F002/T305b 行為在 155.6／162.7 s 兩次 0 s「無候選」失敗 →
    163.2 s pick_failed。F004：藍色件（唯一 ψ 被排除）不再被選中、無取料失敗、無人員呼叫；
    被推移的紅色件與藍色件在相機中合併（偵測像素數 > 8000），排除因命中表面仍在而保持有效。
    固定 seg_fix=False：F006 前的相機（合併偵測＝F004 情境；F006 的分割見 test_f006）。"""
    from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

    c = ShiftFaultCell(scfg=ShiftConfig(seed=1, T_a=15.0, T_shift=170.0, seg_fix=False, contact_fix=False,
                                        deadlock_fix=False),
                       fcfg=FaultConfig(rate_h=20.0))
    try:
        m = c.run()
        assert not any(a["kind"] == "pick_fail" for a in m["alarms"])
        assert m["operator"] == [] and m["n_interventions"] == 0
        adds = [b for b in m["bans"] if b["ev"] == "add"]
        assert [b["cls"] for b in adds] == ["green", "red", "blue"] and all(b["n_pts"] >= 1 for b in adds)
        assert not any(b["ev"] in ("expire", "skip") for b in m["bans"])
        it = c._live[68][0]
        assert it.cls == "blue" and not it.done and it.fails == 0 and len(it.bad_psi) == 1
        bb: dict = {}
        c._dirty = True
        c.observe(bb)
        det = next(d for d in bb["dets"] if d.cls == "blue" and c._item(bb, d) is it)
        assert det.n_px > 8000  # 藍色件＋紅色件 #75 合併成一個偵測
        assert c._all_banned(det) and it.ban_since is not None
    finally:
        c.close()
