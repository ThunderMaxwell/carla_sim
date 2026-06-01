"""路径生成与路径跟踪"""

import carla
import math
import numpy as np
import random
from config import LANE_STEP
from .geometry import _find_rightmost_wp, _boundary_3d
import cv2

def build_road_edge_path(start_wp, carla_map,
                         num_points=400, step=1.0, right_offset=0.6,
                         global_waypoints=None):
    """
    生成右侧路缘路径点列表（carla.Location）。

    Parameters
    ----------
    global_waypoints : list[carla.Waypoint] | None
        若传入，则直接沿该序列采边界点，忽略 num_points / 自动探索逻辑。
        适合已有 GlobalRoutePlanner 或手动标注路径的场景。
        若为 None，则使用自动前向探索（随机路口方向）。
    """

    # ── 模式 A：外部给定全局路径点 ────────────────────────────────────
    if global_waypoints is not None:
        path_locs = []
        for wp in global_waypoints:
            rm_wp      = _find_rightmost_wp(wp)
            offset_loc = _boundary_3d(rm_wp, 'right', offset=right_offset)
            path_locs.append(offset_loc)
        print(f"[路径] 外部路径点模式，共 {len(path_locs)} 个路径点")
        return path_locs

    # ── 模式 B：自动前向探索（原逻辑 + 随机路口）─────────────────────
    path_locs   = []
    cur         = start_wp
    stuck_count = 0
    last_xy     = None

    while len(path_locs) < num_points:
        nexts = cur.next(step)

        if not nexts:
            snap_wp = carla_map.get_waypoint(
                cur.transform.location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving
            )
            if snap_wp is None:
                print(f"[路径] snap 失败，终止，共 {len(path_locs)} 点")
                break
            snap_nexts = snap_wp.next(step)
            if not snap_nexts:
                print(f"[路径] snap 后仍无 next，终止，共 {len(path_locs)} 点")
                break
            cur = snap_nexts[0]
            continue

        cur_xy = (round(cur.transform.location.x, 1),
                  round(cur.transform.location.y, 1))
        if cur_xy == last_xy:
            stuck_count += 1
            if stuck_count > 5:
                snap_wp = carla_map.get_waypoint(
                    cur.transform.location,
                    project_to_road=True,
                    lane_type=carla.LaneType.Driving
                )
                if snap_wp:
                    nexts_snap = snap_wp.next(step * 2)
                    if nexts_snap:
                        cur = nexts_snap[0]
                stuck_count = 0
                last_xy     = None
                continue
        else:
            stuck_count = 0
        last_xy = cur_xy

        if nexts[0].is_junction:
            # 补入口边界点
            rm_cur    = _find_rightmost_wp(cur)
            entry_pt  = _boundary_3d(rm_cur, 'right', offset=right_offset)
            path_locs.append(entry_pt)

            junc_path = _find_junction_path(cur, step=step)   # ← 随机方向
            if junc_path:
                exit_wps = junc_path[-1].next(step)
                if exit_wps:
                    exit_wp         = exit_wps[0]
                    smooth_junc_pts = _get_junction_edge_path_world(
                        cur, exit_wp, offset=right_offset, n=40)
                    path_locs.extend(smooth_junc_pts)
                    cur = _find_rightmost_wp(exit_wp)
                    continue
            cur = nexts[0]
            continue

        rm_wp      = _find_rightmost_wp(cur)
        offset_loc = _boundary_3d(rm_wp, 'right', offset=right_offset)
        path_locs.append(offset_loc)
        cur = nexts[0]

    print(f"[路径] 生成 {len(path_locs)} 个路径点（目标 {num_points}）")
    return path_locs


def _normalize_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def edge_path_tracker(ego, path, path_idx, v_target=2.0, lookahead=2.5):
    """速度层路径跟踪（保留备用；主循环当前使用 set_transform 方式）"""
    if path_idx >= len(path):
        ego.set_target_velocity(carla.Vector3D(0, 0, 0))
        return path_idx

    ego_tf  = ego.get_transform()
    ego_loc = ego_tf.location
    ego_yaw = math.radians(ego_tf.rotation.yaw)

    for i in range(path_idx, len(path)):
        d = ego_loc.distance(path[i][0])
        if d >= lookahead:
            path_idx = i
            break

    target_loc, target_yaw = path[path_idx]

    dx = target_loc.x - ego_loc.x
    dy = target_loc.y - ego_loc.y

    ey      = -math.sin(ego_yaw) * dx + math.cos(ego_yaw) * dy
    yaw_err = _normalize_angle(target_yaw - ego_yaw)

    vx_b = v_target
    yr   = float(np.clip(2.0 * yaw_err + 0.8 * ey, -1.5, 1.5))
    vx_w = math.cos(ego_yaw) * vx_b
    vy_w = math.sin(ego_yaw) * vx_b

    ego.set_target_velocity(carla.Vector3D(x=vx_w, y=vy_w, z=0.0))
    ego.set_target_angular_velocity(carla.Vector3D(x=0.0, y=0.0, z=math.degrees(-yr)))

    return path_idx


def _find_right_turn_path(entry_wp):
    """在路口所有出口中找最靠右（最右转）的那条，返回路口内全部 waypoints"""
    candidates  = entry_wp.next(LANE_STEP)
    junc_starts = [wp for wp in candidates if wp.is_junction]
    if not junc_starts:
        return []

    if len(junc_starts) == 1:
        best = junc_starts[0]
    else:
        right_vec = entry_wp.transform.get_right_vector()
        fwd_vec   = entry_wp.transform.get_forward_vector()
        entry_loc = entry_wp.transform.location

        def right_score(wp):
            dx = wp.transform.location.x - entry_loc.x
            dy = wp.transform.location.y - entry_loc.y
            if dx * fwd_vec.x + dy * fwd_vec.y < 0:
                return -9999.0
            return dx * right_vec.x + dy * right_vec.y

        best = max(junc_starts, key=right_score)

    path = []
    cur  = best
    seen = set()
    for _ in range(60):
        uid = (cur.road_id, cur.lane_id, round(cur.s, 0))
        if uid in seen:
            break
        seen.add(uid)
        path.append(cur)
        nexts = cur.next(LANE_STEP)
        if not nexts or not nexts[0].is_junction:
            break
        cur = nexts[0]

    return path
def _find_junction_path(entry_wp, step=1.0):
    candidates  = entry_wp.next(step)
    junc_starts = [wp for wp in candidates if wp.is_junction]
    if not junc_starts:
        return []

    if len(junc_starts) == 1:
        best = junc_starts[0]
    else:
        fwd_vec   = entry_wp.transform.get_forward_vector()
        right_vec = entry_wp.transform.get_right_vector()
        entry_loc = entry_wp.transform.location

        def score(wp):
            dx = wp.transform.location.x - entry_loc.x
            dy = wp.transform.location.y - entry_loc.y
            norm  = math.hypot(dx, dy) + 1e-6
            fwd_s   = (dx * fwd_vec.x   + dy * fwd_vec.y)   / norm
            right_s = (dx * right_vec.x + dy * right_vec.y) / norm
            return fwd_s, right_s

        scored = [(wp, *score(wp)) for wp in junc_starts]
        scored = [(wp, f, r) for wp, f, r in scored if f > 0]
        if not scored:
            scored = [(wp, *score(wp)) for wp in junc_starts]

        scored.sort(key=lambda x: x[2])

        n = len(scored)
        if n == 1:
            best = scored[0][0]
        elif n == 2:
            # 只有两个出口：各50%
            direction = random.choice(['left', 'right'])
            best = scored[0][0] if direction == 'left' else scored[-1][0]
        else:
            # 三个出口：直行权重低，左右权重高，增加路网覆盖
            direction = random.choices(
                ['straight', 'left', 'right'],
                weights=[0.2, 0.4, 0.4]
            )[0]
            if direction == 'straight':
                best = min(scored, key=lambda x: abs(x[2]))[0]
            elif direction == 'left':
                best = scored[0][0]
            else:
                best = scored[-1][0]

    path = []
    cur  = best
    seen = set()
    for _ in range(60):
        uid = (cur.road_id, cur.lane_id, round(cur.s, 0))
        if uid in seen:
            break
        seen.add(uid)
        path.append(cur)
        nexts = cur.next(step)
        if not nexts or not nexts[0].is_junction:
            break
        cur = nexts[0]

    return path

def _get_junction_edge_path_world(entry_wp, exit_wp, offset=0.0, n=35):
    """世界坐标系下生成连接入/出口路边缘的贝塞尔曲线路径点列表"""
    entry_right = _find_rightmost_wp(entry_wp)
    exit_right  = _find_rightmost_wp(exit_wp)

    P0_loc = _boundary_3d(entry_right, 'right', offset=offset)
    P3_loc = _boundary_3d(exit_right,  'right', offset=offset)

    P0 = np.array([P0_loc.x, P0_loc.y, P0_loc.z], dtype=np.float32)
    P3 = np.array([P3_loc.x, P3_loc.y, P3_loc.z], dtype=np.float32)

    T0v = entry_right.transform.get_forward_vector()
    T1v = exit_right.transform.get_forward_vector()

    T0 = np.array([T0v.x, T0v.y, T0v.z], dtype=np.float32)
    T1 = np.array([T1v.x, T1v.y, T1v.z], dtype=np.float32)

    T0 /= (np.linalg.norm(T0[:2]) + 1e-6)
    T1 /= (np.linalg.norm(T1[:2]) + 1e-6)

    d          = np.linalg.norm(P3[:2] - P0[:2])
    dot        = np.clip(np.dot(T0[:2], T1[:2]), -1.0, 1.0)
    angle      = np.arccos(dot)
    ctrl_scale = np.interp(angle, [0.0, np.pi / 2], [0.8, 0.55])

    P1 = P0 + T0 * d * ctrl_scale
    P2 = P3 - T1 * d * ctrl_scale

    ts    = np.linspace(0.0, 1.0, n)
    curve = []
    for t in ts:
        pt = (
            (1 - t) ** 3 * P0 +
            3 * (1 - t) ** 2 * t * P1 +
            3 * (1 - t) * t ** 2 * P2 +
            t ** 3 * P3
        )
        curve.append(carla.Location(x=float(pt[0]), y=float(pt[1]), z=float(pt[2])))
    return curve

def extend_road_edge_path(path_locs, current_idx, carla_map,
                           extend_threshold=50, num_points=300,
                           step=1.0, right_offset=0.6):
    """
    当剩余路径点不足 extend_threshold 时，从最后一个点续生成新路径段。
    直接在原列表末尾 extend，返回清理后的新 current_idx。
    """
    remaining = len(path_locs) - current_idx
    if remaining > extend_threshold:
        return path_locs, current_idx   # 还够用，不续

    # 从最后一个路径点反查 waypoint
    last_loc = path_locs[-1]
    start_wp = carla_map.get_waypoint(
        last_loc,
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )
    if start_wp is None:
        print("[续路] 无法从末端路径点反查 waypoint，跳过续路")
        return path_locs, current_idx

    new_pts = build_road_edge_path(
        start_wp, carla_map,
        num_points=num_points,
        step=step,
        right_offset=right_offset
    )

    if not new_pts:
        print("[续路] 新路径段为空，跳过")
        return path_locs, current_idx

    # 拼接：保留当前点之后的部分 + 新段，丢弃已走过的
    path_locs = path_locs[current_idx:] + new_pts
    new_idx   = 0
    print(f"[续路] 已续路，新路径共 {len(path_locs)} 点")
    return path_locs, new_idx
# PathManager 类（去掉 random_respawn_prob）
class PathManager:
    """
    全局路径管理器，支持局部避障路径注入。

    用法：
        pm = PathManager(carla_map, right_offset=-1.4)
        pm.init(start_wp)
        pm.inject_local(local_locs)        # 规划模块注入局部路径
        target_loc, idx = pm.update(ego_tf)  # 每帧调用
    """

    def __init__(self, carla_map, right_offset=-1.4,
                 step=1.0, num_points=300, extend_threshold=50):
        self._carla_map        = carla_map
        self._right_offset     = right_offset
        self._step             = step
        self._num_points       = num_points
        self._extend_threshold = extend_threshold

        self._global_locs  = []
        self._global_idx   = 0

        self._local_locs          = []
        self._local_idx           = 0
        self._local_active        = False
        self._local_done_callback = None

    def init(self, start_wp):
        self._global_locs = build_road_edge_path(
            start_wp, self._carla_map,
            num_points   = self._num_points,
            step         = self._step,
            right_offset = self._right_offset,
        )
        self._global_idx   = 0
        self._local_active = False
        print(f"[PathManager] 初始化完成，共 {len(self._global_locs)} 点")

    def inject_local(self, local_locs, done_callback=None):
        """注入局部避障路径，立即切换跟踪，走完后自动切回全局"""
        if not local_locs:
            return
        self._local_locs          = list(local_locs)
        self._local_idx           = 0
        self._local_active        = True
        self._local_done_callback = done_callback
        print(f"[PathManager] 注入局部路径 {len(local_locs)} 点")

    def cancel_local(self):
        """强制取消局部路径，立即切回全局"""
        self._local_active = False
        self._local_locs   = []
        print("[PathManager] 局部路径已取消")

    @property
    def is_local_active(self):
        return self._local_active

    def update(self, ego_tf):
        """
        每帧调用，返回 (target_loc, global_idx)
        """
        ego_loc = ego_tf.location
        ego_yaw = math.radians(ego_tf.rotation.yaw)

        # 优先跟局部路径
        if self._local_active and self._local_locs:
            target_loc, self._local_idx = _advance_idx(
                self._local_locs, self._local_idx, ego_loc, ego_yaw
            )
            if self._local_idx >= len(self._local_locs) - 1:
                self._local_active = False
                self._local_locs   = []
                print("[PathManager] 局部路径走完，切回全局")
                if self._local_done_callback:
                    self._local_done_callback()
            
            # 修复 Bug：即使在局部路径中，也要同步更新全局路径的索引，防止 /robotserver/route_info 冻结
            _, self._global_idx = _advance_idx(
                self._global_locs, self._global_idx, ego_loc, ego_yaw
            )
            return target_loc, self._global_idx

        # 续路检测
        self._global_locs, self._global_idx = extend_road_edge_path(
            self._global_locs, self._global_idx, self._carla_map,
            extend_threshold = self._extend_threshold,
            num_points       = self._num_points,
            step             = self._step,
            right_offset     = self._right_offset,
        )

        # 跟全局路径
        target_loc, self._global_idx = _advance_idx(
            self._global_locs, self._global_idx, ego_loc, ego_yaw
        )
        return target_loc, self._global_idx

    @property
    def global_locs(self):
        return self._global_locs

    @property
    def global_idx(self):
        return self._global_idx

    @property
    def remaining_locs(self):
        return self._global_locs[self._global_idx:self._global_idx + 50]


def _advance_idx(locs, idx, ego_loc, ego_yaw):
    """推进路径索引，跳过已在身后或太近的点"""
    for _ in range(len(locs)):
        if idx >= len(locs) - 1:
            break
        target = locs[idx]
        dx  = target.x - ego_loc.x
        dy  = target.y - ego_loc.y
        d   = math.hypot(dx, dy)
        dot = dx * math.cos(ego_yaw) + dy * math.sin(ego_yaw)
        if dot <= 0 or d < 4.0:
            idx += 1
        else:
            break
    idx = min(idx, len(locs) - 1)
    return locs[idx], idx