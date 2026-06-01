"""车道线检测、路肩全局提取、绘制"""

import math
import carla
import numpy as np
import cv2

from config import (LANE_STEP, LANE_COUNT, LANE_BACK_COUNT,
                    IMAGE_W, IMAGE_H, LANE_DRAW_COLORS)
from .geometry import world_to_img, _boundary_3d, _find_rightmost_wp, _bezier_curve
from .crosswalk import get_crosswalk_lines


def _sample_lane_boundary(start_wp, side, K, w2c):
    """
    从 start_wp 出发，先向后采 LANE_BACK_COUNT 个点（补近端），
    再向前采 LANE_COUNT 个点，投影到图像。
    返回: [(u, v, in_canvas), ...]
    """
    waypoints = []

    prev_wps = []
    cur = start_wp
    for _ in range(LANE_BACK_COUNT):
        prevs = cur.previous(LANE_STEP)
        if not prevs:
            break
        cur = prevs[0]
        prev_wps.append(cur)
    waypoints.extend(reversed(prev_wps))

    waypoints.append(start_wp)
    cur = start_wp
    for _ in range(LANE_COUNT):
        nexts = cur.next(LANE_STEP)
        if not nexts:
            break
        cur = nexts[0]
        waypoints.append(cur)

    pts = []
    for wp in waypoints:
        loc3d = _boundary_3d(wp, side)
        uv    = world_to_img(loc3d, K, w2c)
        if uv is None:
            continue
        u, v = float(uv[0]), float(uv[1])
        in_canvas = (0 <= u < IMAGE_W) and (0 <= v < IMAGE_H)
        pts.append((u, v, in_canvas))

    return pts


def _smooth_junction_road_edge(entry_wp, exit_wp, K, w2c, offset=0.0):
    """在图像坐标系下生成路口弯角贝塞尔曲线点"""
    entry_right = _find_rightmost_wp(entry_wp)
    exit_right  = _find_rightmost_wp(exit_wp)

    P0_loc = _boundary_3d(entry_right, 'right', offset=offset)
    P3_loc = _boundary_3d(exit_right,  'right', offset=offset)

    P0 = np.array([P0_loc.x, P0_loc.y], dtype=np.float32)
    P3 = np.array([P3_loc.x, P3_loc.y], dtype=np.float32)

    # T0v = entry_wp.transform.get_forward_vector()
    # T1v = exit_wp.transform.get_forward_vector()
    T0v = entry_right.transform.get_forward_vector()
    T1v = exit_right.transform.get_forward_vector()

    T0 = np.array([T0v.x, T0v.y], dtype=np.float32)
    T1 = np.array([T1v.x, T1v.y], dtype=np.float32)

    T0 /= (np.linalg.norm(T0) + 1e-6)
    T1 /= (np.linalg.norm(T1) + 1e-6)

    d          = np.linalg.norm(P3 - P0)
    dot        = np.clip(np.dot(T0, T1), -1.0, 1.0)
    angle      = np.arccos(dot)
    ctrl_scale = np.interp(angle, [0.0, np.pi / 2], [0.8, 0.55])

    P1 = P0 + T0 * d * ctrl_scale
    P2 = P3 - T1 * d * ctrl_scale

    curve_xy = _bezier_curve(P0, P1, P2, P3, n=30)

    pts = []
    for xy in curve_xy:
        loc = carla.Location(x=float(xy[0]), y=float(xy[1]), z=P0_loc.z)
        uv  = world_to_img(loc, K, w2c)
        if uv is None:
            continue
        u, v = float(uv[0]), float(uv[1])
        pts.append((u, v, (0 <= u < IMAGE_W) and (0 <= v < IMAGE_H)))

    return pts


def _get_global_road_edges(ego_wp, K, w2c, offset=0.0):
    """
    提取全局全量的路肩边缘，并根据自车当前的局部视场进行截断和路口平滑。
    返回: [{'label': str, 'points': [(u, v, in_canvas), ...]}, ...]
    """
    def _edge_uv(wp):
        rm_wp = _find_rightmost_wp(wp)
        loc   = _boundary_3d(rm_wp, 'right', offset=offset)
        return world_to_img(loc, K, w2c)

    lanes = []

    # ── 1. 自车局部路肩（非路口时） ────────────────────────────────────────────
    if not ego_wp.is_junction:
        back_wps = []
        cur = ego_wp
        for _ in range(LANE_BACK_COUNT):
            prevs = cur.previous(LANE_STEP)
            if not prevs or prevs[0].is_junction:
                break
            cur = prevs[0]
            back_wps.append(cur)

        fwd_wps = [ego_wp]
        cur = ego_wp
        for _ in range(LANE_COUNT):
            nexts = cur.next(LANE_STEP)
            if not nexts or nexts[0].is_junction:
                break
            cur = nexts[0]
            fwd_wps.append(cur)

        pts = [_edge_uv(wp) for wp in list(reversed(back_wps)) + fwd_wps]
        pts = [p for p in pts if p is not None]
        if pts:
            lanes.append({'label': 'road_edge_right', 'points': pts})

    # ── 2. 搜寻邻近的所有路口 ──────────────────────────────────────────────────
    junctions = {}
    if ego_wp.is_junction:
        j = ego_wp.get_junction()
        junctions[j.id] = j
    else:
        cur = ego_wp
        for _ in range(50):
            nexts = cur.next(LANE_STEP)
            if not nexts:
                break
            if nexts[0].is_junction:
                j = nexts[0].get_junction()
                junctions[j.id] = j
                break
            cur = nexts[0]

        cur = ego_wp
        for _ in range(LANE_BACK_COUNT + 10):
            prevs = cur.previous(LANE_STEP)
            if not prevs:
                break
            if prevs[0].is_junction:
                j = prevs[0].get_junction()
                junctions[j.id] = j
                break
            cur = prevs[0]

    if not junctions:
        return lanes

    # ── 3. 路口拓扑处理（包含图像版的丁字路口处理） ──────────────────────────────
    for junction in junctions.values():
        pairs          = junction.get_waypoints(carla.LaneType.Driving)
        outgoing_roads = {}
        corners        = {}
        processed_entries = set()

        for junc_start, junc_end in pairs:
            prevs = junc_start.previous(LANE_STEP)
            nexts = junc_end.next(LANE_STEP)
            if not prevs or not nexts:
                continue
            wp_in  = prevs[0]
            wp_out = nexts[0]
            if wp_in.is_junction or wp_out.is_junction:
                continue

            rm_in  = _find_rightmost_wp(wp_in)
            rm_out = _find_rightmost_wp(wp_out)

            right_vec = rm_in.transform.get_right_vector()
            fwd_vec   = rm_in.transform.get_forward_vector()
            dir_vec   = rm_out.transform.location - rm_in.transform.location
            dir_len   = math.hypot(dir_vec.x, dir_vec.y)
            if dir_len < 1e-6:
                continue

            is_forward = (dir_vec.x * fwd_vec.x + dir_vec.y * fwd_vec.y) > 0
            right_norm = (dir_vec.x * right_vec.x + dir_vec.y * right_vec.y) / dir_len

            # ← 只收集直行（right_norm > -0.3）和右转出口，跳过明显左转
            if is_forward and right_norm > -0.3:
                if _is_outgoing_edge_on_right(rm_in, rm_out, offset=offset):
                    outgoing_roads[rm_out.road_id] = rm_out

            # 情况 A：标准右转弯角
            if is_forward and right_norm > 0.3:
                key = (rm_in.road_id, rm_out.road_id)
                if key not in corners:
                    corners[key] = (rm_in, rm_out)

            # 情况 B：丁字路口直行
            elif is_forward and abs(right_norm) <= 0.3:
                in_id = (rm_in.road_id, rm_in.lane_id)
                if in_id not in processed_entries:
                    processed_entries.add(in_id)

                    is_crossroad = False
                    for check_start, check_end in pairs:
                        c_prevs = check_start.previous(LANE_STEP)
                        c_nexts = check_end.next(LANE_STEP)
                        if c_prevs and c_nexts:
                            c_in, c_out = c_prevs[0], c_nexts[0]
                            if c_in.road_id == wp_in.road_id:
                                c_dir = c_out.transform.location - c_in.transform.location
                                c_len = math.hypot(c_dir.x, c_dir.y)
                                if c_len > 1e-6:
                                    c_right_norm = (c_dir.x * right_vec.x + c_dir.y * right_vec.y) / c_len
                                    if c_right_norm > 0.4:
                                        is_crossroad = True
                                        break

                    if is_crossroad:
                        continue

                    straight_pts = _get_straight_junction_edge(
                        wp_in, K, w2c, max_dist=70.0, step=LANE_STEP, offset=offset
                    )
                    if straight_pts:
                        lanes.append({'label': 'road_edge_right', 'points': straight_pts})

        # 弯角贝塞尔
        for rm_in, rm_out in corners.values():
            pts = _smooth_junction_road_edge(rm_in, rm_out, K, w2c, offset=offset)
            if pts:
                lanes.append({'label': 'road_edge_right', 'points': pts})

        # 出口延伸（只有直行和右转出口才会到这里）
        for rm_out in outgoing_roads.values():
            pts = [_edge_uv(rm_out)]
            cur = rm_out
            for _ in range(LANE_COUNT):
                nexts = cur.next(LANE_STEP)
                if not nexts or nexts[0].is_junction:
                    break
                cur = nexts[0]
                pts.append(_edge_uv(cur))
            pts = [p for p in pts if p is not None]
            if pts:
                lanes.append({'label': 'road_edge_right', 'points': pts})

    return lanes


def get_lane_lines(ego, carla_map, K, w2c, crosswalks_precomp=None):
    """
    获取当前帧的车道线列表。
    返回: [{'label': str, 'points': [(u,v,in_canvas), ...]}, ...]
    """
    ego_loc = ego.get_transform().location
    ego_wp  = carla_map.get_waypoint(
        ego_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    if ego_wp is None:
        return []

    lanes = []

    global_edges = _get_global_road_edges(ego_wp, K, w2c, offset=0.0)
    for edge in global_edges:
        edge['label'] = 'road_edge_right'
        lanes.append(edge)

    if crosswalks_precomp:
        lanes.extend(get_crosswalk_lines(crosswalks_precomp, ego, K, w2c))

    return lanes


# ──────────────────────────────────────────────────────────────────────────────
# 世界坐标系版本（供 ROS2 road_structure 话题使用，不依赖相机 K / w2c）
# ──────────────────────────────────────────────────────────────────────────────

def _smooth_junction_road_edge_world(entry_wp, exit_wp, offset=0.0):
    """同 _smooth_junction_road_edge，但直接返回世界坐标 [(x, y), ...]"""
    entry_right = _find_rightmost_wp(entry_wp)
    exit_right  = _find_rightmost_wp(exit_wp)

    P0_loc = _boundary_3d(entry_right, 'right', offset=offset)
    P3_loc = _boundary_3d(exit_right,  'right', offset=offset)

    P0 = np.array([P0_loc.x, P0_loc.y], dtype=np.float32)
    P3 = np.array([P3_loc.x, P3_loc.y], dtype=np.float32)

    T0v = entry_right.transform.get_forward_vector()
    T1v = exit_right.transform.get_forward_vector()
    T0  = np.array([T0v.x, T0v.y], dtype=np.float32)
    T1  = np.array([T1v.x, T1v.y], dtype=np.float32)
    T0 /= (np.linalg.norm(T0) + 1e-6)
    T1 /= (np.linalg.norm(T1) + 1e-6)

    d          = np.linalg.norm(P3 - P0)
    dot        = np.clip(np.dot(T0, T1), -1.0, 1.0)
    angle      = np.arccos(dot)
    ctrl_scale = np.interp(angle, [0.0, np.pi / 2], [0.8, 0.55])

    P1 = P0 + T0 * d * ctrl_scale
    P2 = P3 - T1 * d * ctrl_scale

    curve_xy = _bezier_curve(P0, P1, P2, P3, n=30)
    return [(float(xy[0]), float(xy[1])) for xy in curve_xy]


def _get_global_road_edges_world(ego_wp, offset=0.0):
    """
    同 _get_global_road_edges，但返回世界坐标，不需要相机参数。
    返回: [{'label': str, 'points': [(x, y), ...]}, ...]
    """
    def _edge_xy(wp):
        rm_wp = _find_rightmost_wp(wp)
        loc   = _boundary_3d(rm_wp, 'right', offset=offset)
        return (loc.x, loc.y)

    lanes = []

    # ── 1. 自车局部路肩 ────────────────────────────────────────────────────────
    if not ego_wp.is_junction:
        back_wps = []
        cur = ego_wp
        for _ in range(LANE_BACK_COUNT):
            prevs = cur.previous(LANE_STEP)
            if not prevs or prevs[0].is_junction:
                break
            cur = prevs[0]
            back_wps.append(cur)

        fwd_wps = [ego_wp]
        cur = ego_wp
        for _ in range(LANE_COUNT):
            nexts = cur.next(LANE_STEP)
            if not nexts or nexts[0].is_junction:
                break
            cur = nexts[0]
            fwd_wps.append(cur)

        pts = [_edge_xy(wp) for wp in list(reversed(back_wps)) + fwd_wps]
        if pts:
            lanes.append({'label': 'road_edge_right', 'points': pts})

    # ── 2. 检测邻近路口 ────────────────────────────────────────────────────────
    junctions = {}
    if ego_wp.is_junction:
        j = ego_wp.get_junction()
        junctions[j.id] = j
    else:
        cur = ego_wp
        for _ in range(50):
            nexts = cur.next(LANE_STEP)
            if not nexts:
                break
            if nexts[0].is_junction:
                j = nexts[0].get_junction()
                junctions[j.id] = j
                break
            cur = nexts[0]
        cur = ego_wp
        for _ in range(LANE_BACK_COUNT + 10):
            prevs = cur.previous(LANE_STEP)
            if not prevs:
                break
            if prevs[0].is_junction:
                j = prevs[0].get_junction()
                junctions[j.id] = j
                break
            cur = prevs[0]

    if not junctions:
        return lanes

    # ── 3. 路口拓扑 → 贝塞尔弯角 + 出口延伸 ──────────────────────────────────
    for junction in junctions.values():
        pairs          = junction.get_waypoints(carla.LaneType.Driving)
        outgoing_roads = {}
        corners        = {}
        processed_entries = set()

        for junc_start, junc_end in pairs:
            prevs = junc_start.previous(LANE_STEP)
            nexts = junc_end.next(LANE_STEP)
            if not prevs or not nexts:
                continue
            wp_in  = prevs[0]
            wp_out = nexts[0]
            if wp_in.is_junction or wp_out.is_junction:
                continue

            rm_in  = _find_rightmost_wp(wp_in)
            rm_out = _find_rightmost_wp(wp_out)

            right_vec = rm_in.transform.get_right_vector()
            fwd_vec   = rm_in.transform.get_forward_vector()
            dir_vec   = rm_out.transform.location - rm_in.transform.location
            dir_len   = math.hypot(dir_vec.x, dir_vec.y)
            if dir_len < 1e-6:
                continue

            is_forward = (dir_vec.x * fwd_vec.x + dir_vec.y * fwd_vec.y) > 0
            right_norm = (dir_vec.x * right_vec.x + dir_vec.y * right_vec.y) / dir_len

            if is_forward and right_norm > -0.3:
                if _is_outgoing_edge_on_right(rm_in, rm_out, offset=offset):
                    outgoing_roads[rm_out.road_id] = rm_out

            if is_forward and right_norm > 0.3:
                key = (rm_in.road_id, rm_out.road_id)
                if key not in corners:
                    corners[key] = (rm_in, rm_out)

            elif is_forward and abs(right_norm) <= 0.3:
                in_id = (rm_in.road_id, rm_in.lane_id)
                if in_id not in processed_entries:
                    processed_entries.add(in_id)

                    is_crossroad = False
                    for check_start, check_end in pairs:
                        c_prevs = check_start.previous(LANE_STEP)
                        c_nexts = check_end.next(LANE_STEP)
                        if c_prevs and c_nexts:
                            c_in, c_out = c_prevs[0], c_nexts[0]
                            if c_in.road_id == wp_in.road_id:
                                c_dir = c_out.transform.location - c_in.transform.location
                                c_len = math.hypot(c_dir.x, c_dir.y)
                                if c_len > 1e-6:
                                    c_right_norm = (c_dir.x * right_vec.x +
                                                    c_dir.y * right_vec.y) / c_len
                                    if c_right_norm > 0.4:
                                        is_crossroad = True
                                        break

                    if is_crossroad:
                        continue

                    # ← 调用世界坐标版本
                    straight_pts = _get_straight_junction_edge_world(
                        wp_in, max_dist=70.0, step=LANE_STEP, offset=offset
                    )
                    if straight_pts:
                        lanes.append({'label': 'road_edge_right', 'points': straight_pts})

        # ← 以下三块必须在 for junction 循环内（注意缩进）
        for rm_in, rm_out in corners.values():
            pts = _smooth_junction_road_edge_world(rm_in, rm_out, offset=offset)
            if pts:
                lanes.append({'label': 'road_edge_right', 'points': pts})

        for rm_out in outgoing_roads.values():
            pts = [_edge_xy(rm_out)]   # ← 用 _edge_xy，不是 _edge_uv
            cur = rm_out
            for _ in range(LANE_COUNT):
                nexts = cur.next(LANE_STEP)
                if not nexts or nexts[0].is_junction:
                    break
                cur = nexts[0]
                pts.append(_edge_xy(cur))
            if pts:
                lanes.append({'label': 'road_edge_right', 'points': pts})

    return lanes


def get_lane_lines_world(ego, carla_map, crosswalks_precomp=None):
    """
    获取当前帧车道线，返回世界坐标（供 ROS2 road_structure 话题使用）。
    返回: [{'label': str, 'points': [(x, y), ...]}, ...]
    坐标系：CARLA 世界坐标（左手系，X=前, Y=右, Z=上）
    """
    from config import DETECT_RANGE
    ego_loc = ego.get_transform().location
    ego_wp  = carla_map.get_waypoint(
        ego_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    if ego_wp is None:
        return []

    lanes = _get_global_road_edges_world(ego_wp, offset=0.0)

    if crosswalks_precomp:
        for cw in crosswalks_precomp:
            if cw['center'].distance(ego_loc) > DETECT_RANGE:
                continue
            corners_arr = [np.array([c.x, c.y, c.z]) for c in cw['corners']]
            dists       = [math.hypot(c.x - ego_loc.x, c.y - ego_loc.y)
                           for c in cw['corners']]
            idx      = sorted(range(4), key=lambda i: dists[i])
            near_mid = (corners_arr[idx[0]] + corners_arr[idx[1]]) / 2.0
            far_mid  = (corners_arr[idx[2]] + corners_arr[idx[3]]) / 2.0
            pts = [
                (float(near_mid[0] + t * (far_mid[0] - near_mid[0])),
                 float(near_mid[1] + t * (far_mid[1] - near_mid[1])))
                for t in np.linspace(0, 1, 8)
            ]
            lanes.append({'label': 'crosswalk_path', 'points': pts})

    return lanes


def draw_lanes(img, lanes):
    """在图像上绘制车道线，只绘制 in_canvas=True 的点"""
    label_to_color = {
        'ego_left'          : LANE_DRAW_COLORS[0],
        'ego_right'         : LANE_DRAW_COLORS[1],
        'road_edge_right'   : LANE_DRAW_COLORS[2],
        'road_edge_right_1m': (255, 0, 255),
        'crosswalk_path'    : (0, 255, 128),
    }
    for lane in lanes:
        pts   = lane['points']
        color = label_to_color.get(lane['label'], (200, 200, 200))

        prev = None
        for (u, v, ic) in pts:
            if not ic:
                prev = None
                continue
            cur = (int(u), int(v))
            if prev is not None:
                cv2.line(img, prev, cur, color, 2, cv2.LINE_AA)
            cv2.circle(img, cur, 3, color, -1)
            prev = cur
# def _get_straight_junction_edge(entry_wp, K, w2c, max_dist=35.0, step=1.0, offset=0.0):
#     """
#     图像版：丁字路口直行时前向采右侧路肩，返回 [(u, v, in_canvas), ...]
#     """
#     pts        = []
#     cur        = entry_wp
#     dist_accum = 0.0
#     seen_wps   = set()

#     while dist_accum < max_dist:
#         uid = (cur.road_id, cur.lane_id, round(cur.s, 1))
#         if uid in seen_wps:
#             break
#         seen_wps.add(uid)

#         rm_wp = _find_rightmost_wp(cur)
#         loc3d = _boundary_3d(rm_wp, 'right', offset=offset)
#         uv    = world_to_img(loc3d, K, w2c)
#         if uv is not None:
#             u, v = float(uv[0]), float(uv[1])
#             pts.append((u, v, (0 <= u < IMAGE_W) and (0 <= v < IMAGE_H)))

#         nexts = cur.next(step)
#         if not nexts:
#             break
#         if len(nexts) > 1:
#             fwd_vec = cur.transform.get_forward_vector()
#             cur = max(nexts, key=lambda w: (
#                 w.transform.get_forward_vector().x * fwd_vec.x +
#                 w.transform.get_forward_vector().y * fwd_vec.y
#             ))
#         else:
#             cur = nexts[0]
#         dist_accum += step

#     return pts


# def _get_straight_junction_edge_world(entry_wp, max_dist=35.0, step=1.0, offset=0.0):
#     """
#     世界坐标版：丁字路口直行时前向采右侧路肩，返回 [(x, y), ...]
#     """
#     pts        = []
#     cur        = entry_wp
#     dist_accum = 0.0
#     seen_wps   = set()

#     while dist_accum < max_dist:
#         uid = (cur.road_id, cur.lane_id, round(cur.s, 1))
#         if uid in seen_wps:
#             break
#         seen_wps.add(uid)

#         rm_wp = _find_rightmost_wp(cur)
#         loc3d = _boundary_3d(rm_wp, 'right', offset=offset)
#         pts.append((loc3d.x, loc3d.y))

#         nexts = cur.next(step)
#         if not nexts:
#             break
#         if len(nexts) > 1:
#             fwd_vec = cur.transform.get_forward_vector()
#             cur = max(nexts, key=lambda w: (
#                 w.transform.get_forward_vector().x * fwd_vec.x +
#                 w.transform.get_forward_vector().y * fwd_vec.y
#             ))
#         else:
#             cur = nexts[0]
#         dist_accum += step

#     return pts
def _get_straight_junction_edge(entry_wp, K, w2c, max_dist=35.0, step=1.0, offset=0.0):
    """
    图像版：丁字路口直行路肩。
    路口前后各采一段直道路肩，中间用贝塞尔连接。
    """
    pts        = []
    cur        = entry_wp
    dist_accum = 0.0
    seen_wps   = set()

    while dist_accum < max_dist:
        uid = (cur.road_id, cur.lane_id, round(cur.s, 1))
        if uid in seen_wps:
            break
        seen_wps.add(uid)

        nexts = cur.next(step)
        if not nexts:
            break

        # ── 即将进入路口 ──────────────────────────────────────────
        if nexts[0].is_junction:
            junc_entry_wp = cur
            fwd_vec  = entry_wp.transform.get_forward_vector()

            # 进入路口时选最直的路径
            junc_cur = max(nexts, key=lambda w: (
                w.transform.get_forward_vector().x * fwd_vec.x +
                w.transform.get_forward_vector().y * fwd_vec.y
            ))

            # 穿越路口找直行出口
            junc_seen = set()
            exit_wp   = None
            for _ in range(80):
                juid = (junc_cur.road_id, junc_cur.lane_id, round(junc_cur.s, 1))
                if juid in junc_seen:
                    break
                junc_seen.add(juid)
                jnexts = junc_cur.next(step)
                if not jnexts:
                    break

                if not jnexts[0].is_junction:
                    # 出口必须和入口方向一致，排除对向车道和横向道路
                    valid_exits = []
                    for jn in jnexts:
                        if jn.is_junction:
                            continue
                        jn_fwd = jn.transform.get_forward_vector()
                        dot    = jn_fwd.x * fwd_vec.x + jn_fwd.y * fwd_vec.y
                        if dot > 0.3:
                            valid_exits.append((dot, jn))

                    if valid_exits:
                        valid_exits.sort(key=lambda x: x[0], reverse=True)
                        exit_wp = valid_exits[0][1]
                    else:
                        exit_wp = None
                    break

                junc_cur = max(jnexts, key=lambda w: (
                    w.transform.get_forward_vector().x * fwd_vec.x +
                    w.transform.get_forward_vector().y * fwd_vec.y
                ))

            if exit_wp is None:
                break

            # 入口和出口之间用贝塞尔补线
            bezier_pts = _smooth_junction_road_edge(
                junc_entry_wp, exit_wp, K, w2c, offset=offset
            )
            pts.extend(bezier_pts)

            cur = exit_wp
            dist_accum += step
            continue

        # ── 正常路段：采右侧路肩点 ────────────────────────────────
        if not cur.is_junction:
            rm_wp = _find_rightmost_wp(cur)
            loc3d = _boundary_3d(rm_wp, 'right', offset=offset)
            uv    = world_to_img(loc3d, K, w2c)
            if uv is not None:
                u, v = float(uv[0]), float(uv[1])
                pts.append((u, v, (0 <= u < IMAGE_W) and (0 <= v < IMAGE_H)))

        if len(nexts) > 1:
            fwd_vec = entry_wp.transform.get_forward_vector()
            cur = max(nexts, key=lambda w: (
                w.transform.get_forward_vector().x * fwd_vec.x +
                w.transform.get_forward_vector().y * fwd_vec.y
            ))
        else:
            cur = nexts[0]

        dist_accum += step

    return pts


def _get_straight_junction_edge_world(entry_wp, max_dist=35.0, step=1.0, offset=0.0):
    """
    世界坐标版：丁字路口直行路肩。
    路口前后各采一段直道路肩，中间用贝塞尔连接。
    """
    pts        = []
    cur        = entry_wp
    dist_accum = 0.0
    seen_wps   = set()

    while dist_accum < max_dist:
        uid = (cur.road_id, cur.lane_id, round(cur.s, 1))
        if uid in seen_wps:
            break
        seen_wps.add(uid)

        nexts = cur.next(step)
        if not nexts:
            break

        # ── 即将进入路口 ──────────────────────────────────────────
        if nexts[0].is_junction:
            junc_entry_wp = cur
            fwd_vec  = entry_wp.transform.get_forward_vector()

            junc_cur = max(nexts, key=lambda w: (
                w.transform.get_forward_vector().x * fwd_vec.x +
                w.transform.get_forward_vector().y * fwd_vec.y
            ))

            junc_seen = set()
            exit_wp   = None
            for _ in range(80):
                juid = (junc_cur.road_id, junc_cur.lane_id, round(junc_cur.s, 1))
                if juid in junc_seen:
                    break
                junc_seen.add(juid)
                jnexts = junc_cur.next(step)
                if not jnexts:
                    break

                if not jnexts[0].is_junction:
                    valid_exits = []
                    for jn in jnexts:
                        if jn.is_junction:
                            continue
                        jn_fwd = jn.transform.get_forward_vector()
                        dot    = jn_fwd.x * fwd_vec.x + jn_fwd.y * fwd_vec.y
                        if dot > 0.3:
                            valid_exits.append((dot, jn))

                    if valid_exits:
                        valid_exits.sort(key=lambda x: x[0], reverse=True)
                        exit_wp = valid_exits[0][1]
                    else:
                        exit_wp = None
                    break

                junc_cur = max(jnexts, key=lambda w: (
                    w.transform.get_forward_vector().x * fwd_vec.x +
                    w.transform.get_forward_vector().y * fwd_vec.y
                ))

            if exit_wp is None:
                break

            # 入口和出口之间用贝塞尔补线
            bezier_pts = _smooth_junction_road_edge_world(
                junc_entry_wp, exit_wp, offset=offset
            )
            pts.extend(bezier_pts)

            cur = exit_wp
            dist_accum += step
            continue

        # ── 正常路段：采点 ────────────────────────────────────────
        if not cur.is_junction:
            rm_wp = _find_rightmost_wp(cur)
            loc3d = _boundary_3d(rm_wp, 'right', offset=offset)
            pts.append((loc3d.x, loc3d.y))

        if len(nexts) > 1:
            fwd_vec = entry_wp.transform.get_forward_vector()
            cur = max(nexts, key=lambda w: (
                w.transform.get_forward_vector().x * fwd_vec.x +
                w.transform.get_forward_vector().y * fwd_vec.y
            ))
        else:
            cur = nexts[0]

        dist_accum += step

    return pts
def _is_outgoing_edge_on_right(rm_in, rm_out, offset=0.0):
    """
    检查 rm_out 的右侧路肩点是否在 rm_in 前进方向的右半空间。
    避免把对向车道的路肩误认为本侧出口路肩。
    """
    right_vec = rm_in.transform.get_right_vector()
    base_loc  = rm_in.transform.location

    edge_loc  = _boundary_3d(rm_out, 'right', offset=offset)
    dx = edge_loc.x - base_loc.x
    dy = edge_loc.y - base_loc.y

    # 出口路肩点必须在入口的右半空间
    return (dx * right_vec.x + dy * right_vec.y) > 0.0