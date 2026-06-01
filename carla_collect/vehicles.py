"""静态/停放车辆：生成、预缓存、帧内投影"""

import random
import carla
import numpy as np
import math
from config import DETECT_RANGE, IMAGE_W, IMAGE_H
from .geometry import world_to_img, _find_rightmost_wp, _boundary_3d


def spawn_parked_vehicles(world, carla_map, bp_lib, actors,
                          num=20, inward_offset=1.0):
    """从最右侧车道的右侧边缘线向内偏移 inward_offset 米生成停放车辆"""
    all_wps = carla_map.generate_waypoints(8.0)
    random.shuffle(all_wps)

    spawned    = 0
    parked_ids = set()

    for wp in all_wps:
        if spawned >= num:
            break
        if wp.is_junction:
            continue

        rm_wp = _find_rightmost_wp(wp)
        right = rm_wp.transform.get_right_vector()
        loc   = rm_wp.transform.location

        edge_x = loc.x + right.x * (rm_wp.lane_width * 0.5)
        edge_y = loc.y + right.y * (rm_wp.lane_width * 0.5)

        park_loc = carla.Location(
            x=edge_x - right.x * inward_offset,
            y=edge_y - right.y * inward_offset,
            z=loc.z + 0.3
        )

        check_wp = carla_map.get_waypoint(
            park_loc,
            project_to_road=True,
            lane_type=carla.LaneType.Driving
        )
        if check_wp and park_loc.distance(check_wp.transform.location) < 2.0:
            continue

        park_tf = carla.Transform(park_loc, rm_wp.transform.rotation)

        bp = random.choice(bp_lib.filter('vehicle.*'))
        if any(k in bp.id for k in ['motorcycle', 'bicycle', 'micro']):
            continue

        v = world.try_spawn_actor(bp, park_tf)
        if v:
            v.set_simulate_physics(False)
            actors.append(v)
            parked_ids.add(v.id)
            spawned += 1

    print(f"[✓] 路边停放车辆: {spawned} 辆")
    return parked_ids


def precompute_static_vehicles(world, carla_map):
    """
    预缓存地图中所有静态停放车辆的包围盒。
    过滤：尺寸粗筛 → 行车道距离 > 2m → 道路网络附近 < 6m
 
    修复：手动将 BB 的 yaw 旋转应用到 8 个角点坐标上，
          替代 bb.get_world_vertices(carla.Transform()) 传入 identity 导致
          角点未旋转的问题。
    """
    MIN_DIST_FROM_DRIVE_LANE = 2.0
    MAX_DIST_FROM_ANY_LANE   = 6.0
 
    VEHICLE_LABEL_NAMES = ['Car', 'Truck', 'Bus', 'Motorcycle', 'Bicycle']
    all_bbs = []
    for name in VEHICLE_LABEL_NAMES:
        label = getattr(carla.CityObjectLabel, name, None)
        if label is None:
            continue
        try:
            all_bbs.extend(world.get_level_bbs(label))
        except Exception:
            pass
 
    if not all_bbs:
        print("[!] get_level_bbs 未找到车辆包围盒")
        return []
 
    static_cache = []
    rejected = {'size': 0, 'on_lane': 0, 'far_from_road': 0, 'aspect': 0}
 
    for bb in all_bbs:
        loc        = bb.location
        ex, ey, ez = bb.extent.x, bb.extent.y, bb.extent.z
 
        if not (0.5 <= ex <= 6.5 and 0.5 <= ey <= 6.5 and 0.3 <= ez <= 2.5):
            rejected['size'] += 1
            continue
        if max(ex, ey) / (min(ex, ey) + 1e-6) < 1.15:
            rejected['aspect'] += 1
            continue
 
        carla_loc = carla.Location(x=loc.x, y=loc.y, z=loc.z)
 
        wp_drive = carla_map.get_waypoint(
            carla_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp_drive is not None:
            if carla_loc.distance(wp_drive.transform.location) < MIN_DIST_FROM_DRIVE_LANE:
                rejected['on_lane'] += 1
                continue
 
        wp_any = carla_map.get_waypoint(
            carla_loc, project_to_road=True, lane_type=carla.LaneType.Any)
        if wp_any is None:
            rejected['far_from_road'] += 1
            continue
        if carla_loc.distance(wp_any.transform.location) > MAX_DIST_FROM_ANY_LANE:
            rejected['far_from_road'] += 1
            continue
 
        # ── 修复：手动计算旋转后的 8 个角点 ──────────────────────────────
        # 原来 bb.get_world_vertices(carla.Transform()) 传入 identity，
        # BB 自身的 yaw 没有被应用，导致角点方向全部默认朝 X 轴。
        # 现在手动将 bb.rotation.yaw 旋转到世界坐标系里。
        try:
            rotation_yaw = float(bb.rotation.yaw)
        except AttributeError:
            rotation_yaw = 0.0
 
        yaw_rad = math.radians(rotation_yaw)
        cos_y   = math.cos(yaw_rad)
        sin_y   = math.sin(yaw_rad)
        cx, cy, cz = loc.x, loc.y, loc.z
 
        corners = []
        for sx in [-ex, ex]:
            for sy in [-ey, ey]:
                for sz in [-ez, ez]:
                    # 绕 Z 轴旋转 yaw，再平移到世界坐标
                    wx = cx + cos_y * sx - sin_y * sy
                    wy = cy + sin_y * sx + cos_y * sy
                    wz = cz + sz
                    corners.append(carla.Location(x=wx, y=wy, z=wz))
 
        static_cache.append({
            'loc_xyz'     : np.array([cx, cy, cz], dtype=np.float32),
            'verts'       : corners,          # 旋转后的 8 个世界坐标角点
            'extent'      : (float(ex), float(ey), float(ez)),
            'rotation_yaw': rotation_yaw,
        })
 
    total = len(all_bbs)
    kept  = len(static_cache)
    print(f"[✓] 静态车辆过滤: 原始 {total} → 保留 {kept} "
          f"(尺寸 -{rejected['size']} 车道内 -{rejected['on_lane']} "
          f"离路 -{rejected['far_from_road']} 形状 -{rejected['aspect']})")
    return static_cache


def get_static_vehicle_bboxes(static_cache, ego, K, w2c, parked_vehicle_ids=None):
    """
    帧内调用：距离过滤 + 去重（跳过与动态 actor 重叠的包围盒）+ 投影。
 
    修复：所有 8 个顶点必须全部投影成功才计算框，
          任意一个顶点在相机背面则跳过该车，避免框跳动。
    """
    ego_loc = ego.get_transform().location
    ego_xyz = np.array([ego_loc.x, ego_loc.y, ego_loc.z], dtype=np.float32)
 
    try:
        dynamic_locs = np.array([
            [a.get_transform().location.x,
             a.get_transform().location.y,
             a.get_transform().location.z]
            for a in ego.get_world().get_actors().filter('vehicle.*')
            if a.id != ego.id
        ], dtype=np.float32)
    except Exception:
        dynamic_locs = np.zeros((0, 3), dtype=np.float32)
 
    static_boxes = []
    for item in static_cache:
        if np.linalg.norm(item['loc_xyz'] - ego_xyz) > DETECT_RANGE:
            continue
        if len(dynamic_locs) > 0:
            if np.linalg.norm(dynamic_locs - item['loc_xyz'], axis=1).min() < 1.5:
                continue
 
        # ── 修复：全量投影，有任意顶点在背面则跳过 ───────────────────────
        projs = [world_to_img(v, K, w2c) for v in item['verts']]
        if any(p is None for p in projs):
            continue
 
        xs = [p[0] for p in projs]
        ys = [p[1] for p in projs]
 
        x_min = max(0.0,               min(xs))
        y_min = max(0.0,               min(ys))
        x_max = min(float(IMAGE_W - 1), max(xs))
        y_max = min(float(IMAGE_H - 1), max(ys))
 
        if (x_max - x_min) > 5 and (y_max - y_min) > 5:
            static_boxes.append((x_min, y_min, x_max, y_max))
 
    return static_boxes


def get_static_vehicle_footprint_polys(static_cache, ego, K, w2c, parked_vehicle_ids=None):
    """
    完全保留筛选逻辑：帧内调用 + 距离过滤 + 动态车去重。
    核心修正：强制提取 8 个点中 Z 轴（高度）最小的 4 个底面点，彻底解决画到车尾、车顶的问题。
    """
    ego_loc = ego.get_transform().location
    ego_xyz = np.array([ego_loc.x, ego_loc.y, ego_loc.z], dtype=np.float32)

    try:
        dynamic_locs = np.array([
            [a.get_transform().location.x,
             a.get_transform().location.y,
             a.get_transform().location.z]
            for a in ego.get_world().get_actors().filter('vehicle.*')
            if (parked_vehicle_ids is None or a.id not in parked_vehicle_ids)
            and a.id != ego.id
        ], dtype=np.float32)
    except Exception:
        dynamic_locs = np.zeros((0, 3), dtype=np.float32)

    polys = []
    
    for item in static_cache:
        # 1. 距离与去重过滤
        if np.linalg.norm(item['loc_xyz'] - ego_xyz) > DETECT_RANGE:
            continue
        if len(dynamic_locs) > 0:
            if np.linalg.norm(dynamic_locs - item['loc_xyz'], axis=1).min() < 1.5:
                continue

        world_verts = item['verts']
        if len(world_verts) < 8:
            continue

        # 💡 2. 核心修正：从 8 个点中强制动态抓取最贴近地面的 4 个点
        # 根据每个顶点的 z 属性（高度）进行升序排序，前 4 个绝对是地面点
        sorted_by_z = sorted(world_verts, key=lambda v: v.z)
        ground_verts = sorted_by_z[:4]

        # 💡 3. 平面顺时针/逆时针极角重排，防止连线交叉成对角线
        # 计算 4 个地面点在 XY 平面上的几何中心
        cx = sum(v.x for v in ground_verts) / 4.0
        cy = sum(v.y for v in ground_verts) / 4.0
        
        # 按照与中心的夹角（极角）从大到小/从小到大排序，这样连起来必然是环绕的长方形
        import math
        ordered_verts = sorted(ground_verts, key=lambda v: math.atan2(v.y - cy, v.x - cx))

        # 4. 投影到相机/BEV 图像
        pts = []
        valid = True
        for v in ordered_verts:
            uv = world_to_img(v, K, w2c)
            if uv is None:
                valid = False  # 若有任意一点超出视野/在相机背面，丢弃该车
                break
            pts.append((int(uv[0]), int(uv[1])))

        if valid:
            polys.append(pts)

    return polys
def get_static_vehicle_obb_polys(static_cache, ego, K, w2c, parked_vehicle_ids=None, use_top=False):
    """帧内调用：距离过滤 + 去重 + OBB 四角投影，供 cv2.polylines 使用"""
    ego_loc = ego.get_transform().location
    ego_xyz = np.array([ego_loc.x, ego_loc.y, ego_loc.z], dtype=np.float32)

    try:
        dynamic_locs = np.array([
            [a.get_transform().location.x,
             a.get_transform().location.y,
             a.get_transform().location.z]
            for a in ego.get_world().get_actors().filter('vehicle.*')
            if a.id != ego.id
        ], dtype=np.float32)
    except Exception:
        dynamic_locs = np.zeros((0, 3), dtype=np.float32)

    polys = []
    for item in static_cache:
        if np.linalg.norm(item['loc_xyz'] - ego_xyz) > DETECT_RANGE:
            continue
        if len(dynamic_locs) > 0:
            if np.linalg.norm(dynamic_locs - item['loc_xyz'], axis=1).min() < 1.5:
                continue

        loc = item['loc_xyz']
        ex, ey, ez = item['extent']
        yaw_rad = math.radians(item['rotation_yaw'])
        cos_y   = math.cos(yaw_rad)
        sin_y   = math.sin(yaw_rad)
        z_world = float(loc[2]) + (ez if use_top else -ez)

        corners = [
            ( ex * cos_y - ey * sin_y,  ex * sin_y + ey * cos_y),
            ( ex * cos_y + ey * sin_y,  ex * sin_y - ey * cos_y),
            (-ex * cos_y + ey * sin_y, -ex * sin_y - ey * cos_y),
            (-ex * cos_y - ey * sin_y, -ex * sin_y + ey * cos_y),
        ]

        pts = []
        valid = True
        for dx, dy in corners:
            world_loc = carla.Location(
                x=float(loc[0]) + dx,
                y=float(loc[1]) + dy,
                z=z_world
            )
            uv = world_to_img(world_loc, K, w2c)
            if uv is None:
                valid = False
                break
            pts.append((int(uv[0]), int(uv[1])))

        if valid:
            polys.append(pts)

    return polys