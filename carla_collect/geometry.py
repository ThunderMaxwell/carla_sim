"""
相机内参、世界→像素投影、2D BBox、共享 Waypoint 工具。
被 path / lane / crosswalk / vehicles / debug 等模块共同导入。
"""

import carla
import numpy as np

from config import IMAGE_W, IMAGE_H, DETECT_RANGE


def build_K(w, h, fov):
    focal = w / (2.0 * np.tan(fov * np.pi / 360.0))
    K = np.eye(3)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = w / 2.0
    K[1, 2] = h / 2.0
    return K


def world_to_img(loc, K, w2c):
    """世界坐标 → 像素坐标，返回 (u, v, depth)，深度<=0 返回 None"""
    p  = np.array([loc.x, loc.y, loc.z, 1.0])
    pc = w2c @ p
    pc = np.array([pc[1], -pc[2], pc[0]])
    if pc[2] <= 0:
        return None
    uv = K @ pc
    return np.array([uv[0] / uv[2], uv[1] / uv[2], pc[2]])


def get_2d_bbox(npc, ego, camera, K, w2c):
    """投影 NPC 的 8 个顶点，求 2D 外接矩形，返回 (x_min,y_min,x_max,y_max) 或 None"""
    dist = npc.get_transform().location.distance(ego.get_transform().location)
    if dist > DETECT_RANGE:
        return None

    cam_fwd = camera.get_transform().get_forward_vector()
    ray = npc.get_transform().location - camera.get_transform().location
    if cam_fwd.dot(ray) <= 0:
        return None

    verts = npc.bounding_box.get_world_vertices(npc.get_transform())

    xs, ys = [], []
    for v in verts:
        uv = world_to_img(v, K, w2c)
        if uv is None:
            continue
        xs.append(uv[0])
        ys.append(uv[1])

    if not xs:
        return None

    x_min = max(0.0,              min(xs))
    y_min = max(0.0,              min(ys))
    x_max = min(float(IMAGE_W - 1), max(xs))
    y_max = min(float(IMAGE_H - 1), max(ys))

    if (x_max - x_min) < 2 or (y_max - y_min) < 2:
        return None

    return (x_min, y_min, x_max, y_max)


def _boundary_3d(wp, side, offset=0.0):
    """计算 waypoint 的左/右边界 3D 坐标，支持向外扩展 offset 米"""
    loc   = wp.transform.location
    right = wp.transform.get_right_vector()
    hw    = wp.lane_width * 0.5
    sign  = -1.0 if side == 'left' else 1.0
    return carla.Location(
        x=loc.x + sign * right.x * (hw + offset),
        y=loc.y + sign * right.y * (hw + offset),
        z=loc.z + 0.1)


def _find_rightmost_wp(wp):
    """从给定 wp 向右遍历，返回最右侧可行驶/路肩车道，限制在同一 road_id 内"""
    cur     = wp
    visited = {cur.lane_id}
    road_id = cur.road_id
    while True:
        nxt = cur.get_right_lane()
        if nxt is None:
            break
        if nxt.road_id != road_id:
            break
        if nxt.lane_type == carla.LaneType.Sidewalk:
            break
        if nxt.lane_type not in [
                carla.LaneType.Driving,
                carla.LaneType.Parking,
                carla.LaneType.Shoulder]:
            break
        if nxt.lane_id in visited:
            break
        visited.add(nxt.lane_id)
        cur = nxt
    return cur


def _bezier_curve(P0, P1, P2, P3, n=25):
    ts    = np.linspace(0.0, 1.0, n)
    curve = []
    for t in ts:
        pt = (
            (1 - t) ** 3 * P0 +
            3 * (1 - t) ** 2 * t * P1 +
            3 * (1 - t) * t ** 2 * P2 +
            t ** 3 * P3
        )
        curve.append(pt)
    return curve

def get_vehicle_footprint_poly(actor, K, w2c, use_top=False):
    """
    动态 actor 四角投影。
    use_top=True 时投影车顶面（BEV 用），视差更小；
    use_top=False 时投影底面（前视用）。
    """
    try:
        tf  = actor.get_transform()
        bb  = actor.bounding_box
        ext = bb.extent

        z_local = ext.z if use_top else -ext.z

        corners_local = [
            carla.Location(x= ext.x, y= ext.y, z=z_local),
            carla.Location(x= ext.x, y=-ext.y, z=z_local),
            carla.Location(x=-ext.x, y=-ext.y, z=z_local),
            carla.Location(x=-ext.x, y= ext.y, z=z_local),
        ]

        pts = []
        for c in corners_local:
            world_loc = tf.transform(c)
            uv = world_to_img(world_loc, K, w2c)
            if uv is None:
                return None
            pts.append((int(uv[0]), int(uv[1])))

        return pts
    except Exception:
        return None


def get_static_vehicle_footprint_poly(item, K, w2c, use_top=False):
    """
    静态地图车辆四角投影。
    use_top=True 时投影车顶面（BEV 用）。
    """
    try:
        loc      = item['loc_xyz']
        ex, ey, ez = item['extent']
        yaw_rad  = math.radians(item['rotation_yaw'])
        cos_y    = math.cos(yaw_rad)
        sin_y    = math.sin(yaw_rad)
        z_world  = float(loc[2]) + (ez if use_top else -ez)

        corners = [
            ( ex * cos_y - ey * sin_y,  ex * sin_y + ey * cos_y),
            ( ex * cos_y + ey * sin_y,  ex * sin_y - ey * cos_y),
            (-ex * cos_y + ey * sin_y, -ex * sin_y - ey * cos_y),
            (-ex * cos_y - ey * sin_y, -ex * sin_y + ey * cos_y),
        ]

        pts = []
        for dx, dy in corners:
            world_loc = carla.Location(
                x=float(loc[0]) + dx,
                y=float(loc[1]) + dy,
                z=z_world
            )
            uv = world_to_img(world_loc, K, w2c)
            if uv is None:
                return None
            pts.append((int(uv[0]), int(uv[1])))

        return pts
    except Exception:
        return None