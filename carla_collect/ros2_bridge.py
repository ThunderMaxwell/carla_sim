"""
ROS2 实时感知话题发布模块 —— 纯 WebSocket 实现

话题:
  /perception/road_structure         10Hz  map  perception_msgs/msg/RoadStructure
  /perception/dynamic_objects        10Hz  map  perception_msgs/msg/DynamicObjects
  /perception/static_objects         10Hz  map  perception_msgs/msg/StaticObjects
  /robotserver/route_info             1Hz  map  geometry_msgs/msg/PoseArray
  /localization/global_localization  10Hz  map  geometry_msgs/msg/Pose
  /visualization/bev_image           10Hz  -    sensor_msgs/msg/Image

依赖: pip install websocket-client
ROS侧: ros2 launch rosbridge_server rosbridge_websocket_launch.xml
"""

import base64
import json
import logging
import math
import threading
import time
import uuid

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_MODE = 'offline'
try:
    import websocket as _websocket
    _MODE = 'websocket'
    logger.info("[ROS2Bridge] 模式: websocket")
except ImportError:
    logger.warning("[ROS2Bridge] 未找到 websocket-client，离线模式\n  pip install websocket-client")

# ── 枚举常量（对齐 msg 定义）────────────────────────────────────────────────

# DynamicObject.object_class
CLASS_UNKNOWN          = 0
CLASS_HUMAN            = 1
CLASS_VEHICLE          = 2
CLASS_CYCLIST          = 3
CLASS_ANIMAL           = 4
CLASS_OTHER_ROBOT      = 5
CLASS_DYNAMIC_OBSTACLE = 6

# DynamicObject.motion_state
MOTION_UNKNOWN = 0
MOTION_STATIC  = 1
MOTION_MOVING  = 2
MOTION_STOPPED = 3

# DynamicObject.source
SOURCE_CAMERA = 2

# StaticObject.class_id
STATIC_CLASS_CROSSWALK = 1
STATIC_CLASS_VEHICLE   = 3

# StaticObject.traversability
TRAVERSABLE     = 0
NOT_TRAVERSABLE = 1

# coordinate
COORDINATE_WORLD = 1

# VectorLine.map_class
MAPCLASS_DIVIDER      = 0
MAPCLASS_BOUNDARY     = 1
MAPCLASS_PED_CROSSING = 2

_LABEL_TO_MAPCLASS = {
    'road_edge_right'   : MAPCLASS_BOUNDARY,
    'road_edge_right_1m': MAPCLASS_BOUNDARY,
    'crosswalk_path'    : MAPCLASS_PED_CROSSING,
}

_ROUTE_PUB_INTERVAL = 10   # 约 1Hz（主循环 10Hz）
_ROUTE_MAX_POSES    = 50


# ─────────────────────────────────────────────────────────────────────────────
# 底层 WebSocket 封装
# ─────────────────────────────────────────────────────────────────────────────

class _RosbridgeWS:
    def __init__(self, host='localhost', port=9090, connect_timeout=8.0):
        self._url       = f'ws://{host}:{port}'
        self._send_lock = threading.Lock() 
        self._ws        = None
        self._connected = False
        self._callbacks = {}   # topic -> callback
        self._ws = _websocket.WebSocket()
        
        # 启动接收线程
        
        try:
            self._ws.connect(self._url, timeout=connect_timeout)
            self._ws.settimeout(None) 
            self._connected = True
            logger.info(f"[RosbridgeWS] 已连接到 {self._url}")
        except Exception as e:
            logger.error(f"[RosbridgeWS] 连接失败: {e}")
            self._ws = None
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._recv_thread.start()
        logger.info("[RosbridgeWS] 接收线程已启动")
    def is_connected(self):
        return self._connected and self._ws is not None

    def send(self, payload: dict):
        if not self.is_connected():
            return
        with self._send_lock:           # ← 改名
            try:
                self._ws.send(json.dumps(payload))
            except Exception as e:
                logger.warning(f"[RosbridgeWS] send 失败: {e}")
                self._connected = False

    def advertise(self, topic: str, msg_type: str):
        self.send({
            'op'   : 'advertise',
            'id'   : f'adv:{topic}:{uuid.uuid4().hex[:8]}',
            'topic': topic,
            'type' : msg_type,
        })
        time.sleep(0.3)
        logger.info(f"[RosbridgeWS] advertised {topic} ({msg_type})")

    def publish(self, topic: str, msg: dict):
        self.send({'op': 'publish', 'topic': topic, 'msg': msg})

    def close(self):
        self._connected = False
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
    def subscribe(self, topic: str, msg_type: str, callback):
        """订阅话题，消息到达时调用 callback(msg_dict)"""
        self._callbacks[topic] = callback
        self.send({
            'op'   : 'subscribe',
            'topic': topic,
            'type' : msg_type,
        })
        logger.info(f"[RosbridgeWS] subscribed {topic} ({msg_type})")

    def _recv_loop(self):
        while self._connected:
            try:
                raw = self._ws.recv()
                if not raw:
                    continue
                data = json.loads(raw)
                if data.get('op') == 'publish':
                    topic = data.get('topic', '')
                    cb    = self._callbacks.get(topic)
                    if cb:
                        cb(data.get('msg', {}))
            except _websocket.WebSocketTimeoutException:
                # 超时不是错误，继续等
                continue
            except Exception as e:
                if self._connected:
                    logger.warning(f"[RosbridgeWS] recv 异常: {e}")
                break
        logger.info("[RosbridgeWS] 接收线程退出")

# ─────────────────────────────────────────────────────────────────────────────
# 公共接口
# ─────────────────────────────────────────────────────────────────────────────

class PerceptionBridge:

    def __init__(self,
                 node_name: str = 'carla_perception_bridge',
                 rosbridge_host: str = 'localhost',
                 rosbridge_port: int = 9090,
                 local_path_callback=None):
        self._active       = False
        self._frame_count  = 0
        self._error_counts = {
            'road': 0, 'dynamic': 0, 'static': 0,
            'route': 0, 'localization': 0, 'bev': 0,
        }
        self._prev_positions = {}   # actor_id -> (x, y, z, ts_ms)
        
        self._prev_ts_ms     = 0
        self._ws = None
        self._local_path_callback = local_path_callback  # 收到局部路径时调用
        if _MODE != 'websocket':
            logger.warning("[ROS2Bridge] 离线模式，所有 publish() 为空操作")
            return

        ws = _RosbridgeWS(rosbridge_host, rosbridge_port)
        if not ws.is_connected():
            logger.error("[ROS2Bridge] 无法连接 rosbridge，保持离线模式")
            return

        self._ws = ws

        ws.advertise('/perception/road_structure',
                     'perception_msgs/msg/RoadStructure')
        ws.advertise('/perception/dynamic_objects',
                     'perception_msgs/msg/DynamicObjects')
        ws.advertise('/perception/static_objects',
                     'perception_msgs/msg/StaticObjects')
        ws.advertise('/robotserver/route_info',
                     'geometry_msgs/msg/PoseArray')
        ws.advertise('/localization/global_localization',
                     'geometry_msgs/msg/Pose')
        ws.advertise('/visualization/bev_image',
                     'sensor_msgs/msg/Image')
        if local_path_callback is not None:
            ws.subscribe('/planning/local_path', 'nav_msgs/msg/Path',
                         self._on_local_path)
            logger.info("[ROS2Bridge] 已订阅 /planning/local_path")

        self._active = True
        logger.info("[ROS2Bridge] 初始化完成，开始发布")
        

    # ── 每帧调用入口 ──────────────────────────────────────────────────────────

    def publish(self,
                frame_idx,
                ts_ms,
                world,
                ego,
                parked_vehicle_ids,
                static_vehicle_cache,
                crosswalks_precomp,
                lanes_world,
                bev_img=None,
                remaining_locs=None,
                ego_path_idx=0):
        if not self._active:
            return

        for key, fn in [
            ('road',         lambda: self._pub_road(ts_ms, lanes_world)),
            ('dynamic',      lambda: self._pub_dynamic(ts_ms, world, ego, parked_vehicle_ids)),
            ('static',       lambda: self._pub_static(ts_ms, ego,
                                                       static_vehicle_cache,
                                                       crosswalks_precomp,
                                                       parked_vehicle_ids)),
            ('localization', lambda: self._pub_localization(ts_ms, ego)),
        ]:
            try:
                fn()
            except Exception as e:
                self._error_counts[key] += 1
                logger.error(f"[ROS2Bridge][frame {frame_idx}] {key} 发布失败: {e}",
                             exc_info=True)

        if self._frame_count % _ROUTE_PUB_INTERVAL == 0:
            try:
                self._pub_route(ts_ms, remaining_locs)
            except Exception as e:
                self._error_counts['route'] += 1
                logger.error(f"[ROS2Bridge][frame {frame_idx}] route 发布失败: {e}")

        try:
            self._pub_bev(ts_ms, bev_img)
        except Exception as e:
            self._error_counts['bev'] += 1
            logger.error(f"[ROS2Bridge][frame {frame_idx}] bev 发布失败: {e}")

        self._frame_count += 1
        if self._frame_count % 100 == 0:
            logger.info(f"[ROS2Bridge] 已发布 {self._frame_count} 帧 | 错误 {self._error_counts}")

        if self._frame_count % 100 == 0:
            current_ids = {a.id for a in world.get_actors()}
            stale = [k for k in self._prev_positions if k not in current_ids]
            for k in stale:
                del self._prev_positions[k]

    def destroy(self):
        if not self._active:
            return
        logger.info(f"[ROS2Bridge] 关闭 | 总帧={self._frame_count} | "
                    f"总错误={sum(self._error_counts.values())}")
        if self._ws:
            self._ws.close()
        self._active = False

    # ─────────────────────────────────────────────────────────────────────────
    # /perception/road_structure
    # ─────────────────────────────────────────────────────────────────────────

    def _pub_road(self, ts_ms, lanes_world):
        vlines = []
        for i, lane in enumerate(lanes_world):
            pts = lane.get('points', [])
            if not pts:
                continue
            vlines.append({
                'id'             : i,
                'map_class'      : _LABEL_TO_MAPCLASS.get(lane.get('label', ''),
                                                           MAPCLASS_BOUNDARY),
                'score'          : 1.0,
                'polyline_points': [{'x': float(x), 'y': float(y)} for x, y in pts],
            })

        self._ws.publish('/perception/road_structure', {
            'header'              : _header('map', ts_ms),
            'observe_timestamp_ms': ts_ms,
            'sensor_timestamps'   : [],
            'coordinate'          : COORDINATE_WORLD,
            'vector_lines'        : vlines,
            'topo_graph'          : {'nodes': [], 'edges': []},
        })

    # ─────────────────────────────────────────────────────────────────────────
    # /perception/dynamic_objects
    # ─────────────────────────────────────────────────────────────────────────

    def _pub_dynamic(self, ts_ms, world, ego, parked_ids):
        objs   = []
        ego_id = ego.id
        n_fail = 0

        for actor in world.get_actors().filter('vehicle.*'):
            if actor.id == ego_id or actor.id in parked_ids:
                continue
            d = _actor_to_dynamic(actor, CLASS_VEHICLE, ts_ms, self._prev_positions)
            if d:
                objs.append(d)
            else:
                n_fail += 1

        for actor in world.get_actors().filter('walker.pedestrian.*'):
            d = _actor_to_dynamic(actor, CLASS_HUMAN, ts_ms, self._prev_positions)
            if d:
                objs.append(d)
            else:
                n_fail += 1

        if n_fail:
            logger.warning(f"[ROS2Bridge] dynamic: {n_fail} actor 转换失败")

        logger.debug(f"[ROS2Bridge] dynamic_objects 发布 {len(objs)} 个目标")

        self._ws.publish('/perception/dynamic_objects', {
            'header'           : _header('map', ts_ms),
            'observe_timestamp': ts_ms,
            'dynamic_objects'  : objs,
        })



    # ─────────────────────────────────────────────────────────────────────────
    # /perception/static_objects
    # ─────────────────────────────────────────────────────────────────────────

    def _pub_static(self, ts_ms, ego, static_cache, crosswalks_precomp, parked_ids):
        from config import DETECT_RANGE
        ego_loc = ego.get_transform().location
        objs    = []
        obj_id  = 0

        # ── 地图级静态车辆（precompute_static_vehicles 缓存）────────────────
        for item in static_cache:
            loc = item['loc_xyz']
            if math.hypot(float(loc[0]) - ego_loc.x,
                          float(loc[1]) - ego_loc.y) > DETECT_RANGE:
                continue
            ex, ey, ez = item['extent']
            yaw_rad    = math.radians(item.get('rotation_yaw', 0.0))
            objs.append({
                'id'           : obj_id,
                'class_id'     : STATIC_CLASS_VEHICLE,
                'confidence'   : 1.0,
                'coordinate'   : COORDINATE_WORLD,
                'position'     : {'x': float(loc[0]), 'y': float(loc[1]), 'z': float(loc[2])},
                'orientation'  : yaw_rad,
                'scale'        : {'x': ex * 2, 'y': ey * 2, 'z': ez * 2},
                'polygon'      : _bbox_polygon(float(loc[0]), float(loc[1]),
                                               ex, ey, yaw_rad),
                'traversability': NOT_TRAVERSABLE,
            })
            obj_id += 1

        # ── 运行时 spawn 的停放车辆 ───────────────────────────────────────────
        for actor in ego.get_world().get_actors().filter('vehicle.*'):
            if actor.id not in parked_ids:
                continue
            try:
                tf = actor.get_transform()
                if math.hypot(tf.location.x - ego_loc.x,
                              tf.location.y - ego_loc.y) > DETECT_RANGE:
                    continue
                bb  = actor.bounding_box
                yaw = math.radians(tf.rotation.yaw)
                objs.append({
                    'id'           : obj_id,
                    'class_id'     : STATIC_CLASS_VEHICLE,
                    'confidence'   : 1.0,
                    'coordinate'   : COORDINATE_WORLD,
                    'position'     : {'x': tf.location.x,
                                      'y': tf.location.y,
                                      'z': tf.location.z},
                    'orientation'  : yaw,
                    'scale'        : {'x': bb.extent.x * 2,
                                      'y': bb.extent.y * 2,
                                      'z': bb.extent.z * 2},
                    'polygon'      : _bbox_polygon(tf.location.x, tf.location.y,
                                                   bb.extent.x, bb.extent.y, yaw),
                    'traversability': NOT_TRAVERSABLE,
                })
                obj_id += 1
            except Exception as e:
                logger.debug(f"parked actor {actor.id} 转换失败: {e}")

        # ── 斑马线 ────────────────────────────────────────────────────────────
        for i, cw in enumerate(crosswalks_precomp):
            if cw['center'].distance(ego_loc) > DETECT_RANGE:
                continue
            c = cw['center']
            objs.append({
                'id'           : obj_id,
                'class_id'     : STATIC_CLASS_CROSSWALK,
                'confidence'   : 1.0,
                'coordinate'   : COORDINATE_WORLD,
                'position'     : {'x': c.x, 'y': c.y, 'z': c.z},
                'orientation'  : 0.0,
                'scale'        : {'x': 0.0, 'y': 0.0, 'z': 0.0},
                'polygon'      : [{'x': float(v.x), 'y': float(v.y)}
                                  for v in cw['corners']],
                'traversability': TRAVERSABLE,
            })
            obj_id += 1

        logger.debug(f"[ROS2Bridge] static_objects 发布 {len(objs)} 个目标")

        self._ws.publish('/perception/static_objects', {
            'header'              : _header('map', ts_ms),
            'observe_timestamp_ms': ts_ms,
            'sensor_timestamps'   : [],
            'static_objects'      : objs,
        })

    # ─────────────────────────────────────────────────────────────────────────
    # /robotserver/route_info  (约 1Hz)
    # ─────────────────────────────────────────────────────────────────────────

    def _pub_route(self, ts_ms, remaining_locs):
        if not remaining_locs:
            return
        poses = []
        for loc in remaining_locs[:_ROUTE_MAX_POSES]:
            poses.append({
                'position'   : {'x': float(loc.x), 'y': float(loc.y), 'z': float(loc.z)},
                'orientation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0},
            })
        self._ws.publish('/robotserver/route_info', {
            'header': _header('map', ts_ms),
            'poses' : poses,
        })

    # ─────────────────────────────────────────────────────────────────────────
    # /localization/global_localization
    # ─────────────────────────────────────────────────────────────────────────

    def _pub_localization(self, ts_ms, ego):
        tf  = ego.get_transform()
        loc = tf.location
        rot = tf.rotation

        yaw_rad   = math.radians(rot.yaw)
        pitch_rad = math.radians(rot.pitch)
        roll_rad  = math.radians(rot.roll)

        cy, sy = math.cos(yaw_rad   * 0.5), math.sin(yaw_rad   * 0.5)
        cp, sp = math.cos(pitch_rad * 0.5), math.sin(pitch_rad * 0.5)
        cr, sr = math.cos(roll_rad  * 0.5), math.sin(roll_rad  * 0.5)

        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy

        self._ws.publish('/localization/global_localization', {
            'position'   : {'x': float(loc.x), 'y': float(loc.y), 'z': float(loc.z)},
            'orientation': {'x': float(qx), 'y': float(qy),
                            'z': float(qz), 'w': float(qw)},
        })

    # ─────────────────────────────────────────────────────────────────────────
    # /visualization/bev_image
    # ─────────────────────────────────────────────────────────────────────────

    def _pub_bev(self, ts_ms, bev_img):
        if bev_img is None:
            return

        pub_img  = bev_img.copy()   # 不污染显示窗口原图
        h, w     = pub_img.shape[:2]
        rgb      = cv2.cvtColor(pub_img, cv2.COLOR_BGR2RGB)
        data_b64 = base64.b64encode(rgb.tobytes()).decode('utf-8')

        self._ws.publish('/visualization/bev_image', {
            'header'      : _header('', ts_ms),
            'height'      : h,
            'width'       : w,
            'encoding'    : 'rgb8',
            'is_bigendian': 0,
            'step'        : w * 3,
            'data'        : data_b64,
        })
    def _on_local_path(self, msg: dict):
        """
        收到 nav_msgs/Path 消息，解析成 carla.Location 列表，
        调用外部注入的 callback。
        """
        try:
            poses = msg.get('poses', [])
            if not poses:
                return

            import carla
            locs = []
            for pose_stamped in poses:
                pos = pose_stamped.get('pose', {}).get('position', {})
                locs.append(carla.Location(
                    x = float(pos.get('x', 0.0)),
                    y = float(pos.get('y', 0.0)),
                    z = float(pos.get('z', 0.0)),
                ))

            if locs and self._local_path_callback:
                logger.info(f"[ROS2Bridge] 收到局部路径 {len(locs)} 点，注入 PathManager")
                self._local_path_callback(locs)

        except Exception as e:
            logger.error(f"[ROS2Bridge] 局部路径解析失败: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def _header(frame_id: str, ts_ms: int) -> dict:
    return {
        'stamp'   : {'sec'    : int(ts_ms // 1000),
                     'nanosec': int((ts_ms % 1000) * 1_000_000)},
        'frame_id': frame_id,
    }


def _actor_to_dynamic(actor, object_class: int, ts_ms: int, prev_positions: dict):
    try:
        tf  = actor.get_transform()
        vel = actor.get_velocity()
        bb  = actor.bounding_box
        loc = tf.location
        rot = tf.rotation

        carla_speed = math.hypot(vel.x, vel.y)
        aid = actor.id

        if carla_speed < 0.05 and aid in prev_positions:
            px, py, pz, pts = prev_positions[aid]
            dt = (ts_ms - pts) / 1000.0
            if dt > 0.001:
                vel_x = (loc.x - px) / dt
                vel_y = (loc.y - py) / dt
                vel_z = (loc.z - pz) / dt
            else:
                vel_x, vel_y, vel_z = vel.x, vel.y, vel.z
        else:
            vel_x, vel_y, vel_z = vel.x, vel.y, vel.z

        prev_positions[aid] = (loc.x, loc.y, loc.z, ts_ms)

        speed  = math.hypot(vel_x, vel_y)
        motion = MOTION_MOVING if speed > 0.3 else MOTION_STATIC

        yaw_rad   = math.radians(rot.yaw)
        pitch_rad = math.radians(rot.pitch)
        roll_rad  = math.radians(rot.roll)

        cy, sy = math.cos(yaw_rad   * 0.5), math.sin(yaw_rad   * 0.5)
        cp, sp = math.cos(pitch_rad * 0.5), math.sin(pitch_rad * 0.5)
        cr, sr = math.cos(roll_rad  * 0.5), math.sin(roll_rad  * 0.5)

        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy

        return {
            'header'           : _header('map', ts_ms),
            'observe_timestamp': ts_ms,
            'track_id'         : int(actor.id),
            'track_lifetime'   : 0.0,
            'object_class'     : object_class,
            'motion_state'     : motion,
            'confidence'       : 1.0,
            'pose': {
                'position'   : {'x': float(loc.x), 'y': float(loc.y), 'z': float(loc.z)},
                'orientation': {'x': float(qx), 'y': float(qy),
                                'z': float(qz), 'w': float(qw)},
            },
            'size': {
                'x': float(bb.extent.x * 2),
                'y': float(bb.extent.y * 2),
                'z': float(bb.extent.z * 2),
            },
            'velocity': {
                'linear' : {'x': float(vel_x), 'y': float(vel_y), 'z': float(vel_z)},
                'angular': {'x': 0.0, 'y': 0.0, 'z': 0.0},
            },
            'source'         : SOURCE_CAMERA,
            'is_on_ground'   : True,
            'ground_distance': 0.0,
        }
    except Exception as e:
        logger.debug(f"actor {actor.id} 转换失败: {e}")
        return None


def _bbox_polygon(cx, cy, half_l, half_w, yaw_rad):
    """生成包围盒底面四角的 Vec2 列表"""
    cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
    return [
        {'x': cx + dx * cos_y - dy * sin_y,
         'y': cy + dx * sin_y + dy * cos_y}
        for dx, dy in [(+half_l, +half_w), (+half_l, -half_w),
                       (-half_l, -half_w), (-half_l, +half_w)]
    ]