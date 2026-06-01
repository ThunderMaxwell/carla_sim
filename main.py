"""
CARLA 路肩数据采集入口
运行前请先启动 CARLA 服务器，然后执行：
    python main.py
"""

import carla
import random
import queue
import json
import os
import math
import logging
from datetime import datetime
import numpy as np
import cv2

# ── 日志配置（在所有模块 import 前设置，确保 ros2_bridge 的日志也生效）─────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S',
)
# 若需要查看每帧的 DEBUG 级别日志（目标数量、矢量线数量等），改为：
# logging.getLogger('carla_collect.ros2_bridge').setLevel(logging.DEBUG)

from config import (
    HOST, PORT, TIMEOUT,
    IMAGE_W, IMAGE_H, FOV, CAMERA_Z,
    NUM_NPC, NUM_PEDESTRIANS, MAX_FRAMES, DELTA_SECONDS,
    NUM_PARKED_VEHICLES, PARKING_INWARD_OFFSET,
    OUTPUT_DIR, IMG_DIR, XML_DIR, YOLO_DIR, COCO_PATH,
    SHOW_WINDOW, PED_BOX_COLOR,
    LANE_JSON_DIR, MASK_DIR,
    IMG_BEV_DIR, YOLO_BEV_DIR, XML_BEV_DIR,
    LANE_JSON_BEV_DIR, MASK_BEV_DIR, COCO_BEV_PATH,
    BEV_Z, BEV_FOV,DETECT_RANGE,  
)
from carla_collect.geometry import build_K, get_2d_bbox,get_vehicle_footprint_poly, get_static_vehicle_footprint_poly,world_to_img
from carla_collect.path import build_road_edge_path, extend_road_edge_path,PathManager
from carla_collect.lane import get_lane_lines, draw_lanes
from carla_collect.crosswalk import (
    precompute_crosswalks, get_crosswalk_polys,
    draw_crosswalk_polys, save_crosswalk_polys,
)
from carla_collect.vehicles import (
    spawn_parked_vehicles, precompute_static_vehicles,
    get_static_vehicle_bboxes,get_static_vehicle_obb_polys
)
from carla_collect.annotation import save_yolo, save_lane_json, save_lane_mask
from carla_collect.debug import save_path_debug_image, draw_path_on_bev
from carla_collect.lane import get_lane_lines_world
from carla_collect.ros2_bridge import PerceptionBridge
import time as _time
def _make_test_local_path(ego_tf, carla_map, offset_right=2.5, length=25):
    """在自车前方生成 S 形偏移测试路径（模拟绕障）"""
    import carla as _carla
    loc = ego_tf.location
    fwd = ego_tf.get_forward_vector()

    start = _carla.Location(
        x=loc.x + fwd.x * 8.0,
        y=loc.y - fwd.y * 8.0,
        z=loc.z
    )
    wp = carla_map.get_waypoint(
        start, project_to_road=True,
        lane_type=_carla.LaneType.Driving
    )
    if wp is None:
        return []

    locs  = []
    cur   = wp
    dist  = 0.0
    while dist < length:
        base  = cur.transform.location
        r     = cur.transform.get_right_vector()
        ratio = dist / length
        if ratio < 0.3:
            side = offset_right * (ratio / 0.3)
        elif ratio < 0.7:
            side = offset_right
        else:
            side = offset_right * (1.0 - (ratio - 0.7) / 0.3)

        locs.append(_carla.Location(
            x=base.x + r.x * side,
            y=base.y - r.y * side,
            z=base.z
        ))
        nexts = cur.next(1.0)
        if not nexts:
            break
        cur   = nexts[0]
        dist += 1.0

    return locs

def main():
    

    for d in [IMG_DIR, XML_DIR, YOLO_DIR, LANE_JSON_DIR, MASK_DIR,
              IMG_BEV_DIR, XML_BEV_DIR, YOLO_BEV_DIR, LANE_JSON_BEV_DIR, MASK_BEV_DIR]:
        os.makedirs(d, exist_ok=True)

    _ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    coco = {
        'info'       : {'description': 'CARLA Dataset', 'date_created': _ts},
        'licenses'   : [],
        'categories' : [
            {'id': 0, 'name': 'vehicle',        'supercategory': 'vehicle'},
            {'id': 1, 'name': 'crosswalk',      'supercategory': 'road'},
            {'id': 2, 'name': 'pedestrian',     'supercategory': 'person'},
            {'id': 3, 'name': 'static_vehicle', 'supercategory': 'vehicle'},
        ],
        'images'     : [],
        'annotations': [],
    }
    coco_ann_id = 0

    coco_bev = {
        'info'       : {'description': 'CARLA BEV Dataset', 'date_created': _ts},
        'licenses'   : [],
        'categories' : [
            {'id': 0, 'name': 'vehicle',        'supercategory': 'vehicle'},
            {'id': 1, 'name': 'crosswalk',      'supercategory': 'road'},
            {'id': 2, 'name': 'pedestrian',     'supercategory': 'person'},
            {'id': 3, 'name': 'static_vehicle', 'supercategory': 'vehicle'},
        ],
        'images'     : [],
        'annotations': [],
    }
    coco_bev_ann_id = 0

    client = carla.Client(HOST, PORT)
    client.set_timeout(TIMEOUT)

    world      = client.get_world()
    bp_lib     = world.get_blueprint_library()
    carla_map  = world.get_map()
    spawn_points = carla_map.get_spawn_points()
    # 5.28
    path_manager = PathManager(carla_map,right_offset= -1.4,step= 1.0,num_points= 300,extend_threshold = 50)
    # 5.28 传路径
    bridge = PerceptionBridge( local_path_callback=path_manager.inject_local)
    actors = []

    try:
        # ── 自车 ──────────────────────────────────────────────────────
        ego_bp = bp_lib.find('vehicle.micro.microlino')
        ego    = world.try_spawn_actor(ego_bp, random.choice(spawn_points))
        assert ego is not None, "自车生成失败"
        actors.append(ego)
        print(f"[✓] 自车: {ego.type_id}")

        tm = client.get_trafficmanager()
        tm.set_synchronous_mode(True)

        # ── 路径预计算 ────────────────────────────────────────────────
        ego_start_wp = carla_map.get_waypoint(
            ego.get_transform().location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving
        )

        # ego_path_locs = build_road_edge_path(
        #     ego_start_wp, carla_map, num_points=400, step=1.0, right_offset=-1.4)
        # ego_path_idx  = 0
        # print(f"[✓] 右侧路缘路径生成完成，共 {len(ego_path_locs)} 个路径点")
        # 5.28修改
        
        path_manager.init(ego_start_wp)
        # save_path_debug_image(ego_path_locs, str(OUTPUT_DIR),
        #                       ego_start_loc=ego.get_transform().location)
        save_path_debug_image(path_manager.global_locs, str(OUTPUT_DIR),
                      ego_start_loc=ego.get_transform().location)
        
        # ── NPC 车辆 ──────────────────────────────────────────────────
        npc_count = 0
        for _ in range(NUM_NPC):
            bp  = random.choice(bp_lib.filter('vehicle.*'))
            npc = world.try_spawn_actor(bp, random.choice(spawn_points))
            if npc:
                npc.set_autopilot(True)
                actors.append(npc)
                npc_count += 1
        print(f"[✓] NPC 车辆: {npc_count} 辆")

        # ── 停放车辆 ──────────────────────────────────────────────────
        parked_vehicle_ids = spawn_parked_vehicles(
            world, carla_map, bp_lib, actors,
            num=NUM_PARKED_VEHICLES, inward_offset=PARKING_INWARD_OFFSET
        )

        # ── 斑马线预计算 ──────────────────────────────────────────────
        crosswalk_pts      = carla_map.get_crosswalks()
        crosswalks_precomp = precompute_crosswalks(crosswalk_pts)
        print(f"[✓] 斑马线预计算完成，共 {len(crosswalk_pts)} 个顶点")

        # ── 行人 ──────────────────────────────────────────────────────
        ped_count      = 0
        ped_blueprints = bp_lib.filter('walker.pedestrian.*')
        controller_bp  = bp_lib.find('controller.ai.walker')
        for _ in range(NUM_PEDESTRIANS):
            ped_bp    = random.choice(ped_blueprints)
            spawn_loc = world.get_random_location_from_navigation()
            if spawn_loc is None:
                continue
            ped = world.try_spawn_actor(ped_bp, carla.Transform(spawn_loc))
            if ped is None:
                continue
            actors.append(ped)
            ctrl = world.spawn_actor(controller_bp, carla.Transform(), attach_to=ped)
            actors.append(ctrl)
            ctrl.start()
            ctrl.go_to_location(world.get_random_location_from_navigation())
            ctrl.set_max_speed(1.4)
            ped_count += 1
        print(f"[✓] 行人: {ped_count} 个")

        # ── 前视相机 ──────────────────────────────────────────────────
        cam_bp = bp_lib.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', str(IMAGE_W))
        cam_bp.set_attribute('image_size_y', str(IMAGE_H))
        cam_bp.set_attribute('fov', str(FOV))
        camera = world.spawn_actor(
            cam_bp, carla.Transform(carla.Location(x=0.5, z=CAMERA_Z)), attach_to=ego)
        actors.append(camera)
        print(f"[✓] 相机: {IMAGE_W}x{IMAGE_H} FOV={FOV}")

        # ── BEV 相机 ──────────────────────────────────────────────────
        cam_bp_bev = bp_lib.find('sensor.camera.rgb')
        cam_bp_bev.set_attribute('image_size_x', str(IMAGE_W))
        cam_bp_bev.set_attribute('image_size_y', str(IMAGE_H))
        cam_bp_bev.set_attribute('fov', str(BEV_FOV))
        bev_camera = world.spawn_actor(
            cam_bp_bev,
            carla.Transform(carla.Location(x=0.0, y=0.0, z=BEV_Z),
                            carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0)),
            attach_to=ego)
        actors.append(bev_camera)
        print(f"[✓] BEV 相机: {IMAGE_W}x{IMAGE_H} FOV={BEV_FOV} 高度={BEV_Z}m")

        # ── 同步模式 ──────────────────────────────────────────────────
        settings = world.get_settings()
        settings.synchronous_mode    = True
        settings.fixed_delta_seconds = DELTA_SECONDS
        world.apply_settings(settings)

        img_queue = queue.Queue()
        bev_queue = queue.Queue()
        camera.listen(img_queue.put)
        bev_camera.listen(bev_queue.put)

        K     = build_K(IMAGE_W, IMAGE_H, FOV)
        K_bev = build_K(IMAGE_W, IMAGE_H, BEV_FOV)

        # ── 静态车辆预缓存 ────────────────────────────────────────────
        static_vehicle_cache = precompute_static_vehicles(world, carla_map)
        print(f"[✓] 静态车辆预缓存完成，共 {len(static_vehicle_cache)} 辆")

        # 预热若干帧
        for _ in range(10):
            world.tick()
            img_queue.get()
            bev_queue.get()

        ego.set_simulate_physics(False)

        if SHOW_WINDOW:
            cv2.namedWindow('CARLA BBox + Lane', cv2.WINDOW_AUTOSIZE)
            cv2.namedWindow('CARLA BEV', cv2.WINDOW_AUTOSIZE)
            cv2.moveWindow('CARLA BEV', IMAGE_W + 10, 0)

        # print(f"\n[▶] 开始采集，最大 {MAX_FRAMES} 帧，按 Q 停止\n")

        # # ══════════════════════════════════════════════════════════════
        # #  主循环
        # # ══════════════════════════════════════════════════════════════
        # for frame_idx in range(MAX_FRAMES):

        #     world.tick()

        #     # ── 位姿控制（teleport 沿预计算路径） ─────────────────────
        #     if len(ego_path_locs) > 0:
        #         ego_tf  = ego.get_transform()
        #         ego_loc = ego_tf.location
        #         ego_yaw = math.radians(ego_tf.rotation.yaw)

        #         for _ in range(len(ego_path_locs)):
        #             target_loc = ego_path_locs[ego_path_idx % len(ego_path_locs)]
        #             dx_check   = target_loc.x - ego_loc.x
        #             dy_check   = target_loc.y - ego_loc.y
        #             d          = math.hypot(dx_check, dy_check)
        #             dot        = dx_check * math.cos(ego_yaw) + dy_check * math.sin(ego_yaw)
        #             if dot <= 0 or d < 4.0:
        #                 ego_path_idx = (ego_path_idx + 1) % len(ego_path_locs)
        #             else:
        #                 break

        #         target_loc = ego_path_locs[ego_path_idx % len(ego_path_locs)]
        #         dx = target_loc.x - ego_loc.x
        #         dy = target_loc.y - ego_loc.y

        #         target_speed = 3.0
        #         move_dist    = target_speed * DELTA_SECONDS
        #         dist         = math.hypot(dx, dy)

        #         if dist > 0.001:
        #             next_x = ego_loc.x + (dx / dist) * move_dist
        #             next_y = ego_loc.y + (dy / dist) * move_dist

        #             raw_target_yaw = math.degrees(math.atan2(dy, dx))
        #             current_yaw    = ego_tf.rotation.yaw
        #             yaw_diff       = (raw_target_yaw - current_yaw + 180.0) % 360.0 - 180.0
        #             smooth_yaw     = current_yaw + yaw_diff * 0.4

        #             ego.set_transform(carla.Transform(
        #                 carla.Location(x=next_x, y=next_y, z=ego_loc.z),
        #                 carla.Rotation(pitch=0.0, yaw=smooth_yaw, roll=0.0)
        #             ))

        #     # ── 取图像 ────────────────────────────────────────────────
        #     image     = img_queue.get()
        #     bev_image = bev_queue.get()

        #     w2c     = np.array(camera.get_transform().get_inverse_matrix())
        #     w2c_bev = np.array(bev_camera.get_transform().get_inverse_matrix())

        #     raw = np.frombuffer(image.raw_data, dtype=np.uint8)
        #     img = raw.reshape((IMAGE_H, IMAGE_W, 4))[:, :, :3].copy()

        #     bev_raw = np.frombuffer(bev_image.raw_data, dtype=np.uint8)
        #     bev_img = bev_raw.reshape((IMAGE_H, IMAGE_W, 4))[:, :, :3].copy()

        #     fname    = f'{image.frame:06d}'
        #     bev_path = os.path.join(IMG_BEV_DIR, fname + '_bev.png')

        #     # ── 前视 BBox ─────────────────────────────────────────────
        #     boxes = []
        #     for npc in world.get_actors().filter('vehicle.*'):
        #         if npc.id == ego.id or npc.id in parked_vehicle_ids:
        #             continue
        #         bbox = get_2d_bbox(npc, ego, camera, K, w2c)
        #         if bbox is not None:
        #             x1, y1, x2, y2 = bbox
        #             boxes.append((x1, y1, x2, y2, 0))
        #             if SHOW_WINDOW:
        #                 cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

        #     crosswalk_polys = get_crosswalk_polys(crosswalks_precomp, ego, K, w2c)
        #     if SHOW_WINDOW:
        #         draw_crosswalk_polys(img, crosswalk_polys, color=(0, 255, 0))

        #     for ped in world.get_actors().filter('walker.pedestrian.*'):
        #         bbox = get_2d_bbox(ped, ego, camera, K, w2c)
        #         if bbox is not None:
        #             x1, y1, x2, y2 = bbox
        #             boxes.append((x1, y1, x2, y2, 2))
        #             if SHOW_WINDOW:
        #                 cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), PED_BOX_COLOR, 2)

        #     for bbox in get_static_vehicle_bboxes(static_vehicle_cache, ego, K, w2c,
        #                                            parked_vehicle_ids):
        #         x1, y1, x2, y2 = bbox
        #         boxes.append((x1, y1, x2, y2, 3))
        #         if SHOW_WINDOW:
        #             cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (128, 0, 255), 2)

        #     # ── 前视 Lane ─────────────────────────────────────────────
        #     lanes = get_lane_lines(ego, carla_map, K, w2c,
        #                            crosswalks_precomp=crosswalks_precomp)
        #     if lanes and SHOW_WINDOW:
        #         draw_lanes(img, lanes)

        #     # ── ROS2 实时发布 ─────────────────────────────────────────
        #     ts_ms       = int(image.timestamp * 1000)
        #     lanes_world = get_lane_lines_world(ego, carla_map, crosswalks_precomp)
        #     bridge.publish(
        #         frame_idx          = frame_idx,
        #         ts_ms              = ts_ms,
        #         world              = world,
        #         ego                = ego,
        #         parked_vehicle_ids = parked_vehicle_ids,
        #         static_vehicle_cache = static_vehicle_cache,
        #         crosswalks_precomp = crosswalks_precomp,
        #         lanes_world        = lanes_world,
        #     )

        #     # ── BEV BBox ──────────────────────────────────────────────
        #     boxes_bev = []
        #     for npc in world.get_actors().filter('vehicle.*'):
        #         if npc.id == ego.id or npc.id in parked_vehicle_ids:
        #             continue
        #         bbox_bev = get_2d_bbox(npc, ego, bev_camera, K_bev, w2c_bev)
        #         if bbox_bev is not None:
        #             x1, y1, x2, y2 = bbox_bev
        #             boxes_bev.append((x1, y1, x2, y2, 0))
        #             if SHOW_WINDOW:
        #                 cv2.rectangle(bev_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

        #     crosswalk_polys_bev = get_crosswalk_polys(crosswalks_precomp, ego, K_bev, w2c_bev)
        #     if SHOW_WINDOW:
        #         draw_crosswalk_polys(bev_img, crosswalk_polys_bev, color=(0, 255, 0))
        #     save_crosswalk_polys(
        #         os.path.join(LANE_JSON_BEV_DIR, fname + '_bev_crosswalk.json'),
        #         bev_path, crosswalk_polys_bev
        #     )

        #     for ped in world.get_actors().filter('walker.pedestrian.*'):
        #         bbox_bev = get_2d_bbox(ped, ego, bev_camera, K_bev, w2c_bev)
        #         if bbox_bev is not None:
        #             x1, y1, x2, y2 = bbox_bev
        #             boxes_bev.append((x1, y1, x2, y2, 2))
        #             if SHOW_WINDOW:
        #                 cv2.rectangle(bev_img, (int(x1), int(y1)), (int(x2), int(y2)), PED_BOX_COLOR, 2)

        #     for bbox in get_static_vehicle_bboxes(static_vehicle_cache, ego, K_bev, w2c_bev,
        #                                            parked_vehicle_ids):
        #         x1, y1, x2, y2 = bbox
        #         boxes_bev.append((x1, y1, x2, y2, 3))
        #         if SHOW_WINDOW:
        #             cv2.rectangle(bev_img, (int(x1), int(y1)), (int(x2), int(y2)), (128, 0, 255), 2)

        #     if boxes_bev:
        #         save_yolo(os.path.join(YOLO_BEV_DIR, fname + '_bev.txt'), boxes_bev)
        #         coco_bev['images'].append({
        #             'id': image.frame, 'file_name': fname + '_bev.png',
        #             'width': IMAGE_W, 'height': IMAGE_H,
        #         })
        #         for (x1, y1, x2, y2, cls_id) in boxes_bev:
        #             coco_bev['annotations'].append({
        #                 'id'         : coco_bev_ann_id,
        #                 'image_id'   : image.frame,
        #                 'category_id': cls_id,
        #                 'bbox'       : [round(x1, 2), round(y1, 2),
        #                                 round(x2 - x1, 2), round(y2 - y1, 2)],
        #                 'area'       : round((x2 - x1) * (y2 - y1), 2),
        #                 'iscrowd'    : 0,
        #                 'segmentation': [],
        #             })
        #             coco_bev_ann_id += 1

        #     # ── BEV Lane ──────────────────────────────────────────────
        #     lanes_bev = get_lane_lines(ego, carla_map, K_bev, w2c_bev,
        #                                crosswalks_precomp=crosswalks_precomp)
        #     if lanes_bev:
        #         if SHOW_WINDOW:
        #             draw_lanes(bev_img, lanes_bev)
        #         save_lane_json(
        #             os.path.join(LANE_JSON_BEV_DIR, fname + '_bev.json'),
        #             bev_path, lanes_bev
        #         )
        #         save_lane_mask(
        #             os.path.join(MASK_BEV_DIR, fname + '_bev_mask.png'),
        #             lanes_bev
        #         )

        #     draw_path_on_bev(bev_img, ego_path_locs, ego_path_idx, K_bev, w2c_bev)
        #     cv2.imwrite(bev_path, bev_img)

        #     # ── 显示窗口 ──────────────────────────────────────────────
        #     if SHOW_WINDOW:
        #         info = (f'Frame {frame_idx + 1}/{MAX_FRAMES} '
        #                 f'Objects:{len(boxes)} Lanes:{len(lanes)}')
        #         cv2.putText(img, info, (10, 28),
        #                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        #         cv2.imshow('CARLA BBox + Lane', img)

        #         info_bev = (f'BEV View | Objects:{len(boxes_bev)} | '
        #                     f'Lanes:{len(lanes_bev)}')
        #         cv2.putText(bev_img, info_bev, (10, 28),
        #                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        #         cv2.imshow('CARLA BEV', bev_img)

        #         if cv2.waitKey(1) == ord('q'):
        #             print("[✋] 用户停止")
        #             break
        print(f"\n[▶] 开始运行，按 Ctrl+C 或 Q 停止\n")

        frame_idx = 0

        # ══════════════════════════════════════════════════════════════
        #  主循环（无限运行，不保存文件）
        # ══════════════════════════════════════════════════════════════

        while True:
            world.tick()
            if frame_idx % 100 == 0:
                loc = ego.get_transform().location
                print(f"[自车位置] x={loc.x:.1f}, y={loc.y:.1f}, z={loc.z:.1f}")
            # # ── 续路检测 ──────────────────────────────────────────────
            # ego_path_locs, ego_path_idx = extend_road_edge_path(
            #     ego_path_locs, ego_path_idx, carla_map,
            #     extend_threshold=50, num_points=300, step=1.0, right_offset=-1.4
            # )

            # # ── 位姿控制 ──────────────────────────────────────────────
            # if len(ego_path_locs) > 0:
            #     ego_tf  = ego.get_transform()
            #     ego_loc = ego_tf.location
            #     ego_yaw = math.radians(ego_tf.rotation.yaw)

            #     for _ in range(len(ego_path_locs)):
            #         target_loc = ego_path_locs[ego_path_idx]
            #         dx_check   = target_loc.x - ego_loc.x
            #         dy_check   = target_loc.y - ego_loc.y
            #         d          = math.hypot(dx_check, dy_check)
            #         dot        = dx_check * math.cos(ego_yaw) + dy_check * math.sin(ego_yaw)
            #         if dot <= 0 or d < 4.0:
            #             ego_path_idx = min(ego_path_idx + 1, len(ego_path_locs) - 1)
            #         else:
            #             break

            #     target_loc = ego_path_locs[ego_path_idx]
            #     dx = target_loc.x - ego_loc.x
            #     dy = target_loc.y - ego_loc.y

            #     target_speed = 3.0
            #     move_dist    = target_speed * DELTA_SECONDS
            #     dist         = math.hypot(dx, dy)

            #     if dist > 0.001:
            #         next_x = ego_loc.x + (dx / dist) * move_dist
            #         next_y = ego_loc.y + (dy / dist) * move_dist

            #         raw_target_yaw = math.degrees(math.atan2(dy, dx))
            #         current_yaw    = ego_tf.rotation.yaw
            #         yaw_diff       = (raw_target_yaw - current_yaw + 180.0) % 360.0 - 180.0
            #         smooth_yaw     = current_yaw + yaw_diff * 0.4

            #         ego.set_transform(carla.Transform(
            #             carla.Location(x=next_x, y=next_y, z=ego_loc.z),
            #             carla.Rotation(pitch=0.0, yaw=smooth_yaw, roll=0.0)
                    # ))
            # ── 位姿控制（PathManager 内部自动续路）─────────────────
            ego_tf     = ego.get_transform()
            target_loc, ego_path_idx = path_manager.update(ego_tf)

            ego_loc = ego_tf.location
            ego_yaw = math.radians(ego_tf.rotation.yaw)
            dx      = target_loc.x - ego_loc.x
            dy      = target_loc.y - ego_loc.y
            dist    = math.hypot(dx, dy)

            if dist > 0.001:
                target_speed = 3.0
                move_dist    = target_speed * DELTA_SECONDS
                next_x = ego_loc.x + (dx / dist) * move_dist
                next_y = ego_loc.y + (dy / dist) * move_dist

                raw_target_yaw = math.degrees(math.atan2(dy, dx))
                current_yaw    = ego_tf.rotation.yaw
                yaw_diff       = (raw_target_yaw - current_yaw + 180.0) % 360.0 - 180.0
                smooth_yaw     = current_yaw + yaw_diff * 0.4

                ego.set_transform(carla.Transform(
                    carla.Location(x=next_x, y=next_y, z=ego_loc.z),
                    carla.Rotation(pitch=0.0, yaw=smooth_yaw, roll=0.0)
                ))
            ######################################

            # ── 取图像（必须消费队列） ────────────────────────────────
            image     = img_queue.get()
            bev_image = bev_queue.get()

            w2c     = np.array(camera.get_transform().get_inverse_matrix())
            w2c_bev = np.array(bev_camera.get_transform().get_inverse_matrix())

            raw = np.frombuffer(image.raw_data, dtype=np.uint8)
            img = raw.reshape((IMAGE_H, IMAGE_W, 4))[:, :, :3].copy()
            bev_raw = np.frombuffer(bev_image.raw_data, dtype=np.uint8)
            bev_img = bev_raw.reshape((IMAGE_H, IMAGE_W, 4))[:, :, :3].copy()

            # ── 显示窗口 ──────────────────────────────────────────────
            if SHOW_WINDOW:
                ego_loc = ego.get_transform().location

                # ── 前视：动态车辆（绿色）────────────────────────────
                for npc in world.get_actors().filter('vehicle.*'):
                    if npc.id == ego.id or npc.id in parked_vehicle_ids:
                        continue
                    poly = get_vehicle_footprint_poly(npc, K, w2c)
                    if poly:
                        cv2.polylines(img, [np.array(poly, dtype=np.int32)],
                                    isClosed=True, color=(0, 255, 0), thickness=2)

                # ── 前视：动态停放车辆（紫色）────────────────────────
                for npc in world.get_actors().filter('vehicle.*'):
                    if npc.id not in parked_vehicle_ids:
                        continue
                    poly = get_vehicle_footprint_poly(npc, K, w2c)
                    if poly:
                        cv2.polylines(img, [np.array(poly, dtype=np.int32)],
                                    isClosed=True, color=(128, 0, 255), thickness=2)


                # ── 前视：静态地图车辆 ────────────────────────
                # 函数名字和传入参数完全不需要变，依然是用你原有的逻辑选出来的车
                ego_loc = ego.get_transform().location
                for item in static_vehicle_cache:
                    loc = item['loc_xyz']
                    if math.hypot(float(loc[0]) - ego_loc.x,
                                float(loc[1]) - ego_loc.y) > DETECT_RANGE:
                        continue
                    poly = get_static_vehicle_footprint_poly(item, K, w2c)
                    if poly:
                        cv2.polylines(img, [np.array(poly, dtype=np.int32)],
                                    isClosed=True, color=(128, 0, 255), thickness=2)
                # ── 前视：行人（PED_BOX_COLOR）───────────────────────
                for ped in world.get_actors().filter('walker.pedestrian.*'):
                    poly = get_vehicle_footprint_poly(ped, K, w2c)
                    if poly:
                        cv2.polylines(img, [np.array(poly, dtype=np.int32)],
                                    isClosed=True, color=PED_BOX_COLOR, thickness=2)

                # ── 前视：斑马线 + 车道线 ─────────────────────────────
                crosswalk_polys = get_crosswalk_polys(crosswalks_precomp, ego, K, w2c)
                draw_crosswalk_polys(img, crosswalk_polys, color=(0, 255, 0))

                lanes = get_lane_lines(ego, carla_map, K, w2c,
                                    crosswalks_precomp=crosswalks_precomp)
                draw_lanes(img, lanes)
                # 替换掉原来的 get_static_vehicle_footprint_poly 那段
                for x1, y1, x2, y2 in get_static_vehicle_bboxes(
                        static_vehicle_cache, ego, K, w2c, parked_vehicle_ids):
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (128, 0, 255), 2)
                # ── BEV：动态车辆（绿色）─────────────────────────────
                for npc in world.get_actors().filter('vehicle.*'):
                    if npc.id == ego.id or npc.id in parked_vehicle_ids:
                        continue
                    poly = get_vehicle_footprint_poly(npc, K_bev, w2c_bev,use_top=True)
                    if poly:
                        cv2.polylines(bev_img, [np.array(poly, dtype=np.int32)],
                                    isClosed=True, color=(0, 255, 0), thickness=2)

                # ── BEV：动态停放车辆（紫色）─────────────────────────
                for npc in world.get_actors().filter('vehicle.*'):
                    if npc.id not in parked_vehicle_ids:
                        continue
                    poly = get_vehicle_footprint_poly(npc, K_bev, w2c_bev,use_top=True)
                    if poly:
                        cv2.polylines(bev_img, [np.array(poly, dtype=np.int32)],
                                    isClosed=True, color=(128, 0, 255), thickness=2)

                # ── BEV：静态地图车辆（紫色 3D 贴地长方形） ────────────────────────
                for item in static_vehicle_cache:
                    loc = item['loc_xyz']
                    if math.hypot(float(loc[0]) - ego_loc.x,
                                float(loc[1]) - ego_loc.y) > DETECT_RANGE:
                        continue
                    poly = get_static_vehicle_footprint_poly(item, K_bev, w2c_bev)
                    if poly:
                        cv2.polylines(bev_img, [np.array(poly, dtype=np.int32)],
                                    isClosed=True, color=(128, 0, 255), thickness=2)
                        
                for poly in get_static_vehicle_obb_polys(
                        static_vehicle_cache, ego, K_bev, w2c_bev, parked_vehicle_ids, use_top=False):
                    cv2.polylines(bev_img, [np.array(poly, dtype=np.int32)],
                                isClosed=True, color=(128, 0, 255), thickness=2)
                    

                # ── BEV：行人（PED_BOX_COLOR）────────────────────────
                for ped in world.get_actors().filter('walker.pedestrian.*'):
                    poly = get_vehicle_footprint_poly(ped, K_bev, w2c_bev)
                    if poly:
                        cv2.polylines(bev_img, [np.array(poly, dtype=np.int32)],
                                    isClosed=True, color=PED_BOX_COLOR, thickness=2)

                # ── BEV：斑马线 + 车道线 + 路径 ──────────────────────
                crosswalk_polys_bev = get_crosswalk_polys(crosswalks_precomp, ego, K_bev, w2c_bev)
                draw_crosswalk_polys(bev_img, crosswalk_polys_bev, color=(0, 255, 0))

                lanes_bev = get_lane_lines(ego, carla_map, K_bev, w2c_bev,
                                        crosswalks_precomp=crosswalks_precomp)
                draw_lanes(bev_img, lanes_bev)
                # 传入刚刚定义的函数，只画自车周围 80 米内的全局拓扑线作为背景

                # draw_path_on_bev(bev_img, ego_path_locs, ego_path_idx, K_bev, w2c_bev)
                draw_path_on_bev(bev_img, path_manager.global_locs, ego_path_idx, K_bev, w2c_bev)
                if path_manager.is_local_active and path_manager._local_locs:
                    for loc in path_manager._local_locs:
                        uv = world_to_img(loc, K_bev, w2c_bev)
                        if uv is not None:
                            u, v = int(uv[0]), int(uv[1])
                            if 0 <= u < IMAGE_W and 0 <= v < IMAGE_H:
                                cv2.circle(bev_img, (u, v), 4, (0, 165, 255), -1)  # 橙色
                # main.py 主循环里，用时间控制而不是帧数控制
                # if not hasattr(main, '_last_vel_print'):
                #     main._last_vel_print = 0.0

                
                # now = _time.time()
                # if now - main._last_vel_print >= 1.0:
                #     main._last_vel_print = now
                #     moving = []
                #     for actor in world.get_actors().filter('vehicle.*'):
                #         if actor.id == ego.id or actor.id in parked_vehicle_ids:
                #             continue
                #         vel   = actor.get_velocity()
                #         speed = math.hypot(vel.x, vel.y)
                #         if speed > 0.1:
                #             moving.append((actor.id, speed, vel.x, vel.y, 'vehicle'))

                #     for actor in world.get_actors().filter('walker.pedestrian.*'):
                #         vel   = actor.get_velocity()
                #         speed = math.hypot(vel.x, vel.y)
                #         if speed > 0.1:
                #             moving.append((actor.id, speed, vel.x, vel.y, 'ped'))

                #     if moving:
                #         print(f"\n[CARLA真实速度] 共{len(moving)}个运动目标")
                #         print(f"{'ID':>6}  {'speed':>8}  {'vx':>7}  {'vy':>7}  {'type'}")
                #         for tid, speed, vx, vy, t in sorted(moving):
                #             print(f"{tid:>6}  {speed:>8.2f}  {vx:>7.2f}  {vy:>7.2f}  {t}")
                # ── HUD ──────────────────────────────────────────────
                cv2.putText(img, f'Frame {frame_idx} | Lanes:{len(lanes)}',
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow('CARLA BBox + Lane', img)

                cv2.putText(bev_img, f'BEV | Frame {frame_idx} | Lanes:{len(lanes_bev)}',
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow('CARLA BEV', bev_img)

                key = cv2.waitKey(1)
                if key == ord('q'):
                    print("[✋] 用户停止")
                    break
                elif key == ord('l') and not path_manager.is_local_active:
                    # 自动在自车前方生成测试局部路径
                    ego_tf_now = ego.get_transform()
                    local_locs = _make_test_local_path(ego_tf_now, carla_map)
                    if local_locs:
                        path_manager.inject_local(
                            local_locs,
                            done_callback=lambda: print("[测试] 局部路径走完，已切回全局")
                        )
                        print(f"[测试] 按 L 注入局部路径 {len(local_locs)} 点")
                    else:
                        print("[测试] 局部路径生成失败")

                elif key == ord('c') and path_manager.is_local_active:
                    path_manager.cancel_local()
                    print("[测试] 按 C 取消局部路径")

            frame_idx += 1


            # ── ROS2 实时发布 ──────────────────────────────────────────
            # ts_ms       = int(image.timestamp * 1000)
            # lanes_world = get_lane_lines_world(ego, carla_map, crosswalks_precomp)

            # bridge.publish(
            #     frame_idx            = frame_idx,
            #     ts_ms                = ts_ms,
            #     world                = world,
            #     ego                  = ego,
            #     parked_vehicle_ids   = parked_vehicle_ids,
            #     static_vehicle_cache = static_vehicle_cache,  # 👈 
            #     crosswalks_precomp   = crosswalks_precomp,    # 👈 
            #     lanes_world          = lanes_world,
            #     bev_img              = bev_img,
            #     remaining_locs       = ego_path_locs[ego_path_idx:ego_path_idx + 50],
            #     ego_path_idx         = ego_path_idx,
            # )
            ts_ms       = int(image.timestamp * 1000)
            lanes_world = get_lane_lines_world(ego, carla_map, crosswalks_precomp)
            bridge.publish(
                frame_idx            = frame_idx,
                ts_ms                = ts_ms,
                world                = world,
                ego                  = ego,
                parked_vehicle_ids   = parked_vehicle_ids,
                static_vehicle_cache = static_vehicle_cache,
                crosswalks_precomp   = crosswalks_precomp,
                lanes_world          = lanes_world,
                bev_img              = bev_img,
                remaining_locs       = path_manager.remaining_locs,
                ego_path_idx         = ego_path_idx,
            )
    except KeyboardInterrupt:
        print("\n[✋] Ctrl+C 停止")

    # finally:
    #     bridge.destroy()

    #     try:
    #         if 'world' in locals():
    #             settings = world.get_settings()
    #             settings.synchronous_mode    = False
    #             settings.fixed_delta_seconds = None
    #             world.apply_settings(settings)
    #             print("\n[✓] 已成功切回异步模式")
    #     except Exception as e:
    #         print(f"[!] 切换异步模式失败: {e}")

    #     try:
    #         camera.stop()
    #         bev_camera.stop()
    #     except Exception:
    #         pass

    #     print(f"正在销毁 {len(actors)} 个 actor...")
    #     for a in reversed(actors):
    #         try:
    #             if a is not None:
    #                 a.destroy()
    #         except Exception:
    #             pass
    #     print("[✓] 所有 actor 已清理完毕")

    #     with open(COCO_BEV_PATH, 'w') as f:
    #         json.dump(coco_bev, f)
    #     print(f"[✓] BEV COCO 已保存 → {COCO_BEV_PATH}")

    #     if SHOW_WINDOW:
    #         cv2.destroyAllWindows()
    finally:
        bridge.destroy()

        try:
            if 'world' in locals():
                settings = world.get_settings()
                settings.synchronous_mode    = False
                settings.fixed_delta_seconds = None
                world.apply_settings(settings)
                print("\n[✓] 已成功切回异步模式")
        except Exception as e:
            print(f"[!] 切换异步模式失败: {e}")

        try:
            camera.stop()
            bev_camera.stop()
        except Exception:
            pass

        print(f"正在销毁 {len(actors)} 个 actor...")
        for a in reversed(actors):
            try:
                if a is not None:
                    a.destroy()
            except Exception:
                pass
        print("[✓] 所有 actor 已清理完毕")

        if SHOW_WINDOW:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
