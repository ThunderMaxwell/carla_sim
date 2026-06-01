"""斑马线预计算、BBox/多边形投影、绘制与保存"""

import json
import os
import carla
import numpy as np
import cv2

from config import DETECT_RANGE, IMAGE_W, IMAGE_H
from .geometry import world_to_img


def precompute_crosswalks(crosswalk_pts):
    """一次性解析斑马线多边形，提取每块斑马线的 4 个地面角点"""
    result       = []
    current_poly = []

    for pt in crosswalk_pts:
        current_poly.append(pt)
        if len(current_poly) >= 2:
            if current_poly[0].distance(current_poly[-1]) < 0.1:
                if len(current_poly) >= 3:
                    xs = [p.x for p in current_poly]
                    ys = [p.y for p in current_poly]
                    zs = [p.z for p in current_poly]
                    cx = sum(xs) / len(xs)
                    cy = sum(ys) / len(ys)
                    cz = sum(zs) / len(zs)
                    result.append({
                        'center': carla.Location(x=cx, y=cy, z=cz),
                        'corners': [
                            carla.Location(x=min(xs), y=min(ys), z=cz),
                            carla.Location(x=max(xs), y=min(ys), z=cz),
                            carla.Location(x=max(xs), y=max(ys), z=cz),
                            carla.Location(x=min(xs), y=max(ys), z=cz),
                        ],
                    })
                current_poly = []

    print(f"[✓] 斑马线预计算完成，共 {len(result)} 块")
    return result


def get_crosswalk_lines(crosswalks_precomp, ego, K, w2c, n=8):
    """对所有预计算斑马线各生成一条近侧→远侧的采样线"""
    ego_loc = ego.get_transform().location
    lanes   = []
    for cw in crosswalks_precomp:
        if cw['center'].distance(ego_loc) > DETECT_RANGE:
            continue

        corners_arr = [np.array([c.x, c.y, c.z]) for c in cw['corners']]
        dists = [np.linalg.norm(np.array([c.x - ego_loc.x, c.y - ego_loc.y]))
                 for c in cw['corners']]
        idx      = sorted(range(4), key=lambda i: dists[i])
        near_mid = (corners_arr[idx[0]] + corners_arr[idx[1]]) / 2.0
        far_mid  = (corners_arr[idx[2]] + corners_arr[idx[3]]) / 2.0

        pts = []
        for t in np.linspace(0, 1, n):
            pt  = near_mid + t * (far_mid - near_mid)
            loc = carla.Location(x=float(pt[0]), y=float(pt[1]), z=float(pt[2]))
            uv  = world_to_img(loc, K, w2c)
            if uv is None:
                continue
            u, v = float(uv[0]), float(uv[1])
            pts.append((u, v, (0 <= u < IMAGE_W) and (0 <= v < IMAGE_H)))

        if any(ic for _, _, ic in pts):
            lanes.append({'label': 'crosswalk_path', 'points': pts})

    return lanes


def get_crosswalk_bboxes(crosswalk_pts, K, w2c):
    bboxes       = []
    current_poly = []
    for pt in crosswalk_pts:
        current_poly.append(pt)
        if len(current_poly) >= 2:
            first = current_poly[0]
            last  = current_poly[-1]
            if first.distance(last) < 0.1:
                xs, ys = [], []
                for p in current_poly:
                    uv = world_to_img(p, K, w2c)
                    if uv is None:
                        continue
                    xs.append(uv[0])
                    ys.append(uv[1])
                if len(xs) >= 3:
                    x1 = max(0,           min(xs))
                    y1 = max(0,           min(ys))
                    x2 = min(IMAGE_W - 1, max(xs))
                    y2 = min(IMAGE_H - 1, max(ys))
                    if (x2 - x1) > 20 and (y2 - y1) > 10:
                        bboxes.append((x1, y1, x2, y2))
                current_poly = []
    return bboxes


def get_crosswalk_polys(crosswalks_precomp, ego, K, w2c):
    """返回每块斑马线投影到图像的多边形点列表 [[(x,y),...], ...]"""
    ego_loc = ego.get_transform().location
    polys   = []

    for cw in crosswalks_precomp:
        if cw['center'].distance(ego_loc) > DETECT_RANGE:
            continue
        if world_to_img(cw['center'], K, w2c) is None:
            continue

        proj = []
        for corner in cw['corners']:
            uv = world_to_img(corner, K, w2c)
            if uv is None:
                proj.append(None)
            else:
                proj.append((float(uv[0]), float(uv[1])))

        if any(p is None for p in proj):
            continue

        in_canvas = any(0 <= u < IMAGE_W and 0 <= v < IMAGE_H for u, v in proj)
        if not in_canvas:
            continue

        polys.append(proj)

    return polys


def draw_crosswalk_polys(img, polys, color=(0, 255, 0), thickness=2):
    for poly in polys:
        pts = np.array([[int(u), int(v)] for u, v in poly], dtype=np.int32)
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness)


def save_crosswalk_polys(json_path, img_path, polys):
    """保存为 COCO segmentation 格式的 JSON"""
    annotations = []
    for i, poly in enumerate(polys):
        seg = [coord for uv in poly for coord in uv]
        xs  = [u for u, v in poly]
        ys  = [v for u, v in poly]
        x1, y1 = min(xs), min(ys)
        w  = max(xs) - x1
        h  = max(ys) - y1
        annotations.append({
            'id'          : i,
            'category'    : 'crosswalk',
            'segmentation': [seg],
            'bbox'        : [x1, y1, w, h],
            'area'        : w * h,
        })
    data = {
        'raw_file'   : os.path.basename(img_path),
        'annotations': annotations,
    }
    with open(json_path, 'w') as f:
        json.dump(data, f)
