"""标注文件保存：YOLO、Pascal VOC XML、TuSimple JSON、灰度 mask"""

import json
import os
import xml.etree.ElementTree as ET
import numpy as np
import cv2

from config import IMAGE_W, IMAGE_H, H_SAMPLES


def save_yolo(path, boxes):
    lines = []
    for (x1, y1, x2, y2, cls_id) in boxes:
        cx = (x1 + x2) / 2.0 / IMAGE_W
        cy = (y1 + y2) / 2.0 / IMAGE_H
        bw = (x2 - x1) / IMAGE_W
        bh = (y2 - y1) / IMAGE_H
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


def save_voc_xml(xml_path, img_path, boxes):
    id_to_name = {0: 'vehicle', 1: 'crosswalk', 2: 'pedestrian', 3: 'static_vehicle'}
    ann = ET.Element('annotation')
    ET.SubElement(ann, 'folder').text   = 'images'
    ET.SubElement(ann, 'filename').text = os.path.basename(img_path)
    ET.SubElement(ann, 'path').text     = os.path.abspath(img_path)
    sz = ET.SubElement(ann, 'size')
    ET.SubElement(sz, 'width').text  = str(IMAGE_W)
    ET.SubElement(sz, 'height').text = str(IMAGE_H)
    ET.SubElement(sz, 'depth').text  = '3'
    for (x1, y1, x2, y2, cls_id) in boxes:
        obj = ET.SubElement(ann, 'object')
        ET.SubElement(obj, 'name').text      = id_to_name.get(int(cls_id), 'unknown')
        ET.SubElement(obj, 'pose').text      = 'Unspecified'
        ET.SubElement(obj, 'truncated').text = '0'
        ET.SubElement(obj, 'difficult').text = '0'
        bb = ET.SubElement(obj, 'bndbox')
        ET.SubElement(bb, 'xmin').text = str(int(x1))
        ET.SubElement(bb, 'ymin').text = str(int(y1))
        ET.SubElement(bb, 'xmax').text = str(int(x2))
        ET.SubElement(bb, 'ymax').text = str(int(y2))
    try:
        ET.indent(ann, space='  ')
    except AttributeError:
        pass
    ET.ElementTree(ann).write(xml_path, encoding='utf-8', xml_declaration=True)


def pts_to_tusimple_lane(pts):
    """(u, v, in_canvas) 列表 → TuSimple x 序列"""
    all_pts = [(u, v) for u, v, _ in pts]
    if len(all_pts) < 2:
        return None

    sorted_pts = sorted(all_pts, key=lambda p: p[1], reverse=True)

    xs_at_h = []
    for h in H_SAMPLES:
        x_val = -2
        for i in range(len(sorted_pts) - 1):
            y0, y1 = sorted_pts[i][1], sorted_pts[i + 1][1]
            if y1 <= h <= y0:
                denom   = y1 - y0
                t       = (h - y0) / denom if denom != 0 else 0
                x_interp = sorted_pts[i][0] + t * (sorted_pts[i + 1][0] - sorted_pts[i][0])
                if 0 <= x_interp < IMAGE_W:
                    x_val = round(x_interp, 1)
                break
        xs_at_h.append(x_val)

    if sum(1 for x in xs_at_h if x != -2) < 2:
        return None
    return xs_at_h


def save_lane_json(json_path, img_path, lanes):
    """保存 TuSimple 格式车道线标签"""
    tusimple_lanes = []
    valid_labels   = []
    for lane in lanes:
        xs = pts_to_tusimple_lane(lane['points'])
        if xs is not None:
            tusimple_lanes.append(xs)
            valid_labels.append(lane['label'])

    if not tusimple_lanes:
        return False

    data = {
        'lanes'    : tusimple_lanes,
        'h_samples': H_SAMPLES,
        'raw_file' : os.path.basename(img_path),
        'run_time' : 0,
        'labels'   : valid_labels,
    }
    with open(json_path, 'w') as f:
        json.dump(data, f)
    return True


def save_lane_mask(mask_path, lanes):
    """保存车道线灰度分割 mask（像素值即 lane_id）"""
    mask = np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)
    label_to_id = {
        'ego_left'          : 1,
        'ego_right'         : 2,
        'road_edge_right'   : 3,
        'road_edge_right_1m': 4,
    }
    for lane in lanes:
        lane_id = label_to_id.get(lane['label'], 0)
        pts = [(int(u), int(v)) for u, v, ic in lane['points'] if ic]
        for i in range(len(pts) - 1):
            cv2.line(mask, pts[i], pts[i + 1], lane_id, 8)
    cv2.imwrite(mask_path, mask)
