import os
from pathlib import Path
from datetime import datetime

HOST          = 'localhost'
PORT          = 2000
TIMEOUT       = 10.0

IMAGE_W       = 800
IMAGE_H       = 600
FOV           = 90.0
CAMERA_Z      = 2.5

NUM_NPC        = 10
NUM_PEDESTRIANS = 10
DETECT_RANGE   = 50.0
MAX_FRAMES    = 1000
DELTA_SECONDS = 0.05

NUM_PARKED_VEHICLES   = 50
PARKING_INWARD_OFFSET = 1.0

OUTPUT_DIR = Path(f"outputs/{datetime.now().strftime('%Y%m%d_%H%M%S')}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_DIR       = os.path.join(OUTPUT_DIR, 'images')
XML_DIR       = os.path.join(OUTPUT_DIR, 'labels_voc')
YOLO_DIR      = os.path.join(OUTPUT_DIR, 'labels_yolo')
COCO_PATH     = os.path.join(OUTPUT_DIR, 'annotations_coco.json')

SHOW_WINDOW    = True
BOX_COLOR      = (0, 255, 0)
PED_BOX_COLOR  = (0, 165, 255)

LANE_JSON_DIR  = os.path.join(OUTPUT_DIR, 'labels_lane')
MASK_DIR       = os.path.join(OUTPUT_DIR, 'lane_masks')

LANE_STEP       = 2.0
LANE_COUNT      = 30
LANE_BACK_COUNT = 8

IMG_BEV_DIR       = os.path.join(OUTPUT_DIR, 'images_bev')
YOLO_BEV_DIR      = os.path.join(OUTPUT_DIR, 'labels_yolo_bev')
XML_BEV_DIR       = os.path.join(OUTPUT_DIR, 'labels_voc_bev')
LANE_JSON_BEV_DIR = os.path.join(OUTPUT_DIR, 'labels_lane_bev')
MASK_BEV_DIR      = os.path.join(OUTPUT_DIR, 'lane_masks_bev')
COCO_BEV_PATH     = os.path.join(OUTPUT_DIR, 'annotations_coco_bev.json')
BEV_Z             = 25.0
BEV_FOV           = 90.0

H_SAMPLES = list(range(IMAGE_H - 1, IMAGE_H // 3, -8))

LANE_DRAW_COLORS = [
    (255, 128,   0),
    (  0, 255, 255),
    (  0,   0, 255),
]
DETECT_RANGE = 50