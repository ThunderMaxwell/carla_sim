# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A **CARLA autonomous driving dataset collection framework** focused on road-edge (shoulder) driving scenarios. The single primary script (`besides_the_road.py`) generates annotated synthetic datasets for ML model training by running a CARLA simulator session.

- **Language**: Python 3, no build system — run directly
- **Simulator**: CARLA (must be running separately before launching the script)
- **Output**: Multi-format annotated datasets (YOLO, COCO, TuSimple, segmentation masks)

## Running the Script

```bash
# Start CARLA server first (outside this repo), then:
python main.py
```

There are no tests, no linter config, and no dependency manifest in this repo. The script requires the `carla` Python package (bundled with CARLA) and standard packages (`numpy`, `opencv-python`, `Pillow`).

The legacy single-file version is preserved at `besides_the_road.py`.

## Key Configuration Constants

All tunable parameters are at the top of `besides_the_road.py`:

| Constant | Default | Purpose |
|---|---|---|
| `HOST`, `PORT` | `localhost`, `2000` | CARLA server connection |
| `IMAGE_W`, `IMAGE_H`, `FOV` | `800`, `600`, `90.0` | Camera resolution/FOV |
| `NUM_NPC`, `NUM_PEDESTRIANS` | `30`, `30` | Scene density |
| `DETECT_RANGE` | `50.0` | BBox annotation cutoff (meters) |
| `MAX_FRAMES` | `1000` | Frames per run |
| `DELTA_SECONDS` | `0.05` | Sim step = 20 FPS |
| `right_offset` | `-1.4` | Ego lateral offset from road edge (meters) |
| `SHOW_WINDOW` | `True` | Real-time visualization |

## Module Structure

```
config.py              # All constants (edit here to change camera/sim settings)
main.py                # Entry point: scene setup, main loop, cleanup
carla_collect/
  geometry.py          # build_K, world_to_img, get_2d_bbox, _boundary_3d,
                       # _find_rightmost_wp, _bezier_curve  (shared by all modules)
  path.py              # build_road_edge_path, _find_right_turn_path,
                       # _get_junction_edge_path_world, edge_path_tracker
  lane.py              # get_lane_lines, draw_lanes, _get_global_road_edges,
                       # _smooth_junction_road_edge
  crosswalk.py         # precompute_crosswalks, get_crosswalk_polys,
                       # draw_crosswalk_polys, save_crosswalk_polys
  vehicles.py          # spawn_parked_vehicles, precompute_static_vehicles,
                       # get_static_vehicle_bboxes
  annotation.py        # save_yolo, save_voc_xml, save_lane_json, save_lane_mask
  debug.py             # save_path_debug_image, draw_path_on_bev
```

Import dependency order (no cycles): `config` → `geometry` → `path / lane / crosswalk / vehicles / debug` → `main`

## Architecture

### Path Generation Pipeline

The ego vehicle follows a pre-computed path of 1.0m-spaced waypoints along the rightmost road edge — not a lane center.

- `build_road_edge_path()` — top-level path builder; calls helpers below and Bezier-smooths junctions
- `_find_rightmost_wp()` — locates the rightmost drivable lane at any given waypoint
- `_find_right_turn_path()` — detects intersections and selects right-turn exits
- `_get_junction_edge_path_world()` — generates smooth Bezier curve through junction control points
- Fallback snap: when the path hits a dead end or map gap, re-snaps to the nearest waypoint

### Ego Control

The vehicle uses **pose teleportation** (`set_transform`) each tick — not physics-based actuation. This gives deterministic, ground-truth paths but unrealistic dynamics. `edge_path_tracker` computes lateral cross-track error and yaw error against the pre-computed path.

### Dual Camera System

Two cameras are attached to the ego vehicle and capture synchronized RGB frames every tick:
- **Front camera**: 2.5m height, 90° FOV — ego perspective for detection/lane models
- **BEV camera**: 25m height, −90° pitch — bird's-eye view for global context

All annotations are produced for both views independently.

### Static Vehicle Caching

`precompute_static_vehicles()` runs once at startup using `world.get_level_bbs()` to cache parked vehicles. Filters applied:
- Size thresholds (vehicle-sized bounding boxes only)
- Distance from active driving lanes > 2.0m
- Distance from road network < 6.0m
- Per-frame deduplication against dynamic actors

This avoids expensive World API calls in the per-frame loop.

### Annotation Pipeline

Each frame produces annotations in multiple formats simultaneously:

**Object detection**:
- YOLO (normalized coords) in `labels_yolo/` and `labels_yolo_bev/`
- COCO aggregated in `annotations_coco.json` and `annotations_coco_bev.json`
- Pascal VOC XML reserved in `labels_voc/` (not fully populated)
- Classes: `vehicle`, `crosswalk`, `pedestrian`, `static_vehicle`

**Lane lines**:
- TuSimple JSON in `labels_lane/` — standard lane detection format
- Grayscale segmentation masks (8px line width) in `lane_masks/`
- Line types: `road_edge_right`, `road_edge_right_1m`, `crosswalk_path`
- H_samples: fixed vertical rows sampled every 8 pixels from the bottom

**Crosswalks**: extracted from CARLA map topology; annotated as COCO segmentation polygons (4-corner).

### Output Directory Structure

```
outputs/YYYYMMDD_HHMMSS/
├── images/                  # Front-cam RGB frames (000000.png …)
├── images_bev/              # BEV RGB frames
├── labels_yolo/             # Per-frame YOLO .txt
├── labels_yolo_bev/
├── labels_lane/             # Per-frame TuSimple .json
├── labels_lane_bev/
├── lane_masks/              # Grayscale PNG masks
├── lane_masks_bev/
├── annotations_coco.json    # Aggregated COCO (front)
├── annotations_coco_bev.json
├── path_debug.png           # Pre-computed path visualization
└── path_debug.csv           # Path waypoints as CSV
```

Frame filenames use 6-digit zero-padded indices (`000123.png`).

## Coordinate System Conventions

All projection code follows: **World (CARLA) → Camera frame → Image pixels (u, v)**. CARLA uses a left-handed coordinate system; the projection pipeline accounts for this when converting to OpenCV image coordinates. Depth checking against the depth buffer is used to cull occluded objects before annotating.
