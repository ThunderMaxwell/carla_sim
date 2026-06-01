# CARLA 感知数据采集与 ROS2 发布工程

基于 CARLA 模拟器的自动驾驶感知数据采集管线，支持前视 + 俯视（BEV）双路相机采集、2D 目标检测标注、车道线/路肩检测、斑马线标注，并通过 rosbridge WebSocket 实时发布感知话题。

---

## 目录

1. [环境准备](#1-环境准备)
2. [快速开始](#2-快速开始)
3. [工程结构](#3-工程结构)
4. [配置项说明](#4-配置项说明)
5. [运行控制](#5-运行控制)
6. [ROS2 话题协议](#6-ros2-话题协议)
7. [各模块详解与修改指南](#7-各模块详解与修改指南)
8. [常见修改场景](#8-常见修改场景)
9. [Mock Planner 局部路径规划节点](#9-mock-planner-局部路径规划节点)

---

## 1. 环境准备

### 依赖安装

```bash
# 运行前务必退出 conda 环境，避免 conda 的 Python 与系统/ROS2 的 Python 冲突
conda deactivate

# CARLA Python API（需与 CARLA 二进制版本匹配）
pip install carla

# Python 依赖
pip install numpy opencv-python
pip install websocket-client    # ROS2 rosbridge 通信（必需，此行不可省略）
```

### CARLA 服务器

下载并启动 CARLA 模拟器（推荐 0.9.14+）：

```bash
# Windows
CarlaUE4.exe

# Linux
./CarlaUE4.sh
```

### ROS2 rosbridge（必需）

本工程依赖 rosbridge WebSocket 通信，**必须在运行前启动 rosbridge**。先退出 conda 环境再操作：

```bash
conda deactivate
ros2 launch rosbridge_server rosbridge_websocket_launch.xml
```

> 如果未安装 rosbridge，请先安装：
> ```bash
> sudo apt install ros-jazzy-rosbridge-server
> ```
> 

---

## 2. 快速开始

### 启动数据采集

```bash  
python main.py
```

启动后自动完成以下流程：
1. 连接到 CARLA 服务器（默认 localhost:2000）
2. 生成自车（micro.microlino）
3. 生成 NPC 车辆（自动巡航）和行人
4. 在路边停放静态车辆
5. 挂载前视相机和 BEV 俯视相机
6. 开始同步渲染循环，显示标注窗口

### 采集模式下保存标注

`main.py` 中有一段**被注释掉的主循环**（约第 281–478 行）。如果要启用数据保存：

1. 取消注释 `# ════════════════════════════════════════════════` 之间的循环代码
2. 注释掉当前的 `while True` 无限循环（约第 488 行之后）
3. 调整 `MAX_FRAMES` 控制采集帧数

保存的数据包括：
- `outputs/{时间戳}/images/` — 前视 RGB 图像
- `outputs/{时间戳}/images_bev/` — BEV 俯视 RGB 图像  
- `outputs/{时间戳}/labels_yolo/` — YOLO 格式标注
- `outputs/{时间戳}/labels_yolo_bev/` — BEV YOLO 标注
- `outputs/{时间戳}/labels_lane/` — TuSimple 格式车道线
- `outputs/{时间戳}/labels_lane_bev/` — BEV 车道线
- `outputs/{时间戳}/lane_masks/` — 车道线分割 mask
- `outputs/{时间戳}/annotations_coco.json` — COCO 格式标注
- `outputs/{时间戳}/annotations_coco_bev.json` — BEV COCO 标注

---

## 3. 工程结构

```
├── main.py                          # 入口：连接 CARLA、生成场景、主循环
├── config.py                        # 所有可配置参数
├── CLAUDE.md                        # Claude Code 工程指引
│
├── carla_collect/                   # 核心采集模块
│   ├── __init__.py
│   ├── geometry.py                  # 相机内参、投影、通用几何工具
│   ├── path.py                      # 路缘路径生成 + PathManager
│   ├── lane.py                      # 车道线/路肩检测（图像 + 世界坐标）
│   ├── crosswalk.py                 # 斑马线预计算与投影
│   ├── vehicles.py                  # 停放车辆生成、静态地图车辆缓存
│   ├── annotation.py                # YOLO / VOC / TuSimple / Mask 标注保存
│   ├── debug.py                     # 路径调试可视化
│   └── ros2_bridge.py               # ROS2 rosbridge WebSocket 发布
│
└── perception_msgs/                 # ROS2 自定义消息包
    ├── CMakeLists.txt
    ├── package.xml
    └── msg/
        ├── Vec2.msg
        ├── SensorTimeStamp.msg
        ├── PredictionPoint.msg
        ├── DynamicSafetyArea.msg
        ├── DynamicObject.msg
        ├── DynamicObjects.msg
        ├── StaticObject.msg
        ├── StaticObjects.msg
        ├── VectorLine.msg
        ├── TopoNode.msg
        ├── TopoEdge.msg
        ├── TopoGraph.msg
        └── RoadStructure.msg
```

---

## 4. 配置项说明

所有可调参数集中在 `config.py`，分以下几类：

### 4.1 服务器连接

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `HOST` | `localhost` | CARLA 服务器地址 |
| `PORT` | `2000` | CARLA 服务器端口 |
| `TIMEOUT` | `10.0` | 连接超时（秒） |

### 4.2 相机参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `IMAGE_W` | `800` | 图像宽度（像素） |
| `IMAGE_H` | `600` | 图像高度（像素） |
| `FOV` | `90.0` | 前视相机视场角（度） |
| `CAMERA_Z` | `2.5` | 前视相机高度（米，相对于自车坐标系） |
| `BEV_Z` | `25.0` | BEV 相机高度（米，世界坐标） |
| `BEV_FOV` | `90.0` | BEV 相机视场角 |

### 4.3 场景配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `NUM_NPC` | `10` | NPC 车辆数量 |
| `NUM_PEDESTRIANS` | `10` | 行人数量 |
| `NUM_PARKED_VEHICLES` | `50` | 路边停放车辆数量 |
| `PARKING_INWARD_OFFSET` | `1.0` | 停放车辆向路肩内侧偏移距离（米） |
| `DETECT_RANGE` | `50.0` | 目标检测最远距离（米） |
| `MAX_FRAMES` | `1000` | 最大采集帧数（仅数据保存模式） |
| `DELTA_SECONDS` | `0.05` | 仿真步长（秒），即 20 FPS |

### 4.4 车道线参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `LANE_STEP` | `2.0` | 车道线采样步长（米） |
| `LANE_COUNT` | `30` | 前向采样点数 |
| `LANE_BACK_COUNT` | `8` | 后向采样点数 |
| `LANE_DRAW_COLORS` | `[(255,128,0), (0,255,255), (0,0,255)]` | 三条车道线的绘制颜色 |
| `H_SAMPLES` | `range(599, 199, -8)` | TuSimple 格式采样行 |

### 4.5 路径参数（在 `main.py` 中硬编码）

```python
path_manager = PathManager(
    carla_map,
    right_offset=-1.4,    # 路缘偏移（米，负值表示从最右侧车道向左偏移）
    step=1.0,             # 路径点间距（米）
    num_points=300,       # 每次生成的路径点数量
    extend_threshold=50   # 剩余点数低于此值时自动续路
)
```

### 4.6 输出目录

所有输出保存在 `outputs/{YYYYMMDD_HHMMSS}/` 下，各子目录在 `config.py` 中定义。`OUTPUT_DIR` 使用 `datetime.now()` 自动生成时间戳，如需指定输出目录可在此处修改。

---

## 5. 运行控制

### 5.1 键盘快捷键（显示窗口模式下）

| 按键 | 功能 |
|------|------|
| `Q` | 退出程序 |
| `L` | 在自车前方注入 S 形绕障测试局部路径（橙色圆点显示在 BEV 上） |
| `C` | 取消当前局部路径，立即切回全局路径 |

### 5.2 自车运动

自车自动沿预计算的路缘路径行驶（约 3 m/s），无需手动控制。运动逻辑在 `main.py` 主循环中的位姿控制部分（约第 537–561 行）：

```python
target_loc, ego_path_idx = path_manager.update(ego_tf)
# ... 计算 dx/dy，插值移动，平滑偏航 ...
```

### 5.3 局部路径注入

局部路径注入机制用于模拟规划模块的绕障/换道行为：

1. **手动注入**：按 `L` 键，在自车前方生成一段 S 形偏移路径
2. **ROS2 注入**：规划模块发布 `/planning/local_path`（`nav_msgs/msg/Path`），`ros2_bridge.py` 收到后调用 `path_manager.inject_local()`

局部路径走完后自动切回全局路径。

---

## 6. ROS2 话题协议

通过 rosbridge WebSocket（默认 ws://localhost:9090）发布/订阅。

### 6.1 发布话题（10Hz）

| 话题 | 消息类型 | 内容 | 对应函数 |
|------|---------|------|---------|
| `/perception/road_structure` | `perception_msgs/msg/RoadStructure` | 路肩、路沿、斑马线矢量线 | `_pub_road()` |
| `/perception/dynamic_objects` | `perception_msgs/msg/DynamicObjects` | 动态车辆 + 行人的位置、速度、朝向 | `_pub_dynamic()` |
| `/perception/static_objects` | `perception_msgs/msg/StaticObjects` | 地图静态车辆 + 停放车辆 + 斑马线区域 | `_pub_static()` |
| `/robotserver/route_info` | `geometry_msgs/msg/PoseArray` | 未来 50 个路径点（约 1Hz） | `_pub_route()` |
| `/localization/global_localization` | `geometry_msgs/msg/Pose` | 自车位姿（位置 + 四元数朝向） | `_pub_localization()` |
| `/visualization/bev_image` | `sensor_msgs/msg/Image` | 标注后的 BEV 图像（base64 编码） | `_pub_bev()` |

### 6.2 订阅话题

| 话题 | 消息类型 | 用途 | 处理函数 |
|------|---------|------|---------|
| `/planning/local_path` | `nav_msgs/msg/Path` | 接收规划模块的局部路径 | `_on_local_path()` |

### 6.3 枚举常量

参见 `ros2_bridge.py` 头部（约第 37–81 行）：
- `object_class`: `UNKNOWN=0, HUMAN=1, VEHICLE=2, CYCLIST=3, ...`
- `motion_state`: `UNKNOWN=0, STATIC=1, MOVING=2, STOPPED=3`
- `map_class`: `DIVIDER=0, BOUNDARY=1, PED_CROSSING=2`

---

## 7. 各模块详解与修改指南

### 7.1 `config.py` — 全局配置

**作用**：所有可调参数的唯一来源。

**修改场景**：

| 想做什么 | 修改哪里 |
|---------|---------|
| 改变相机分辨率 | `IMAGE_W`, `IMAGE_H` |
| 增减 NPC 车辆 | `NUM_NPC` |
| 调整检测距离 | `DETECT_RANGE` |
| 切换显示窗口 | `SHOW_WINDOW = True/False` |

---

### 7.2 `main.py` — 主入口 & 场景编排

**作用**：连接 CARLA、生成场景（自车、NPC、行人、停放车辆、相机）、主循环（位姿控制、图像采集、显示、ROS2 发布）。

**关键函数**：

| 函数/代码段 | 行号（约） | 说明 |
|------------|-----------|------|
| `_make_test_local_path()` | 55–98 | 生成 S 形绕障测试路径（按 L 键触发） |
| `main()` | 100+ | 主函数，包含全部初始化逻辑 |
| 自车生成 | 151–155 | 选择并生成自车 |
| NPC/行人/停放车辆生成 | 180–220 | 场景填充 |
| 相机挂载 | 223–243 | 前视 + BEV 相机 |
| 主循环（无限运行） | 488–738 | 当前启用的循环（不保存文件，仅显示 + ROS2） |
| 主循环（保存数据） | 281–478 | **被注释掉**，启用后可保存标注文件 |
| 位姿控制（PathManager） | 537–561 | 自车沿路径行驶 |
| 显示绘图 | 577–737 | 所有可视化标注绘制 |
| ROS2 发布 | 758–772 | 每帧调用 bridge.publish() |
| 清理 | 810–839 | actor 销毁、恢复异步模式 |

**修改场景**：

| 想做什么 | 修改哪里 |
|---------|---------|
| 更换自车车型 | `main.py` 第 152 行 `bp_lib.find('vehicle.micro.microlino')` |
| 调整自车速度 | `target_speed = 3.0`（第 548 行附近） |
| 改变路径跟踪行为 | `PathManager` 的参数（第 144 行附近） |
| 添加新的绘制元素 | 在 `if SHOW_WINDOW:` 块中添加 cv2 调用（第 577–737 行） |
| 切换到数据保存模式 | 取消注释第 281–478 行的旧循环，注释掉第 488 行开始的 while True |
| 添加新的 ROS2 话题 | 在 `ros2_bridge.py` 中添加 advertise 和 publish 方法，在 `bridge.publish()` 中调用 |
| 修改车辆速度输出 | 取消第 684–707 行的速度打印注释 |

---

### 7.3 `carla_collect/geometry.py` — 几何工具

**作用**：相机内参矩阵构建、世界坐标→像素投影、2D BBox 计算、Waypoint 工具函数。

**关键函数**：

| 函数 | 说明 | 修改场景 |
|------|------|---------|
| `build_K(w, h, fov)` | 构建相机内参矩阵 K | 一般不需要修改 |
| `world_to_img(loc, K, w2c)` | 世界坐标 → 像素坐标 (u, v, depth) | 如需改变坐标系转换逻辑 |
| `get_2d_bbox(npc, ego, camera, K, w2c)` | 计算 actor 的 2D 外接矩形 | 如需改变 BBox 过滤条件 |
| `_boundary_3d(wp, side, offset)` | 计算 waypoint 的左右边界 3D 坐标 | 如需调整路肩边界偏移逻辑 |
| `_find_rightmost_wp(wp)` | 向右遍历到最右侧可行驶车道 | 如需改变"最右侧"判断逻辑 |
| `get_vehicle_footprint_poly(actor, K, w2c, use_top)` | 车辆四角投影多边形 | 新增了 use_top 参数用于 BEV |
| `get_static_vehicle_footprint_poly(item, K, w2c, use_top)` | 静态车辆四角投影 | 与动态车辆对称实现 |

---

### 7.4 `carla_collect/path.py` — 路径系统

**作用**：路缘路径生成、路口随机方向选择、路径续路、PathManager（全局/局部路径切换）。

**关键函数**：

| 函数/类 | 说明 | 修改场景 |
|---------|------|---------|
| `build_road_edge_path()` | 生成路缘路径点，支持外部传入全局 waypoints 模式 和 自动前向探索模式 | 路径生成策略 |
| `_find_junction_path()` | 路口随机方向选择：2 个出口各 50%、3 个出口按 0.2/0.4/0.4 权重 | 改变路口方向选择策略 |
| `extend_road_edge_path()` | 剩余路径不足时自动续路 | 续路触发阈值和长度 |
| `PathManager` 类 | 全局路径管理器 |  |
| `PathManager.init()` | 初始化全局路径 |  |
| `PathManager.inject_local()` | 注入局部路径 |  |
| `PathManager.update()` | 每帧调用，返回目标点 | 路径跟踪行为 |
| `PathManager.cancel_local()` | 取消局部路径 |  |

**路口方向选择策略**（`_find_junction_path()`，第 186–248 行）：
- 仅 1 个出口：直走
- 2 个出口：各 50% 随机
- 3+ 个出口：直行 20%、左转 40%、右转 40%

若要修改此策略，调整第 225 行的 `weights=[0.2, 0.4, 0.4]`。

**PathManager 核心逻辑**（第 329–433 行）：
- `update()` 优先跟踪局部路径（如有）
- 局部路径走完自动切回全局
- 全局路径会自动续路

---

### 7.5 `carla_collect/lane.py` — 车道线/路肩检测

**作用**：从 CARLA 地图提取路肩边界线（road edge），处理路口贝塞尔平滑连接，支持图像坐标系和世界坐标系两种输出。

**关键函数**：

| 函数 | 说明 | 修改场景 |
|------|------|---------|
| `get_lane_lines()` | 图像坐标系车道线（前视/BEV 共用） | 车道线检测流程 |
| `get_lane_lines_world()` | 世界坐标系车道线（ROS2 road_structure 话题用） | 车道线输出格式 |
| `draw_lanes()` | 在图像上绘制车道线 | 车道线颜色、粗细 |
| `_get_global_road_edges()` | 图像版：提取全局路肩 + 路口平滑 + 出口延伸 | 路肩提取策略 |
| `_get_global_road_edges_world()` | 世界坐标版：同上 | 与图像版对应 |
| `_smooth_junction_road_edge()` | 图像版：路口贝塞尔弯角 | 弯角平滑参数 |
| `_smooth_junction_road_edge_world()` | 世界坐标版：路口贝塞尔弯角 | 弯角平滑参数 |
| `_get_straight_junction_edge()` | 图像版：丁字路口直行路肩 | 丁字路口处理 |
| `_get_straight_junction_edge_world()` | 世界坐标版：丁字路口直行路肩 | 丁字路口处理 |

**路肩检测工作原理**（`_get_global_road_edges()`）：
1. 在自车所在路段采前向 + 后向路肩点
2. 搜索前方和后方最近的路口
3. 对每个路口，遍历所有入口-出口对，筛选直行/右转出口
4. 出口之间用贝塞尔曲线平滑连接
5. 延伸出口路肩到 `LANE_COUNT` 个点

**重要**：该模块同时维护着**两套对称的实现**——图像版（`_global_road_edges`，返回 `(u,v,in_canvas)`）和世界坐标版（`_global_road_edges_world`，返回 `(x,y)`）。当修改其中一个时，另一套需要同步修改。

---

### 7.6 `carla_collect/crosswalk.py` — 斑马线

**作用**：将 CARLA 的原始斑马线顶点数组解析为闭合多边形、投影到图像、保存标注。

**关键函数**：

| 函数 | 说明 | 修改场景 |
|------|------|---------|
| `precompute_crosswalks(crosswalk_pts)` | 一次性解析所有斑马线多边形 | 一般不需要修改 |
| `get_crosswalk_lines()` | 生成斑马线中心采样线（供车道线模块用） | 采样密度、格式 |
| `get_crosswalk_polys()` | 投影斑马线多边形到图像 | 多边形过滤条件 |
| `get_crosswalk_bboxes()` | 计算斑马线 2D BBox | BBox 过滤条件 |
| `draw_crosswalk_polys()` | 在图像上绘制斑马线 | 颜色、粗细 |
| `save_crosswalk_polys()` | 保存为 COCO segmentation 格式 | 保存格式 |

---

### 7.7 `carla_collect/vehicles.py` — 车辆处理

**作用**：路边停放车辆生成、地图静态车辆预缓存与帧内投影。

**关键函数**：

| 函数 | 说明 | 修改场景 |
|------|------|---------|
| `spawn_parked_vehicles()` | 在路肩边生成停放车辆 | 停放密度、位置偏移 |
| `precompute_static_vehicles()` | 预缓存地图级静态车辆包围盒，过滤掉行车道上的车 | 过滤条件（尺寸、距离） |
| `get_static_vehicle_bboxes()` | 帧内计算静态车辆的 2D BBox | BBox 过滤、与动态车去重 |
| `get_static_vehicle_footprint_polys()` | 帧内计算静态车辆的地面四角多边形 | 多边形生成、底点选择 |

**静态车辆过滤**（`precompute_static_vehicles()`，第 64–136 行）：
1. 通过 `carla.CityObjectLabel` 获取所有地图静态车辆包围盒
2. 尺寸过滤：`0.5 <= extent.x <= 6.5` 等
3. 纵横比过滤：`max/min >= 1.15`（排除正方形物体）
4. 与行驶车道距离 > 2m（排除行车道上的动态车地图残留）
5. 与道路网络距离 < 6m（排除建筑内物体）

---

### 7.8 `carla_collect/annotation.py` — 标注保存

**作用**：将检测结果保存为多种标准格式。

**关键函数**：

| 函数 | 输出格式 | 说明 |
|------|---------|------|
| `save_yolo()` | `.txt`（YOLO） | 归一化中心坐标 + 宽高 |
| `save_voc_xml()` | `.xml`（Pascal VOC） | XML 格式包围盒 |
| `save_lane_json()` | `.json`（TuSimple） | 车道线等间隔采样 |
| `save_lane_mask()` | `.png`（灰度 mask） | 像素值 = lane_id |

**修改场景**：

| 想做什么 | 修改哪里 |
|---------|---------|
| 增加新类别 | 各函数中的类别映射字典 |
| 改变 TuSimple 采样行 | `config.py` 中的 `H_SAMPLES` |
| 修改标注格式 | 对应 save 函数 |

---

### 7.9 `carla_collect/debug.py` — 调试可视化

**作用**：路径调试图和 BEV 路径叠加。

**关键函数**：

| 函数 | 说明 | 修改场景 |
|------|------|---------|
| `save_path_debug_image()` | 保存路径 CSV 和俯视 2D 图 | 图表样式、CSV 格式 |
| `draw_path_on_bev()` | 在 BEV 图上叠加路径点（已走过的灰色、未走过的橙色、当前点绿色） | 显示样式、lookahead/lookback 距离 |

---

### 7.10 `carla_collect/ros2_bridge.py` — ROS2 通信

**作用**：通过 rosbridge WebSocket 协议发布/订阅 ROS2 话题。

**架构**：

- `_RosbridgeWS` 类（第 87–171 行）：底层 WebSocket 封装，包含 `advertise()`, `publish()`, `subscribe()`, `_recv_loop()` 接收线程
- `PerceptionBridge` 类（第 177–541 行）：高层接口，每帧调用 `publish()` 发布所有话题

**关键函数**：

| 函数 | 说明 | 修改场景 |
|------|------|---------|
| `__init__()` | 连接 rosbridge、advertise 所有话题、订阅 `/planning/local_path` | 添加/删除话题 |
| `publish()` | 每帧入口，依次调用各 `_pub_*` 方法 | 发布频率、错误处理 |
| `_pub_road()` | 发布路肩 lane 为 `VectorLine[]` | 矢量线格式 |
| `_pub_dynamic()` | 发布动态目标 | 目标过滤条件 |
| `_pub_static()` | 发布静态目标（车辆 + 斑马线） | 静态目标过滤条件 |
| `_pub_route()` | 发布剩余路径点（约 1Hz） | 路径点数量 |
| `_pub_localization()` | 发布自车位姿 | 位姿格式 |
| `_pub_bev()` | 发布 BEV 图像（base64） | 图像编码格式 |
| `_on_local_path()` | 收到局部路径后的回调 | 路径解析逻辑 |

**修改场景**：

| 想做什么 | 修改哪里 |
|---------|---------|
| 添加新的话题发布 | 在 `__init__` 中 `ws.advertise()`，添加 `_pub_xxx()` 方法，在 `publish()` 中调用 |
| 调整发布频率 | 修改 `_ROUTE_PUB_INTERVAL`（第 79 行）或发布逻辑 |
| 修改动态目标速度估算 | `_actor_to_dynamic()` 函数中 `prev_positions` 逻辑（第 555–624 行） |

**速度稳定处理**：当 CARLA 报告的车辆速度为 0 但位置发生变化时（常见于 `set_simulate_physics(False)` 的车辆），`_actor_to_dynamic()` 通过前后帧位置差分计算速度（第 566–576 行）。

---

### 7.11 `perception_msgs/` — ROS2 自定义消息

**作用**：定义了感知协议的 13 个消息类型。

**编译方式**（需在 ROS2 Jazzy 工作空间中，先退出 conda 环境）：

```bash
conda deactivate
cd ~/ros2_ws
cp -r /path/to/perception_msgs src/
colcon build --packages-select perception_msgs
source install/setup.bash
```

**消息层级**：

```
RoadStructure
├── Header
├── SensorTimeStamp[]
├── uint8 coordinate
├── VectorLine[]     ← 矢量线（路肩、路沿、斑马线）
│   ├── id
│   ├── map_class (DIVIDER/BOUNDARY/PED_CROSSING)
│   ├── Vec2[] polyline_points
│   └── float32 score
└── TopoGraph        ← 拓扑图（预留）
    ├── TopoNode[]
    └── TopoEdge[]

DynamicObjects
└── DynamicObject[]
    ├── Header, track_id, object_class, motion_state, confidence
    ├── Pose, Vector3 size, Twist velocity
    ├── source (LIDAR/CAMERA/RADAR/FUSION)
    └── is_on_ground, ground_distance

StaticObjects
└── StaticObject[]
    ├── id, class_id (CROSSWALK/VEHICLE), confidence
    ├── coordinate, position, orientation, scale
    ├── Vec2[] polygon
    └── traversability (TRAVERSABLE/NOT_TRAVERSABLE)
```

---

## 8. 常见修改场景

### 8.1 更换自车车型

修改 `main.py` 第 152 行：
```python
ego_bp = bp_lib.find('vehicle.tesla.model3')  # 替换为你想要的车型
```

### 8.2 调整自车行驶速度

修改 `main.py` 第 548 行附近的 `target_speed` 值。

### 8.3 改变路口选择策略

修改 `carla_collect/path.py` 第 225 行：
```python
direction = random.choices(
    ['straight', 'left', 'right'],
    weights=[0.2, 0.4, 0.4]  # ← 修改这里的权重
)[0]
```

### 8.4 添加新的显示元素

在 `main.py` 的 `if SHOW_WINDOW:` 块中（约第 577–737 行）添加 `cv2` 绘制调用。

### 8.5 切换到标注保存模式

1. 取消注释 `main.py` 第 281–478 行（被注释的旧主循环）
2. 注释掉第 488 行开始的 `while True` 无限循环
3. 在 `config.py` 中调整 `MAX_FRAMES`
4. 恢复 `main.py` 第 776–807 行的 `finally` 块中的 COCO 保存代码

### 8.6 修改静态车辆过滤条件

在 `carla_collect/vehicles.py` 的 `precompute_static_vehicles()` 中调整第 94–116 行的过滤参数（尺寸范围、纵横比阈值、到车道距离）。

### 8.7 添加新的 ROS2 发布话题

1. 在 `perception_msgs/msg/` 中定义新 `.msg` 文件（如有需要）
2. 在 `perception_msgs/CMakeLists.txt` 中注册新消息
3. 在 `ros2_bridge.py` 的 `__init__` 中 `ws.advertise()`
4. 添加 `_pub_xxx()` 方法
5. 在 `publish()` 方法中调用

---

## 9. Mock Planner 局部路径规划节点

`mock_planner_10hz.py` — 一个独立的 ROS2 Jazzy 节点，模拟规划模块，实时检测前方障碍并生成绕障路径注入给主工程的 `PathManager`。

### 9.1 文件位置

```
├── ~/ros2_ws/scripts/mock_planner_10hz.py        # 独立 ROS2 节点（不依赖 CARLA Python API）
```

### 9.2 工作原理

```
┌─────────────────────────┐      /perception/static_objects       ┌──────────────────┐
│                         │      /perception/dynamic_objects      │                  │
│  carla_collect 管线     │ ──────────────────────────────────→  │  Mock Planner    │
│  (ros2_bridge.py)       │      /localization/global_localization│  (10Hz loop)     │
│                         │      /robotserver/route_info          │                  │
│                         │ ←──────────────────────────────────  │                  │
│  PathManager            │      /planning/local_path             │                  │
│  (路径切换/跟踪)         │                                      └──────────────────┘
└─────────────────────────┘
```

- Mock Planner 通过 ROS2 订阅感知管线发布的动态目标、静态目标、自车位姿和全局路径
- 每 100ms（10Hz）检测全局路径前方是否有障碍物
- 检测到障碍时生成一条正弦弧线绕障路径，发布到 `/planning/local_path`
- `ros2_bridge.py` 收到该话题后调用 `path_manager.inject_local()` 注入局部路径
- Planner 侧自行维护索引，只发布未走过的剩余路径点，不重发已走部分
- 剩余路径碰到新障碍 → 立即重规划；路径走完且障碍已过 → 切回全局

### 9.3 订阅 & 发布

| 方向 | 话题 | 消息类型 | 用途 |
|------|------|---------|------|
| 订阅 | `/localization/global_localization` | `geometry_msgs/Pose` | 自车位姿 |
| 订阅 | `/robotserver/route_info` | `geometry_msgs/PoseArray` | 全局路径点 |
| 订阅 | `/perception/dynamic_objects` | `perception_msgs/DynamicObjects` | 动态障碍（过滤停车的车辆） |
| 订阅 | `/perception/static_objects` | `perception_msgs/StaticObjects` | 静态障碍（过滤停放车辆） |
| 发布 | `/planning/local_path` | `nav_msgs/Path` | 绕障局部路径 |

### 9.4 运行方式

```bash
# 务必先退出 conda 环境，加载 ROS2 Jazzy
conda deactivate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash    # 如果编译了 perception_msgs

python3 mock_planner_10hz.py
```

确保 `main.py` 和 `mock_planner_10hz.py` **同时运行**，且 rosbridge 已启动。

### 9.5 可调参数（脚本头部）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `LOOK_AHEAD_M` | `8.0` | 前方障碍检测距离（米） |
| `OBSTACLE_R_M` | `1.5` | 障碍物安全半径（米） |
| `SAFETY_MARGIN` | `0.5` | 额外安全余量（米） |
| `LOCAL_PATH_LEN` | `16.0` | 绕障路径总长度（米） |
| `LOCAL_PATH_STEP` | `0.5` | 路径点间距（米） |
| `WAYPOINT_REACH_DIST` | `1.5` | 到达判定距离（米，planner 推进索引用） |

### 9.6 关键函数

| 函数 | 说明 | 修改场景 |
|------|------|---------|
| `_check_and_plan()` | 10Hz 主循环：检测障碍、决定是否绕障、重规划 | 规划策略 |
| `_start_new_path()` | 生成并发布新路径，重置索引 | 路径生成流程 |
| `_gen_local_path()` | 正弦弧线绕障路径生成器，根据横向距离计算偏移量 | 绕障曲线形状 |
| `_path_hits_obstacle()` | 检查路径点序列是否与障碍碰撞 | 碰撞检测阈值 |
| `_find_blocking()` | 沿全局路径搜索阻塞障碍 | 阻塞判定逻辑 |
| `_is_cleared()` | 判断障碍物是否已在自车身后 | 绕过判定逻辑 |

### 9.7 绕障路径生成逻辑（`_gen_local_path()`）

1. 遍历障碍物，对每个障碍计算到路径中心线的横向距离 `lft_d`
2. 若 `lft_d >= safe_r`（障碍不挡路），跳过
3. 否则计算所需偏移量 `needed = safe_r - lft_d`
4. 取所有障碍的最大需求偏移，上限 2.5m（约一个车道宽）
5. 生成 `LOCAL_PATH_LEN` 长的正弦弧线路径

### 9.8 状态机

```
     ┌──────────┐
     │ 正常跟踪  │ ←── 无阻塞 → 不发路径
     │ 全局路径   │
     └────┬─────┘
          │ 检测到前方障碍
          ▼
     ┌──────────┐
     │ 执行绕障  │
     │ 局部路径   │ ←── 每帧推进索引 + 检查碰撞
     └────┬─────┘
          │
     ┌────┴────┐
     │ 路径走完  │
     │ 障碍在身后? │
     └────┬─────┘
     ┌────┴────┐
     │ 是 → 切回全局 │
     │ 否 → 重新规划  │
     └─────────┘
```
