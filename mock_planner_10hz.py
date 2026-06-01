"""
mock_planner.py —— 局部规划模拟节点

订阅:
  /localization/global_localization  geometry_msgs/Pose
  /robotserver/route_info            geometry_msgs/PoseArray
  /perception/dynamic_objects        perception_msgs/DynamicObjects
  /perception/static_objects         perception_msgs/StaticObjects

发布:
  /planning/local_path               nav_msgs/Path

逻辑:
  - 检测前方障碍 → 计算最大偏移量 → 生成单弧绕障路径
  - 10Hz 发布剩余未走完的点（planner侧推进索引，不重发走过的点）
  - 每帧检查剩余路径是否碰到新障碍 → 立即重规划
  - 路径走完 → dot product 判断障碍是否在身后 → 切回全局或重规划

运行方式（不激活 conda）:
  source /opt/ros/jazzy/setup.bash
  source ~/ros2_ws/install/setup.bash
  python3 mock_planner.py
"""

import math
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from nav_msgs.msg import Path
from perception_msgs.msg import DynamicObjects, StaticObjects

# ── 参数 ──────────────────────────────────────────────────────────────────────
LOOK_AHEAD_M        = 8.0   # 前方障碍检测距离（米）
OBSTACLE_R_M        =  1.5   # 障碍物安全半径（米）
SAFETY_MARGIN       =  0.5   # 额外安全余量（米）
LOCAL_PATH_LEN      = 16.0   # 绕障路径总长（米）
LOCAL_PATH_STEP     =  0.5   # 路径点间距（米）
WAYPOINT_REACH_DIST =  1.5   # 到达判定距离（米）


class MockPlanner(Node):

    def __init__(self):
        super().__init__('mock_planner')

        self.create_subscription(Pose,
            '/localization/global_localization', self._on_pose, 10)
        self.create_subscription(PoseArray,
            '/robotserver/route_info', self._on_route, 10)
        self.create_subscription(DynamicObjects,
            '/perception/dynamic_objects', self._on_dynamic, 10)
        self.create_subscription(StaticObjects,
            '/perception/static_objects', self._on_static, 10)

        self._pub = self.create_publisher(Path, '/planning/local_path', 10)
        self.create_timer(0.1, self._check_and_plan)   # 10Hz

        self._ego_pose         = None
        self._route            = []
        self._static_obstacles = []
        self._dynamic_stopped  = []

        # 路径状态
        self._full_path = []    # 完整绕障路径 [(x,y),...]
        self._path_idx  = 0     # planner侧已推进的索引（不发已走过的点）
        self._avoiding  = False

        self.get_logger().info("MockPlanner 已启动")

    # ── 话题回调 ──────────────────────────────────────────────────────────────

    def _on_pose(self, msg: Pose):
        self._ego_pose = msg

    def _on_route(self, msg: PoseArray):
        self._route = [(p.position.x, p.position.y) for p in msg.poses]

    def _on_static(self, msg: StaticObjects):
        self._static_obstacles = [
            (o.position.x, o.position.y)
            for o in msg.static_objects
            if o.class_id == 3   # 停放车辆
        ]

    def _on_dynamic(self, msg: DynamicObjects):
        self._dynamic_stopped = [
            (o.pose.position.x, o.pose.position.y)
            for o in msg.dynamic_objects
            if o.object_class == 2 and o.motion_state == 3   # VEHICLE+STOPPED
        ]

    # ── 主逻辑（10Hz）────────────────────────────────────────────────────────

    def _check_and_plan(self):
        if self._ego_pose is None or not self._route:
            return

        ex  = self._ego_pose.position.x
        ey  = self._ego_pose.position.y
        q   = self._ego_pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

        all_obs = self._static_obstacles + self._dynamic_stopped

        # ── 正在执行绕障路径 ──────────────────────────────────────
        if self._avoiding:

            # planner侧推进索引：跳过自车已到达的点
            while self._path_idx < len(self._full_path):
                px, py = self._full_path[self._path_idx]
                if math.hypot(px - ex, py - ey) < WAYPOINT_REACH_DIST:
                    self._path_idx += 1
                else:
                    break

            remaining = self._full_path[self._path_idx:]

            # 剩余路径碰到新障碍 → 立即重规划
            if remaining and self._path_hits_obstacle(remaining, all_obs):
                self.get_logger().info(
                    "[MockPlanner] 剩余路径碰到新障碍，重新规划")
                self._start_new_path(ex, ey, yaw, all_obs)
                return

            # 还有剩余点 → 只发剩余点，不重发走过的
            if remaining:
                self._publish_path(remaining)
                return

            # 路径走完 → 判断障碍是否已在身后
            if self._is_cleared(ex, ey, yaw, all_obs):
                self._avoiding  = False
                self._full_path = []
                self._path_idx  = 0
                self.get_logger().info(
                    "[MockPlanner] 障碍已在身后，切回全局路径")
            else:
                self.get_logger().info(
                    "[MockPlanner] 障碍仍在前方，重新规划")
                self._start_new_path(ex, ey, yaw, all_obs)
            return

        # ── 未在绕障：检测前方全局路径上是否有障碍 ──────────────
        if self._find_blocking(ex, ey, yaw, all_obs) is None:
            return

        self.get_logger().info("[MockPlanner] 检测到前方障碍，生成绕障路径")
        self._start_new_path(ex, ey, yaw, all_obs)

    # ── 工具方法 ──────────────────────────────────────────────────────────────

    def _start_new_path(self, ex, ey, yaw, all_obs):
        """生成新路径并发布，重置索引"""
        path = self._gen_local_path(ex, ey, yaw, all_obs)
        if not path:
            self.get_logger().warn("[MockPlanner] 路径生成失败（无需偏移）")
            return
        self._full_path = path
        self._path_idx  = 0
        self._avoiding  = True
        self._publish_path(path)
        self.get_logger().info(f"[MockPlanner] 新路径 {len(path)} 点已发布")

    def _gen_local_path(self, ex, ey, yaw, all_obs):
        fwd_x =  math.cos(yaw)
        fwd_y =  math.sin(yaw)
        lft_x =  math.sin(yaw)
        lft_y = -math.cos(yaw)

        safe_r     = OBSTACLE_R_M + SAFETY_MARGIN
        max_offset = 0.0

        for ox, oy in all_obs:
            dx    = ox - ex
            dy    = oy - ey
            fwd_d = dx * fwd_x + dy * fwd_y
            if fwd_d <= 0 or fwd_d > LOOK_AHEAD_M:
                    continue

            lft_d = dx * lft_x + dy * lft_y

                # ── 关键修改：先算障碍物到路径中心线的横向距离 ──────────
                # 如果横向距离已经 >= safe_r，说明这个障碍不挡路，不需要偏移
            if lft_d >= safe_r:
                 continue

                # 只需要偏移到刚好清过障碍物边缘
                # needed = 需要的偏移 = safe_r - 当前横向距离
                # 但如果障碍在右侧（lft_d < 0），要考虑到右侧也有距离
            needed = safe_r - lft_d
            if needed > max_offset:
                max_offset = needed

            # 限制最大偏移，不超过一个车道宽
            max_offset = min(max_offset, 2.5)

            if max_offset <= 0:
                return []

            self.get_logger().info(f"[MockPlanner] 偏移量={max_offset:.2f}m")

            pts   = []
            steps = int(LOCAL_PATH_LEN / LOCAL_PATH_STEP)
            for i in range(steps):
                dist  = (i + 1) * LOCAL_PATH_STEP
                ratio = dist / LOCAL_PATH_LEN
                side  = max_offset * math.sin(ratio * math.pi)
                pts.append((
                    ex + fwd_x * dist + lft_x * side,
                    ey + fwd_y * dist + lft_y * side,
                ))
            return pts

    def _path_hits_obstacle(self, path_pts, obstacles):
        """检查路径点序列是否与障碍物碰撞"""
        safe_r = OBSTACLE_R_M + SAFETY_MARGIN
        for px, py in path_pts:
            for ox, oy in obstacles:
                if math.hypot(ox - px, oy - py) < safe_r:
                    return True
        return False

    def _find_blocking(self, ex, ey, yaw, obstacles):
        """检测全局路径前方是否有障碍，返回第一个阻塞障碍坐标"""
        if not obstacles:
            return None
        for rx, ry in self._route:
            dx  = rx - ex
            dy  = ry - ey
            d   = math.hypot(dx, dy)
            dot = dx * math.cos(yaw) + dy * math.sin(yaw)
            if dot <= 0 or d > LOOK_AHEAD_M:
                continue
            for ox, oy in obstacles:
                if math.hypot(ox - rx, oy - ry) < OBSTACLE_R_M:
                    return (ox, oy)
        return None

    def _is_cleared(self, ex, ey, yaw, obstacles):
        """所有近处障碍物的 dot product < 0（在身后）才算绕过"""
        for ox, oy in obstacles:
            dx = ox - ex
            dy = oy - ey
            d  = math.hypot(dx, dy)
            if d > LOOK_AHEAD_M * 1.5:
                continue
            dot = dx * math.cos(yaw) + dy * math.sin(yaw)
            if dot > 0:
                return False
        return True

    def _publish_path(self, pts):
        """发布路径点列表"""
        msg             = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp    = self.get_clock().now().to_msg()
        for px, py in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(px)
            ps.pose.position.y = float(py)
            ps.pose.position.z = 0.0
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self._pub.publish(msg)


def main():
    rclpy.init()
    node = MockPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()