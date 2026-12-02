
import math
import time

import rclpy
from xarm_msgs.msg import RobotMsg
from xarm_msgs.srv import MoveCartesian

import tool_config as cfg


# 默认禁止最后的接触动作
CONTACT_APPROVED = True


class RobotMotion:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("tetris_robot_motion")
        self.latest_state = None

        self.sub = self.node.create_subscription(
            RobotMsg,
            "/xarm/robot_states",
            self._state_callback,
            10
        )

        self.client = self.node.create_client(
            MoveCartesian,
            "/xarm/set_position"
        )

    def _state_callback(self, msg):
        """ROS 2 收到机器人状态后自动调用。"""
        self.latest_state = msg

    def read_state(self):
        """读取一条新收到的机器人状态。"""
        self.latest_state = None
        deadline = time.monotonic() + 5.0

        while self.latest_state is None:
            if time.monotonic() > deadline:
                raise RuntimeError("读取机械臂状态超时")

            rclpy.spin_once(self.node, timeout_sec=0.2)

        return self.latest_state

    def check_state(self, msg):
        """运动前检查模式、状态、错误和 TCP。"""
        if msg.err != 0:
            raise RuntimeError(f"机械臂错误码：{msg.err}")

        if msg.mode != 0 or msg.state != 2:
            raise RuntimeError(
            f"机械臂状态不满足运动条件："
            f"mode={msg.mode}, state={msg.state}, "
            f"err={msg.err}, warn={msg.warn}"
    )

        if msg.cmdnum != 0:
            raise RuntimeError("控制器仍有未执行完的指令")

        if len(msg.pose) != 6 or len(msg.offset) != 6:
            raise RuntimeError("机器人位姿数据不完整")

        if abs(abs(msg.offset[2]) - cfg.TCP_OFFSET_MM) > 1.0:
            raise RuntimeError("TCP Z Offset 与 85.4 mm 不一致")

        if abs(msg.offset[0]) > 1.0 or abs(msg.offset[1]) > 1.0:
            raise RuntimeError("TCP 存在未核实的 XY 偏移")

    def move_to(self, target_pose, label, speed=50.0):
        """执行一次经人工确认的 TCP 直线运动。"""

        msg = self.read_state()
        self.check_state(msg)

        current_pose = list(msg.pose)

        print(f"\n准备执行:{label}")
        print("当前位置：", [round(v, 2) for v in current_pose])
        print("目标位置：", [round(v, 2) for v in target_pose])
        print(f"TCP 速度：{speed} mm/s")

        # 防止等待人工确认期间机械臂位置变化
        now = self.read_state()
        self.check_state(now)

        for i in range(6):
            tolerance = 1.0 if i < 3 else 0.02
            if abs(now.pose[i] - current_pose[i]) > tolerance:
                raise RuntimeError("机械臂位置已变化，取消本次运动")

        if not self.client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("没有找到 /xarm/set_position")

        # ⭐⭐⭐ 构造实际运动服务请求
        request = MoveCartesian.Request()

        request.pose = [float(v) for v in target_pose]
        request.speed = float(speed)
        request.acc = 150.0
        request.mvtime = 0.0
        request.wait = True
        request.timeout = 120.0
        request.radius = -1.0

        # 明确只请求直线规划，不自动切换为关节规划
        if hasattr(request, "motion_type"):
            request.motion_type = 0

        future = self.client.call_async(request)

        rclpy.spin_until_future_complete(
            self.node, future, timeout_sec=125.0
        )

        if not future.done():
            raise RuntimeError(
                "运动请求超时，实际状态未知；"
                "请先检查实机，不要直接重试"
            )

        response = future.result()

        if response is None or response.ret != 0:
            raise RuntimeError(
                f"机械臂运动失败：{response}"
            )

        actual = self.read_state()

        for i in range(3):
            if abs(actual.pose[i] - target_pose[i]) > 2.0:
                raise RuntimeError("末端位置偏差超出检查阈值")

        print(f"[完成] {label}")

    def move_above(self, robot_x, robot_y):
        """视觉目标 XY → 方块上方 30 mm。"""

        state = self.read_state()
        self.check_state(state)

        current = list(state.pose)

        z_above = (
            cfg.CONTACT_TCP_Z_MM + cfg.CLEARANCE_MM
        )

        print(f"\n视觉目标 XY:({robot_x:.2f}, {robot_y:.2f})")
        print(f"方块上方候选 Z:{z_above:.2f} mm")
        print("当前 TCP 姿态(rad):", current[3:6])

        # 只允许从已确认的较高观察位置开始
        if current[2] < z_above + 80.0:
            raise RuntimeError(
                "当前高度不足以作为本次高处平移起点，"
                "请先通过已验证的路径回到安全观察位姿"
            )

        # ⭐⭐⭐ 第一段：维持当前 Z 和姿态，平移至目标 XY
        high_target = list(current)
        high_target[0] = float(robot_x)
        high_target[1] = float(robot_y)

        # ⭐⭐⭐ 第二段：在目标 XY 正上方，沿 Z 下降
        above_target = list(high_target)
        above_target[2] = float(z_above)

        print("\n第一段:高处平移 XY")
        print("第二段：在目标 XY 处下降到候选 Z")
        print("注意：程序不提供环境碰撞检测。")

        self.move_to(high_target, "高处对准蓝色方块", 30.0)

        print("\n请现场检查吸盘是否真正处于目标正上方。")

        self.move_to(
            above_target,
            "下降到方块上方 30 mm",
            30.0
        )

    def approach_surface(self, robot_x, robot_y):
        """从方块上方30mm连续直线下降到接触前2mm。"""

        state = self.read_state()
        self.check_state(state)

        pose = list(state.pose)

        # 检查当前XY是否对准视觉目标
        if math.hypot(
            pose[0] - robot_x,
            pose[1] - robot_y
        ) > 2.0:
            raise RuntimeError("TCP XY未对准方块中心")

        # 计算目标高度
        z_above = cfg.CONTACT_TCP_Z_MM + cfg.CLEARANCE_MM

        # 必须先位于方块上方30mm
        if abs(pose[2] - z_above) > 1.0:
            raise RuntimeError("当前不在方块上方30mm位置")

        # 保持X、Y和姿态不变，只修改Z
        target = list(pose)
        target[2] = cfg.CONTACT_TCP_Z_MM

        # 只发送一次直线运动请求
        self.move_to(
            target,
            "连续下降到接触",
            speed=25.0
        )

    def close(self):
        self.node.destroy_node()
        rclpy.shutdown()
