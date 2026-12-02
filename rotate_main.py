
import json
import math

import tool_config as cfg


MODE = "run"

INPUT_PATH = "vision/outputs/pose/pose_result.json"


# 白板放置高度，核实后填写
PLACE_Z_MM = 25

# 纯姿态运动速度，核实本机接口后填写低速值
ROTATION_SPEED = 30

# 首次实验限制旋转角度
MAX_ROTATION_DEG = 50.0


def main():

    # 1. 读取视觉姿态结果
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        result = json.load(f)

    pick_xy = result["pick_xy"]

    delta = result["delta_robot_deg"]

    PLACE_XY = result["place_xy"]

    print("抓取坐标：", pick_xy)
    print("放置坐标：", PLACE_XY)
    print("机器人旋转量：", delta)

    if MODE == "preview":
        print("预览完成，机械臂未运动")
        return

    if MODE not in ["empty", "run"]:
        raise ValueError("运行模式设置错误")

    # 2. 检查实验参数
    if result["shape"] != "Z":
        raise ValueError("本次仅支持Z型方块")

    if not math.isfinite(delta):
        raise ValueError("旋转角度无效")

    if abs(delta) > MAX_ROTATION_DEG:
        raise ValueError("首次实验旋转角度过大")

    transfer_z = cfg.TRANSFER_Z_MM

    if transfer_z is None or not math.isfinite(transfer_z):
        raise ValueError("请确认安全搬运高度")

    if ROTATION_SPEED is None:
        raise ValueError("请先填写经过核实的低速旋转参数")

    if not math.isfinite(ROTATION_SPEED) or ROTATION_SPEED <= 0:
        raise ValueError("旋转速度无效")

    if MODE == "run":

        if PLACE_XY is None or len(PLACE_XY) != 2:
            raise ValueError("请填写实测放置XY")

        if len(pick_xy) != 2:
            raise ValueError("抓取坐标无效")

        if not all(math.isfinite(v) for v in pick_xy + PLACE_XY):
            raise ValueError("抓放坐标无效")

        if PLACE_Z_MM is None or not math.isfinite(PLACE_Z_MM):
            raise ValueError("请填写实测放置高度")

        if transfer_z <= max(cfg.CONTACT_TCP_Z_MM, PLACE_Z_MM) + 10:
            raise ValueError("搬运高度过低")

    # 只在实机模式下导入机器人控制模块
    from motion.robot_motion import RobotMotion
    from grasp.vacuum_control import VacuumControl
    from grasp.rotate_pick_place import (
        rotate_tcp,
        rotate_pick_and_place
    )

    robot = RobotMotion()

    try:

        state = robot.read_state()
        robot.check_state(state)

        if state.pose[2] < transfer_z - 0.5:
            raise RuntimeError("当前TCP高度过低")

        vacuum = VacuumControl(robot.node)

        rotate_pick_and_place(
                robot,
                vacuum,
                pick_xy,
                PLACE_XY,
                delta,
                transfer_z,
                PLACE_Z_MM,
                ROTATION_SPEED
            )

    finally:
        robot.close()


if __name__ == "__main__":
    main()
