import os
# ===== 视觉模块 =====
from vision.vision_detect import detect_blue
from vision.coordinate_transform import pixel_to_table_mm
from vision.table_to_robot import table_to_robot_xy

# ===== 运动模块 =====
from motion.robot_motion import RobotMotion

# ===== 抓取模块 =====
from grasp.pick_place import pick_and_place, validate_config

# ===== 全局配置 =====
import tool_config as cfg


IMAGE_PATH = "vision/images/calibration_photo.jpg"

# preview：只识别和计算坐标
# run：执行完整的单次抓放任务
RUN_MODE = "preview"


def main():
    robot = RobotMotion()
    robot.move_to(cfg.TAKE_PHOTO,"移动到拍照位置",speed=40.0)

    # 1. 视觉识别蓝色方块
    u, v, width, height = detect_blue(IMAGE_PATH)

    print(f"方块像素坐标：({u}, {v})")

    # 2. 像素坐标转换为台面坐标
    x_mm, y_mm = pixel_to_table_mm(
        u, v, width, height
    )

    print(f"台面坐标：({x_mm:.2f}, {y_mm:.2f}) mm")

    # 3. 台面坐标转换为机械臂基坐标
    robot_x, robot_y = table_to_robot_xy(x_mm, y_mm)

    print(f"机械臂基坐标：({robot_x:.2f}, {robot_y:.2f}) mm")

    # 计算方块上方的目标高度
    z_above = cfg.CONTACT_TCP_Z_MM + cfg.CLEARANCE_MM

    print(f"悬停高度：{z_above:.2f} mm")


    # 5. 检查ROS 2环境和抓放参数
    if os.environ.get("ROS_DOMAIN_ID") != "71":
        raise RuntimeError("请检查ROS_DOMAIN_ID")

    validate_config()

    # 创建机械臂控制对象
    robot = RobotMotion()

    try:

        # 6. 移动到蓝色方块上方30mm
        robot.move_above(robot_x, robot_y)

        # 7. 连续下降至接触前位置
        robot.approach_surface(robot_x, robot_y)

        # 9. 吸取、抬升、搬运、放置、释放
        pick_and_place(robot, robot_x, robot_y)

    finally:
        # 关闭ROS 2节点，不自动改变吸盘状态
        robot.close()


if __name__ == "__main__":
    main()
