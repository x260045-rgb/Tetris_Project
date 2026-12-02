
import time
import math

import tool_config as cfg
from strategy import board_config as board


def move_checked(robot, pose, label, speed):
    """执行直线运动，并检查实际到达位置。"""

    robot.check_state(robot.read_state())

    robot.move_to(pose, label, speed=speed)

    state = robot.read_state()
    robot.check_state(state)

    dx = state.pose[0] - pose[0]
    dy = state.pose[1] - pose[1]
    dz = state.pose[2] - pose[2]

    error = math.sqrt(dx**2 + dy**2 + dz**2)

    if error > 0.5:
        raise RuntimeError(
            f"{label}未准确到达目标，误差{error:.2f}mm"
        )


def execute_task(robot, vacuum, task, orientation):
    """完成一个方块的抓取、搬运和放置。"""

    # 1. 获取当前任务的抓取和放置坐标
    pick_x, pick_y = task["pick_xy"]
    place_x, place_y = task["place_xy"]

    pick_z = cfg.CONTACT_TCP_Z_MM
    place_z = board.PLACE_Z_MM
    transfer_z = cfg.TRANSFER_Z_MM

    # 2. 构造各个阶段的目标位姿
    pick_above = [
        pick_x, pick_y, transfer_z
    ] + orientation

    pick_near = [
        pick_x, pick_y, pick_z + 2.0
    ] + orientation

    pick_pose = [
        pick_x, pick_y, pick_z
    ] + orientation

    place_above = [
        place_x, place_y, transfer_z
    ] + orientation

    place_near = [
        place_x, place_y, place_z + 2.0
    ] + orientation

    place_pose = [
        place_x, place_y, place_z
    ] + orientation

    # 3. 获取当前真实机械臂位置
    state = robot.read_state()
    robot.check_state(state)

    current_z = state.pose[2]

    if current_z < transfer_z - 0.5:
        raise RuntimeError("当前位姿不在安全过渡高度")

    # 4. 第一次可能从高处观察位姿出发
    # 后续任务则直接从搬运高度出发
    transit_pose = [
        pick_x, pick_y, current_z
    ] + orientation

    move_checked(robot, transit_pose, "前往抓取点上方", 30.0)

    move_checked(robot, pick_above, "到达搬运高度", 30.0)

    # 5. 下降到抓取位置
    move_checked(robot, pick_near, "接近方块", 30.0)

    move_checked(robot, pick_pose, "贴合方块", 10.0)

    # 6. 开启真空吸盘
    vacuum.suction_on()           # CO1 = 0
    time.sleep(1.0)

    # 8. 抬升并水平搬运
    move_checked(robot, pick_above, "垂直抬升", 30.0)

    move_checked(robot, place_above, "水平搬运", 30.0)

    # 9. 接近放置位置
    move_checked(robot, place_near, "接近拼图板", 30.0)

    move_checked(robot, place_pose, "下降放置", 10.0)

    # 10. 释放方块
    vacuum.suction_off()          # CO1 = 1
    time.sleep(1.0)

    #  11. 只抬升到安全搬运高度
    move_checked(robot, place_above, "抬升撤离", 30.0)

    print(f"{task['id']}抓放完成")
