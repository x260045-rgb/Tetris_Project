
import math
import time

import tool_config as cfg

from grasp.batch_pick_place import move_checked

def check_downward(pose):
    """检查吸盘是否接近垂直向下。"""

    roll = math.degrees(pose[3])
    pitch = math.degrees(pose[4])

    if abs(abs(roll) - 180) > 5 or abs(pitch) > 5:
        raise RuntimeError("当前末端不是已验证的向下姿态")


def rotate_tcp(robot, delta_deg, speed):
    """保持TCP位置不变，只旋转Yaw。"""

    state = robot.read_state()
    robot.check_state(state)

    pose = list(state.pose)

    check_downward(pose)

    # ⭐⭐⭐ 角度转换为弧度
    delta_rad = math.radians(delta_deg)

    # ⭐⭐⭐ 只改变Yaw
    pose[5] = pose[5] + delta_rad

    # 首次实验避免跨越正负180度边界
    if not (-math.pi <= pose[5] <= math.pi):
        raise RuntimeError("目标Yaw跨越角度边界，暂停实验")

    print(f"末端旋转：{delta_deg:.2f} deg")

    move_checked(
        robot,
        pose,
        "末端旋转",
        speed
    )

    # 检查实际姿态反馈
    state = robot.read_state()
    robot.check_state(state)

    check_downward(state.pose)

    error = math.degrees(
        state.pose[5] - pose[5]
    )

    error = (error + 180) % 360 - 180

    if abs(error) > 1.0:
        raise RuntimeError("末端旋转角度未准确到达")

    return pose


def rotate_pick_and_place(
    robot,
    vacuum,
    pick_xy,
    place_xy,
    delta,
    transfer_z,
    place_z,
    rotation_speed
):

    pick_x, pick_y = pick_xy
    place_x, place_y = place_xy

    pick_z = cfg.CONTACT_TCP_Z_MM

    state = robot.read_state()
    robot.check_state(state)

    check_downward(state.pose)

    orientation = list(state.pose[3:6])
    # 提前计算旋转后的目标姿态
    new_orientation = orientation.copy()

    new_orientation[2] += math.radians(delta)

# 检查Yaw是否跨越角度边界
    if not (-math.pi <= new_orientation[2] <= math.pi):
        raise RuntimeError("目标Yaw超出本次实验范围")

    current_z = state.pose[2]

    if current_z < transfer_z - 0.5:
        raise RuntimeError("当前高度不满足安全过渡要求")

    # 1. 构造抓取位姿
    pick_above = [
        pick_x, pick_y, transfer_z
    ] + orientation

    pick_near = [
        pick_x, pick_y, pick_z + 2.0
    ] + orientation

    pick_pose = [
        pick_x, pick_y, pick_z
    ] + orientation

    # 2. 移动到抓取点上方
    transit_pose = [
        pick_x, pick_y, current_z
    ] + orientation

    move_checked(robot, transit_pose, "移动到方块上方", 120.0)

    move_checked(robot, pick_near, "接近方块", 80.0)

    move_checked(robot, pick_pose, "贴合方块", 30.0)

    # 3. 开启吸盘：CO1 = 0
    vacuum.suction_on()

    time.sleep(1.0)

    # 4. 试抬升，验证吸附
    test_pose = [
        pick_x, pick_y, pick_z + 5.0
    ] + orientation

    # 5. 垂直抬升至安全搬运高度
    move_checked(robot, pick_above, "安全抬升", 80.0)

    # 6. 构造旋转后的放置位姿

    place_above = [
        place_x, place_y, transfer_z
    ] + new_orientation

    place_near = [
        place_x, place_y, place_z + 2.0
    ] + new_orientation

    place_pose = [
        place_x, place_y, place_z
    ] + new_orientation


    # 7. 水平搬运与Yaw旋转同步进行
    move_checked(
        robot,
        place_above,
        "同步搬运与旋转",
        80.0
    )

    # 检查旋转角度是否正确
    state = robot.read_state()
    robot.check_state(state)
    check_downward(state.pose)

    error = math.degrees(
        state.pose[5] - new_orientation[2]
    )

    error = (error + 180) % 360 - 180

    if abs(error) > 1.0:
        raise RuntimeError("旋转角度未准确到达")

    # 8. 保持新姿态下降
    move_checked(
        robot,
        place_near,
        "接近放置点",
        30.0
    )
    
    move_checked(robot, place_pose, "下降放置", 80.0)

    # 9. 释放方块：CO1 = 1

    vacuum.suction_off()

    time.sleep(1.0)

    # 10. 抬升撤离
    move_checked(robot, place_above, "抬升撤离", 80.0)

    print("旋转抓放任务完成")
