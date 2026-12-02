
import json
import math
import argparse

from pathlib import Path

import tool_config as cfg

from strategy import board_config as board
from strategy.task_planner import plan_tasks


# ===== 1. 基本参数 =====

INPUT_PATH = Path(
    "vision/outputs/shapes/all_blocks.json"
)

OUTPUT_PATH = Path(
    "strategy/outputs/task_plan.json"
)

TASK_LIMIT = 32

# 保留你当前配置的旋转上限
# 实机使用时必须符合已验证的运动范围
MAX_VERIFIED_ROTATION_DEG = 180.0

YAW_ERROR_LIMIT = 1.0


# ===== 2. 保存完整拼图任务 =====

def save_tasks(tasks):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            tasks,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n========== 完整拼图任务 ==========")

    for index, task in enumerate(tasks, 1):

        print(
            f"任务{index:02d}："
            f"{task['id']} -> {task['target_id']} "
            f"{task['color']} {task['shape']} "
            f"旋转={task['delta_robot_deg']:.2f}° "
            f"Yaw={task['yaw_start_deg']:.2f}°"
            f" -> {task['yaw_end_deg']:.2f}°"
        )

    print(f"\n已生成{len(tasks)}个拼图任务")


# ===== 3. 检查运动参数 =====

def check_task(task):

    delta = task["delta_robot_deg"]

    if not math.isfinite(delta):
        raise RuntimeError("旋转角度无效")

    if abs(delta) > MAX_VERIFIED_ROTATION_DEG:
        raise RuntimeError("旋转幅度超出限制")

    for key in ["pick_xy", "place_xy"]:

        values = task[key]

        if len(values) != 2 or not all(
            math.isfinite(v) for v in values
        ):

            raise ValueError(
                f"{task['id']}坐标无效"
            )


# ===== 4. 主函数 =====

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        action="store_true",
        help="执行完整32块实机拼图"
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="读取真实Yaw并规划，不执行运动"
    )

    args = parser.parse_args()

    if args.run and args.check:
        raise ValueError("--run和--check不能同时使用")

    # 删除旧任务文件
    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()

    # 读取视觉识别数据
    with INPUT_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:

        blocks = json.load(f)

    # ===== 离线预览模式 =====

    if not args.run and not args.check:

        tasks = plan_tasks(
            blocks,
            yaw_deg=0.0,
            max_rotation_deg=MAX_VERIFIED_ROTATION_DEG
        )

        for task in tasks:
            check_task(task)

        save_tasks(tasks)

        print("\n离线预览完成，假设初始Yaw为0°")
        print("机械臂未运动")

        return

    # ===== 实机相关模块 =====

    from motion.robot_motion import RobotMotion

    from grasp.vacuum_control import VacuumControl

    from grasp.rotate_pick_place import (
        rotate_pick_and_place,
        check_downward
    )

    from rotate_main import ROTATION_SPEED

    transfer_z = cfg.TRANSFER_Z_MM
    place_z = board.PLACE_Z_MM

    if not all(
        v is not None and math.isfinite(v)
        for v in [
            transfer_z,
            place_z,
            cfg.CONTACT_TCP_Z_MM
        ]
    ):
        raise ValueError("高度参数无效")

    if transfer_z <= max(
        cfg.CONTACT_TCP_Z_MM, place_z
    ) + 10:

        raise ValueError("搬运高度过低")

    robot = RobotMotion()

    try:

        # 获取机械臂真实初始姿态
        state = robot.read_state()

        robot.check_state(state)

        check_downward(state.pose)

        if state.pose[2] < transfer_z - 0.5:
            raise RuntimeError("当前TCP高度过低")

        yaw_deg = math.degrees(state.pose[5])

        print(f"\n当前机械臂Yaw：{yaw_deg:.2f}°")

        # ⭐ 使用实际Yaw进行全局规划
        tasks = plan_tasks(
            blocks,
            yaw_deg=yaw_deg,
            max_rotation_deg=MAX_VERIFIED_ROTATION_DEG
        )

        if len(tasks) != TASK_LIMIT:
            raise RuntimeError("拼图任务数量错误")

        # 提前检查全部任务
        for task in tasks:
            check_task(task)

        save_tasks(tasks)

        if args.check:

            print("\n真实姿态下的旋转规划检查完成")
            print("机械臂未运动")

            return

        vacuum = VacuumControl(robot.node)

        # ===== 5. 自动连续执行全部任务 =====

        for index, task in enumerate(tasks, 1):

            print(
                f"\n========== "
                f"任务 {index}/{len(tasks)} "
                f"==========",
                flush=True
            )

            # 检查机械臂状态
            state = robot.read_state()

            robot.check_state(state)

            check_downward(state.pose)

            if state.pose[2] < transfer_z - 0.5:
                raise RuntimeError("当前TCP高度过低")

            actual_yaw = math.degrees(state.pose[5])

            planned_yaw = task["yaw_start_deg"]

            if not math.isfinite(actual_yaw):
                raise RuntimeError("当前Yaw无效")

            if abs(actual_yaw - planned_yaw) > YAW_ERROR_LIMIT:

                raise RuntimeError(
                    f"当前Yaw与规划不一致："
                    f"实际={actual_yaw:.2f}°，"
                    f"规划={planned_yaw:.2f}°"
                )

            delta = task["delta_robot_deg"]

            end_yaw = actual_yaw + delta

            if not -179.0 <= end_yaw <= 179.0:
                raise RuntimeError("预计结束Yaw越界")

            print("抓取方块：", task["id"])
            print("目标方块：", task["target_id"])
            print("抓取坐标：", task["pick_xy"])
            print("放置坐标：", task["place_xy"])
            print("旋转角度：", delta)

            # 复用同步搬运和旋转功能
            rotate_pick_and_place(
                robot,
                vacuum,
                task["pick_xy"],
                task["place_xy"],
                delta,
                transfer_z,
                place_z,
                ROTATION_SPEED
            )

            # 检查执行后的真实姿态
            state = robot.read_state()

            robot.check_state(state)

            actual_yaw = math.degrees(state.pose[5])

            expected_yaw = task["yaw_end_deg"]

            if not math.isfinite(actual_yaw):
                raise RuntimeError("姿态反馈无效")

            if abs(actual_yaw - expected_yaw) > YAW_ERROR_LIMIT:

                raise RuntimeError(
                    "任务完成后的Yaw与规划不一致"
                )

            print(
                f"任务{index}运动执行完成",
                flush=True
            )

        print("\n全部32块拼图运动指令执行完成")

    finally:

        robot.close()


if __name__ == "__main__":
    main()
