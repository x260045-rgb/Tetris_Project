import math
import time
from motion.robot_motion import RobotMotion
import tool_config as cfg
from grasp.vacuum_control import VacuumControl

def validate_config():
    """检查抓放配置是否填写完整。"""

    if cfg.PLACE_POSE is None:
        raise ValueError("请填写真实放置位姿 PLACE_POSE")

    if cfg.TRANSFER_Z_MM is None:
        raise ValueError("请填写已验证的搬运高度")

    if len(cfg.PLACE_POSE) != 6:
        raise ValueError("放置位姿必须有6个数值")

    if not all(math.isfinite(v) for v in cfg.PLACE_POSE):
        raise ValueError("放置位姿存在无效数值")

    if not math.isfinite(cfg.TRANSFER_Z_MM):
        raise ValueError("搬运高度无效")

    if cfg.TRANSFER_Z_MM <= max(
        cfg.CONTACT_TCP_Z_MM,
        cfg.PLACE_POSE[2]
    ):
        raise ValueError("搬运高度必须高于抓取和放置高度")

    if (cfg.SUCTION_VALUE, cfg.RELEASE_VALUE) != (0, 1):
        raise ValueError("吸盘控制值与实测逻辑不一致")

    if type(cfg.VACUUM_PORT) is not int:
        raise ValueError("I/O端口必须是整数")

    if not 0 <= cfg.VACUUM_PORT <= 7:
        raise ValueError("请核对CO输出端口")

def pick_and_place(robot , robot_x , robot_y):
        validate_config()

        state = robot.read_state()

        robot.check_state(state)
        
        # 1. 获取当前真实抓取位姿
        pick_pose = list(state.pose)

        if abs(pick_pose[2] - cfg.CONTACT_TCP_Z_MM) > 0.5:
            raise RuntimeError("吸盘未到达接触高度")

        if math.hypot(
            pick_pose[0] - robot_x,
            pick_pose[1] - robot_y
        ) > 2.0:
            raise RuntimeError("吸盘XY已偏离视觉目标")

        # 2. 获取已示教的放置位姿
        place_pose = list(cfg.PLACE_POSE)

        # 本次抓放不改变末端姿态
        for i in range(3, 6):
            diff = pick_pose[i] - place_pose[i]

            angle_error = math.atan2(
                math.sin(diff),
                math.cos(diff)
            )

            if abs(angle_error) > 0.02:
                raise RuntimeError("抓取与放置姿态不一致")

        place_pose[3:6] = pick_pose[3:6]

        # 构造搬运位姿
        lift_pose = list(pick_pose)
        lift_pose[2] = cfg.TRANSFER_Z_MM

        # 构造搬运位姿
        transfer_pose = list(lift_pose)
        transfer_pose[0] = place_pose[0]
        transfer_pose[1] = place_pose[1]

        print("抓取位姿：", pick_pose)
        print("抬升位姿：", lift_pose)
        print("搬运位姿：", transfer_pose)
        print("放置位姿：", place_pose)

        vacuum = VacuumControl(robot.node)

        # 开启真空吸盘
        vacuum.suction_on()
        time.sleep(cfg.VACUUM_WAIT_SEC)

        # 垂直抬升
        robot.move_to(lift_pose, "垂直抬升", speed=25.0)

        # 水平搬运
        robot.move_to(transfer_pose, "水平搬运", speed=50.0)

        # 垂直下降
        robot.move_to(place_pose, "下降放置", speed=25.0)

        robot.check_state(robot.read_state())

         # 关闭真空吸盘
        vacuum.suction_off()
        time.sleep(cfg.VACUUM_WAIT_SEC)

         # 抬升撤离
        robot.move_to(cfg.INITIAL_POSITION, "吸盘撤离", speed=50.0)

        print("========== 单次抓放任务完成 ==========")