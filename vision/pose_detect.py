
import math

from vision.shape_detect import (
    SHAPES,
    ANGLE_STEP,
    create_template,
    rotate_mask,
    normalize_mask,
    calculate_iou
)

from vision.table_to_robot import table_to_robot_xy


def estimate_angle(corrected_mask, shape, templates):
    """通过旋转模板匹配，估计方块角度。"""

    # 1. 将实际方块掩膜归一化
    normalized = normalize_mask(corrected_mask)

    best_angle = 0
    best_score = -1.0
    matched_mask = None

    # 2. 获取对应形状的全部旋转模板
    shape_templates = templates[shape]

    # ⭐⭐⭐ 3. 每隔5度进行粗匹配
    for index, template in enumerate(shape_templates):

        angle = index * ANGLE_STEP

        score = calculate_iou(normalized, template)

        if score > best_score:

            best_score = score
            best_angle = angle
            matched_mask = template

    # 4. 在最佳角度附近，以1度为间隔精细匹配
    base_mask = create_template(SHAPES[shape])

    coarse_angle = best_angle

    for angle in range(
        coarse_angle - ANGLE_STEP,
        coarse_angle + ANGLE_STEP + 1
    ):

        rotated = rotate_mask(base_mask, angle)

        template = normalize_mask(rotated)

        score = calculate_iou(normalized, template)

        if score > best_score:

            best_score = score
            best_angle = angle
            matched_mask = template

    # 5. 将角度整理到0~360度范围
    best_angle = best_angle % 360

    return best_angle, best_score, matched_mask


def table_angle_to_robot(angle_deg):
    """将工作板方向角转换为机器人基坐标方向角。"""

    angle_rad = math.radians(angle_deg)

    # 在工作板内部选取一个数学参考点
    x0 = 300.0
    y0 = 215.0

    # 沿当前方向生成第二个参考点
    x1 = x0 + 10.0 * math.cos(angle_rad)
    y1 = y0 - 10.0 * math.sin(angle_rad)

    # 将两个点转换到机械臂基坐标系
    rx0, ry0 = table_to_robot_xy(x0, y0)
    rx1, ry1 = table_to_robot_xy(x1, y1)

    dx = rx1 - rx0
    dy = ry1 - ry0

    # 得到机械臂基坐标系中的方向角
    robot_angle = math.degrees(
        math.atan2(dy, dx)
    )

    return robot_angle


def calculate_rotation(current_angle, target_angle):
    """计算Z型方块的最短等效旋转角度。"""

    delta = target_angle - current_angle

    # Z型具有180度旋转对称性
    delta = (delta + 90) % 180 - 90

    return delta
