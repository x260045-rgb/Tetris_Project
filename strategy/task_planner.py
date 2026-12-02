
import math
import numpy as np

from collections import Counter

from vision.shape_detect import SHAPES
from vision.table_to_robot import table_to_robot_xy
from strategy.board_to_robot import grid_to_robot_xy


EXPECTED_COUNT = 32

YAW_MIN = -179.0
YAW_MAX = 179.0

MAX_SEARCH_STATES = 200000


# ===== 1. 拼图布局 =====

LAYOUT = [
    "AAABCCC.EF",
    "GABBHC..EF",
    "GGIBHH..EF",
    "KGIIH...EF",
    "KKILLLMMMM",
    "NKOOOLPPPP",
    "NNQQORRRRS",
    "TNQUVVWWSS",
    "TTQUVVWWSX",
    "YTUUZZaaXX",
    "YYbbZZaaXc",
    ".Ybddeffcc",
    "..bgdeffch",
    ".gggdeehhh"
]


COLOR_GROUPS = {
    "red": "ABCHIEFMPR",
    "green": "GKNTY",
    "blue": "SXc",
    "purple": "LOQUb",
    "yellow": "VWZadefgh"
}


PERIOD = {
    "I": 180,
    "O": 90,
    "T": 360,
    "S": 180,
    "Z": 180,
    "L": 360,
    "J": 360
}


# ===== 2. 目标形状及方向 =====

def identify_target_shape(cells):

    min_r = min(r for r, c in cells)
    min_c = min(c for r, c in cells)

    normalized = sorted(
        (r - min_r, c - min_c)
        for r, c in cells
    )

    for shape, grid in SHAPES.items():

        for k in range(4):

            rotated = np.rot90(grid, k)

            positions = sorted(
                map(tuple, np.argwhere(rotated > 0))
            )

            if positions == normalized:
                return shape, k * 90

    raise ValueError("参考布局中存在非法形状")


def target_robot_angle(angle):

    a = np.array(grid_to_robot_xy(0, 0))
    b = np.array(grid_to_robot_xy(0, 1))
    c = np.array(grid_to_robot_xy(1, 0))

    col_vector = b - a
    row_vector = c - a

    rad = math.radians(angle)

    direction = (
        col_vector * math.cos(rad)
        - row_vector * math.sin(rad)
    )

    return math.degrees(
        math.atan2(direction[1], direction[0])
    )


# ===== 3. 创建全部目标方块 =====

def build_targets():

    groups = {}

    for row, line in enumerate(LAYOUT):

        if len(line) != 10:
            raise ValueError("布局列数错误")

        for col, name in enumerate(line):

            if name == ".":
                continue

            groups.setdefault(
                name, []
            ).append((row, col))

    if len(LAYOUT) != 14 or len(groups) != EXPECTED_COUNT:
        raise ValueError("参考布局数量错误")

    targets = []

    for name, cells in groups.items():

        if len(cells) != 4:
            raise ValueError(f"{name}不是四格方块")

        shape, angle = identify_target_shape(cells)

        colors = [
            color
            for color, names in COLOR_GROUPS.items()
            if name in names
        ]

        if len(colors) != 1:
            raise ValueError(f"{name}颜色配置错误")

        points = [
            grid_to_robot_xy(r, c)
            for r, c in cells
        ]

        center = np.mean(points, axis=0)

        targets.append({
            "target_id": name,
            "shape": shape,
            "color": colors[0],
            "cells": cells,
            "center": center.tolist(),
            "angle_robot_deg": target_robot_angle(angle)
        })

    # 保持原来的行列摆放顺序
    targets.sort(key=lambda t: min(t["cells"]))

    return targets


# ===== 4. 偏心抓取补偿 =====

def compensate_place(task, delta):

    pick_x, pick_y = task["pick_xy"]

    center_x, center_y = task["source_center"]

    target_x, target_y = task["target_center"]

    dx = pick_x - center_x
    dy = pick_y - center_y

    rad = math.radians(delta)

    new_dx = (
        dx * math.cos(rad)
        - dy * math.sin(rad)
    )

    new_dy = (
        dx * math.sin(rad)
        + dy * math.cos(rad)
    )

    return [
        target_x + new_dx,
        target_y + new_dy
    ]


# ===== 5. 生成所有等效旋转角度 =====

def rotation_options(
    task,
    yaw_deg=None,
    max_rotation_deg=180.0
):

    raw = (
        task["target_angle"]
        - task["source_angle"]
    )

    period = PERIOD[task["shape"]]

    candidates = []

    for k in range(-8, 9):

        delta = raw + k * period

        if abs(delta) > max_rotation_deg:
            continue

        if yaw_deg is not None:

            end_yaw = yaw_deg + delta

            if not YAW_MIN <= end_yaw <= YAW_MAX:
                continue

        candidates.append(delta)

    return candidates


def select_rotation(
    task,
    yaw_deg=None,
    max_rotation_deg=180.0
):
    """保留旧函数接口。"""

    candidates = rotation_options(
        task,
        yaw_deg,
        max_rotation_deg
    )

    if not candidates:
        raise ValueError(
            f"{task['id']}没有可用旋转角度"
        )

    delta = min(candidates, key=abs)

    task["delta_robot_deg"] = float(delta)

    task["place_xy"] = compensate_place(
        task, delta
    )

    return task


# ===== 6. 检查坐标系方向 =====

def check_coordinate_orientation():

    a = np.array(table_to_robot_xy(300, 215))
    b = np.array(table_to_robot_xy(310, 215))
    c = np.array(table_to_robot_xy(300, 225))

    source_det = np.linalg.det(
        np.column_stack((b - a, c - a))
    )

    a = np.array(grid_to_robot_xy(0, 0))
    b = np.array(grid_to_robot_xy(0, 1))
    c = np.array(grid_to_robot_xy(1, 0))

    target_det = np.linalg.det(
        np.column_stack((b - a, c - a))
    )

    if not all(
        math.isfinite(v)
        for v in [source_det, target_det]
    ):
        raise ValueError("标定数据无效")

    if source_det * target_det <= 0:
        raise ValueError("两个坐标系方向不一致")


# ===== 7. 构造单个抓放任务 =====

def create_task(block, target):

    return {
        "id": block["id"],

        "target_id": target["target_id"],

        "shape": block["shape"],

        "color": block["color"],

        "pick_xy": block["pick_xy"],

        "source_center": block["center_xy"],

        "source_angle": block["angle_robot_deg"],

        "target_center": target["center"],

        "target_angle": target["angle_robot_deg"],

        "target_cells": target["cells"]
    }


# ===== 8. 全局拼图任务规划 =====

def plan_tasks(
    blocks,
    yaw_deg=0.0,
    max_rotation_deg=180.0
):

    check_coordinate_orientation()

    if len(blocks) != EXPECTED_COUNT:
        raise ValueError("识别数量不等于32")

    if len({b["id"] for b in blocks}) != len(blocks):
        raise ValueError("方块编号重复")

    if not math.isfinite(yaw_deg):
        raise ValueError("初始Yaw无效")

    if not -180.0 <= yaw_deg <= 180.0:
        raise ValueError("初始Yaw超出规划范围")

    if not 0 < max_rotation_deg <= 180:
        raise ValueError("最大旋转幅度设置错误")

    for block in blocks:

        for key in ["pick_xy", "center_xy"]:

            values = block[key]

            if len(values) != 2 or not all(
                math.isfinite(v) for v in values
            ):
                raise ValueError(
                    f"{block['id']}坐标无效"
                )

        if not math.isfinite(block["angle_robot_deg"]):
            raise ValueError(
                f"{block['id']}角度无效"
            )

    targets = build_targets()

    expected = Counter(
        (t["shape"], t["color"])
        for t in targets
    )

    actual = Counter(
        (b["shape"], b["color"])
        for b in blocks
    )

    if expected != actual:

        print("缺少的方块：", expected - actual)
        print("多出的方块：", actual - expected)

        raise ValueError("实际方块与参考布局不匹配")

    # 提前创建每个目标位置的全部匹配候选
    matched = []

    for target in targets:

        candidates = []

        for index, block in enumerate(blocks):

            if (
                block["shape"] == target["shape"]
                and block["color"] == target["color"]
            ):

                task = create_task(block, target)

                candidates.append((index, task))

        matched.append(candidates)

    # 记录已经证明不可行的搜索状态
    dead_states = set()

    search_count = 0
    deepest = 0

    # ===== 全局回溯搜索 =====

    def search(index, used, current_yaw):

        nonlocal search_count, deepest

        deepest = max(deepest, index)

        if index == len(targets):
            return []

        key = (
            index,
            used,
            round(current_yaw, 8)
        )

        if key in dead_states:
            return None

        search_count += 1

        if search_count > MAX_SEARCH_STATES:
            raise RuntimeError("全局搜索达到计算上限")

        options = []

        for block_index, task in matched[index]:

            # 已经使用过的方块不能重复抓取
            if used & (1 << block_index):
                continue

            rotations = rotation_options(
                task,
                current_yaw,
                max_rotation_deg
            )

            for delta in rotations:

                end_yaw = current_yaw + delta

                # 优先选择旋转量小、远离Yaw边界的方案
                cost = (
                    abs(delta)
                    + 0.4 * abs(end_yaw)
                )

                options.append((
                    cost,
                    block_index,
                    delta,
                    end_yaw,
                    task
                ))

        options.sort(key=lambda item: item[0])

        for _, block_index, delta, end_yaw, task in options:

            result = search(
                index + 1,
                used | (1 << block_index),
                end_yaw
            )

            if result is not None:

                planned = task.copy()

                planned["delta_robot_deg"] = float(delta)

                planned["yaw_start_deg"] = float(current_yaw)

                planned["yaw_end_deg"] = float(end_yaw)

                planned["place_xy"] = compensate_place(
                    planned, delta
                )

                return [planned] + result

        dead_states.add(key)

        return None

    print("\n开始全局旋转规划……")

    tasks = search(0, 0, float(yaw_deg))

    if tasks is None:

        raise RuntimeError(
            f"当前初始Yaw={yaw_deg:.2f}°，"
            f"未找到完整可行方案，"
            f"最远规划到第{deepest}块。"
            "请检查初始姿态及允许的旋转范围。"
        )

    print("搜索状态数量：", search_count)

    print("全局旋转规划成功")

    print("任务数量：", len(tasks))

    return tasks
