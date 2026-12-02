
import rclpy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from xarm_msgs.srv import PlanPose, PlanExec

MOVE_Z_MM = -200.0


def main():
    rclpy.init()
    node = rclpy.create_node("robot_demo")

    tf_buffer = Buffer()
    listener = TransformListener(tf_buffer, node)

    plan_client = node.create_client(
        PlanPose, "/xarm_pose_plan"
    )
    exec_client = node.create_client(
        PlanExec, "/xarm_exec_plan"
    )

    try:
        if not plan_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("PlanPose 服务未启动")

        if not exec_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("PlanExec 服务未启动")

        # 获取当前末端位置
        for _ in range(30):
            rclpy.spin_once(node, timeout_sec=0.1)

        transform = tf_buffer.lookup_transform(
            "link_base", "link_eef", Time()
        )

        p = transform.transform.translation
        q = transform.transform.rotation

        print("当前末端位置：", p.x, p.y, p.z)

        # 目标：保持 X、Y 和姿态不变，Z 上升 20 mm
        request = PlanPose.Request()
        request.target.position.x = p.x
        request.target.position.y = p.y
        request.target.position.z = p.z + MOVE_Z_MM / 1000.0

        request.target.orientation.x = q.x
        request.target.orientation.y = q.y
        request.target.orientation.z = q.z
        request.target.orientation.w = q.w

        future = plan_client.call_async(request)
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=15.0
        )

        response = future.result()
        if response is None or not response.success:
            raise RuntimeError("运动规划失败")

        print("规划成功，目标 Z：",
              request.target.position.z)

        # 执行前人工确认
        answer = input("已确认 RViz 轨迹和现场间隙，执行运动？(yes/no): ")
        if answer.strip().lower() != "yes":
            print("取消执行")
            return

        exec_request = PlanExec.Request()
        exec_request.wait = True

        future = exec_client.call_async(exec_request)
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=60.0
        )

        result = future.result()
        if result is None:
            raise RuntimeError("执行服务未返回结果")

        print("执行响应：", result)

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
