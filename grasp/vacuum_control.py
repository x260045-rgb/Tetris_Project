import rclpy
from xarm_msgs.srv import SetDigitalIO
import tool_config as cfg
from rclpy.node import Node

class VacuumControl:
    def __init__(self,node: Node):
        self.node = node

        self.client = self.node.create_client(
            SetDigitalIO,
            "/xarm/set_cgpio_digital"
        )

    def set_io(self,value):
        if value not in (1,0):
            raise ValueError("输出值只能是0或1")

        if not self.client.wait_for_service(timeout_sec = 5.0):
            raise RuntimeError("未找到吸盘I/O服务")

        request = SetDigitalIO.Request()
        request.ionum = cfg.VACUUM_PORT
        request.value = int(value)

        future = self.client.call_async(request)

        rclpy.spin_until_future_complete(
            self.node,
            future,
            timeout_sec= 5.0
        )
        if not future.done():
            raise RuntimeError("I/O响应超时,实际状态未知")
        
        response = future.result()

        if response is None or response.ret != 0:
            raise RuntimeError("吸盘控制指令执行失败")

    def suction_on(self):
        self.set_io(cfg.SUCTION_VALUE)
        print("已发送吸取指令：输出值 = 0")

    def suction_off(self):
        self.set_io(cfg.RELEASE_VALUE)
        print("已发送释放指令：输出值 = 1")

