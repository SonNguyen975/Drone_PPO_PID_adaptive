import math
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

# 🔥 ĐÃ THÊM VehicleLocalPosition
from px4_msgs.msg import VehicleAttitude, VehicleAngularVelocity, VehicleLocalPosition

from .config import Config
from .utils import QuaternionUtils

class ROSNodeManager:
    def __init__(self, node_name: str = 'drone_rl_env_node'):
        # --- State cache ---
        self.current_roll, self.current_pitch, self.current_yaw = 0.0, 0.0, 0.0
        self.roll_rate, self.pitch_rate = 0.0, 0.0
        self.current_x, self.current_y, self.current_z = 0.0, 0.0, 0.0
        self.pos_received = False 

        # --- Khởi tạo ROS2 node ---
        self.node = rclpy.create_node(node_name)
        self._setup_qos_profile()
        self._setup_subscriptions()

    def _setup_qos_profile(self):
        self.qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=Config.QOS_DEPTH,
        )

    def _setup_subscriptions(self):
        # 🔥 ĐÃ SỬA: Ép cứng tên topic lấy trực tiếp từ PX4 (EKF2)
        self.attitude_sub = self.node.create_subscription(
            VehicleAttitude, 
            '/fmu/out/vehicle_attitude', 
            self._attitude_callback, 
            self.qos_profile
        )
        
        self.angular_vel_sub = self.node.create_subscription(
            VehicleAngularVelocity, 
            '/fmu/out/vehicle_angular_velocity', 
            self._angular_velocity_callback, 
            self.qos_profile
        )
        
        # Lắng nghe tọa độ Z (Cậu xử lý getattr chỗ này rất khéo, giữ nguyên!)
        local_pos_topic = getattr(Config, 'LOCAL_POSITION_TOPIC', '/fmu/out/vehicle_local_position')
        self.local_pos_sub = self.node.create_subscription(
            VehicleLocalPosition, 
            local_pos_topic, 
            self._local_position_callback, 
            self.qos_profile
        )

    def _attitude_callback(self, msg: VehicleAttitude):
        roll, pitch, yaw = QuaternionUtils.quaternion_to_euler(msg.q)
        # 🔥 ĐÃ SỬA: Giữ nguyên Radian, không dùng math.degrees nữa
        self.current_roll  = roll
        self.current_pitch = pitch
        self.current_yaw   = yaw

    def _angular_velocity_callback(self, msg: VehicleAngularVelocity):
        self.roll_rate  = msg.xyz[0]
        self.pitch_rate = msg.xyz[1]

    # 🔥 HÀM XỬ LÝ ĐỘ CAO
    def _local_position_callback(self, msg: VehicleLocalPosition):
        try:
            z_val = msg.z if hasattr(msg, 'z') else msg.position[2]
            self.current_x = msg.x if hasattr(msg, 'x') else msg.position[0]
            self.current_y = msg.y if hasattr(msg, 'y') else msg.position[1]
            self.current_z = -z_val # Hệ NED đổi sang Altitude
            
            if not self.pos_received:
                print(f"📡 [TÍN HIỆU] Đã nhận được tọa độ Z lần đầu: {self.current_z:.2f}m")
                self.pos_received = True
        except Exception as e:
            pass

    def get_attitude(self) -> tuple[float, float, float]:
        """Trả về (roll, pitch, yaw) theo đơn vị RADIAN"""
        return self.current_roll, self.current_pitch, self.current_yaw

    def get_angular_velocity(self) -> tuple[float, float]:
        """Trả về (roll_rate, pitch_rate) theo rad/s"""
        return self.roll_rate, self.pitch_rate

    # 🔥 HÀM MỚI ĐỂ LẤY ĐỘ CAO (Fix lỗi Attribute Error)
    def get_position(self) -> tuple[float, float, float]:
        """Trả về tọa độ (X, Y, Z)"""
        return self.current_x, self.current_y, self.current_z

    def spin_once(self):
        for _ in range(Config.SPIN_TIMES):
            rclpy.spin_once(self.node, timeout_sec=Config.SPIN_TIMEOUT)
        time.sleep(0.001)

    def spin_sleep(self, duration_sec: float):
        start = time.time()
        while time.time() - start < duration_sec:
            self.spin_once()
            time.sleep(0.05)

    def destroy(self):
        self.node.destroy_node()