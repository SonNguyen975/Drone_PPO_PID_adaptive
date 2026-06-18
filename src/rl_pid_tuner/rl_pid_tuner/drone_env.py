import os
import time
import rclpy
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pymavlink import mavutil
from px4_msgs.msg import VehicleCommand, VehicleAngularVelocity, VehicleAttitude
import math
from .config import Config
from .ros_manager import ROSNodeManager
from .pid_manager import PIDParameterManager
from .reward_calculator import StateRewardCalculator
from .metrics_tracker import MetricsTracker


class DronePIDEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self):
        super().__init__()

        print("[INIT] Khởi tạo ROS2 node...")
        self.ros_manager = ROSNodeManager()

        print(f"[INIT] Kết nối MAVLink ({Config.MAV_CONNECTION_STRING})...")
        self._mav_connection = mavutil.mavlink_connection(Config.MAV_CONNECTION_STRING)

        hb = self._mav_connection.wait_heartbeat(timeout=Config.MAV_HEARTBEAT_TIMEOUT)
        if hb is None:
            raise ConnectionError(
                f"[INIT] ❌ Không nhận heartbeat từ PX4 trong {Config.MAV_HEARTBEAT_TIMEOUT}s."
            )
        print("[INIT] ✓ MAVLink connected!")

        self.pid_manager = PIDParameterManager(
            self._mav_connection,
            spin_fn=self.ros_manager.spin_once,
        )
        self.reward_calculator = StateRewardCalculator()
        self.metrics_tracker = MetricsTracker()

        self.step_count     = 0
        self.stable_count   = 0
        self.running_reward = 0.0
        self.is_crashed     = True # Khởi tạo biến tránh lỗi NameError khi reset lần đầu

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

    # ── MAVLink direct commands 
    def _mav_command(self, command: int, p1=0, p2=0, p3=0, p4=0,
                     p5=0, p6=0, p7=0):
        """Gửi COMMAND_LONG qua pymavlink trực tiếp"""
        sys = self._mav_connection.target_system or 1
        comp = self._mav_connection.target_component or 1
        self._mav_connection.mav.command_long_send(
            sys, comp, command,
            0, float(p1), float(p2), float(p3), float(p4),
            float(p5), float(p6), float(p7),
        )

    def _mav_disarm(self):
        """DISARM drone bạo lực (Rớt tự do)"""
        self._mav_command(
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            p1=0, p2=21196.0 # Force disarm
        )

    def _mav_arm(self):
        """ARM drone bạo lực (Bỏ qua mọi kiểm tra an toàn)"""
        self._mav_command(
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            p1=1.0, p2=21196.0 # Force arm
        )

    def _mav_takeoff(self, altitude: float = 2.5):
        """TAKEOFF qua MAVLink trực tiếp"""
        self._mav_command(
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
            p1=0, p2=0, p3=0, p4=math.nan,
            p5=math.nan, p6=math.nan, p7=altitude,
        )

    # ── Core Gym API 
    def step(self, action):
        self.step_count += 1

        # 1. Update PID thông qua action delta của PPO
        self.kp = np.clip(self.kp + float(action[0]) * Config.SCALE_KP, Config.KP_MIN, Config.KP_MAX)
        self.ki = np.clip(self.ki + float(action[1]) * Config.SCALE_KI, Config.KI_MIN, Config.KI_MAX)
        self.kd = np.clip(self.kd + float(action[2]) * Config.SCALE_KD, Config.KD_MIN, Config.KD_MAX)

        if self.step_count % Config.UPDATE_INTERVAL == 0:
            self.pid_manager.update_pid_parameters(self.kp, self.ki, self.kd)

        # 2. Lấy Trạng thái thực từ ROS2 (đã sửa chữa thông tuyến)
        self.ros_manager.spin_once()
        attitude = self.ros_manager.get_attitude()
        roll, pitch, yaw = attitude if attitude else (0.0, 0.0, 0.0)
        rates = self.ros_manager.get_angular_velocity()
        roll_rate, pitch_rate = rates if rates else (0.0, 0.0)

        # LẤY ĐỘ CAO Z
        try:
            pos = self.ros_manager.get_position() 
            z_alt = abs(pos[2]) if pos else 0.0   
        except AttributeError:
            z_alt = 0.0 

        # 3. Tính toán Reward
        error_roll, error_pitch, error_yaw = self.reward_calculator.calculate_errors(roll, pitch, yaw)
        reward = self.reward_calculator.calculate_reward(
            error_roll, error_pitch, error_yaw, 
            roll_rate, pitch_rate, action, False, 
            altitude=z_alt
        )

        terminated = False
        truncated = False
        reason = "learning"

        # 🛑 SIẾT CHẶT ĐIỀU KIỆN THẺ ĐỎ (Góc lệch > ~23 độ là phạt nặng và Reset)
        if abs(roll) > 0.4 or abs(pitch) > 0.4:
            print(f"⚠️ [CRASH] Bị thẻ đỏ! Lý do: Roll={roll:.2f}, Pitch={pitch:.2f}, Alt={z_alt:.2f}")
            reward -= Config.R_CRASH_PENALTY
            terminated = True
            self.is_crashed = True
            reason = "crash"
            
        # 🔥 ĐÃ SỬA: Giới hạn số step tối đa cho MỘT HIỆP ĐẤU (Ví dụ: 1500 hoặc 2000 steps)
        # Thay vì xài PPO_TOTAL_TIMESTEPS khiến ván đấu kéo dài vô tận
        max_steps = getattr(Config, 'MAX_STEPS_PER_EPISODE', 1500)
        if self.step_count >= max_steps: 
            truncated = True
            self.is_crashed = False 
            reason = "timeout"

        # Lưu dữ liệu phục vụ vẽ biểu đồ Tuning PID
        angle_error = abs(roll) + abs(pitch)  
        angular_rate = abs(roll_rate) + abs(pitch_rate)  
        self.metrics_tracker.step(
            reward=reward,
            angle_error=angle_error,
            angular_rate=angular_rate,
            kp=self.kp,
            ki=self.ki,
            kd=self.kd
        )

        obs = self.reward_calculator.normalize_observation(roll, pitch, roll_rate, pitch_rate)
        return obs, reward, terminated, truncated, {"reason": reason}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Lưu lại bản ghi dữ liệu của episode vừa qua trước khi dọn dẹp
        self.metrics_tracker.reset_episode()
        self.step_count = 0

        # Kiểm tra xem hiệp trước kết thúc do rơi lật (Hard) hay hết giờ (Soft)
        crashed = getattr(self, 'is_crashed', True)

        if crashed:
            print("\n🚨 [HARD RESET] Drone bị rơi! Đang phục hồi vị trí vật lý...")
            self._mav_disarm()
            self.ros_manager.spin_sleep(0.5)

            # Đưa drone về tâm mô phỏng ở độ cao an toàn (0.5m)
            cmd_pose = "gz service -s /world/default/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 500 --req 'name: \"x500_0\", position: {x: 0, y: 0, z: 0.5}, orientation: {w: 1, x: 0, y: 0, z: 0}'"
            os.system(cmd_pose)
            
            # 🔥 ĐÃ SỬA: Tăng thời gian ngủ lên một chút để bộ lọc EKF2 của PX4 kịp ổn định lại tọa độ mới
            self.ros_manager.spin_sleep(4.0) 

            # Nạp lại bộ PID cơ sở để máy bay cất cánh an toàn
            self.pid_manager.update_pid_parameters(Config.BASE_KP, Config.BASE_KI, Config.BASE_KD)
            self._mav_arm()
            self.ros_manager.spin_sleep(0.5)
            self._mav_takeoff(altitude=2.5)
            self.ros_manager.spin_sleep(4.0) 
            print("✅ Đã khôi phục và đưa máy bay lên độ cao an toàn.")
            
        else:
            # Nếu hết giờ mà drone vẫn đứng vững -> Khởi động hiệp mới trực tiếp trên không, đỡ tốn thời gian hồi sinh!
            print("\n🔄 [SOFT RESET] Drone giữ thăng bằng tốt! Chuyển ván học mới ngay trên không.")
            self.pid_manager.update_pid_parameters(Config.BASE_KP, Config.BASE_KI, Config.BASE_KD)
            self._mav_takeoff(altitude=2.5)
            self.ros_manager.spin_sleep(1.0)

        self.is_crashed = False

        # Reset các giá trị PID về mức ban đầu để PPO tối ưu lại từ đầu cho ván mới
        self.kp = Config.BASE_KP
        self.ki = Config.BASE_KI
        self.kd = Config.BASE_KD
        
        self.pid_manager.update_pid_parameters(self.kp, self.ki, self.kd)
        self.ros_manager.spin_sleep(0.5)

        # Đọc trạng thái ban đầu để trả về làm Observation khởi đầu
        self.ros_manager.spin_once()
        attitude = self.ros_manager.get_attitude()
        roll, pitch, yaw = attitude if attitude else (0.0, 0.0, 0.0)
        rates = self.ros_manager.get_angular_velocity()
        roll_rate, pitch_rate = rates if rates else (0.0, 0.0)
        
        obs = self.reward_calculator.normalize_observation(roll, pitch, roll_rate, pitch_rate)
        return obs, {}
            
    def close(self):
        self.ros_manager.destroy()
        if rclpy.ok():
            rclpy.shutdown()

    def render(self, mode='human'):
        pass

    def get_metrics_tracker(self):
        """Lấy metrics tracker để lưu/vẽ biểu đồ"""
        return self.metrics_tracker