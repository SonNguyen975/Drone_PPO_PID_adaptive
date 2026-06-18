import time
import numpy as np
from pymavlink import mavutil

from .config import Config

# Quản lý việc gửi lệnh thay đổi PID tới PX4 qua MAVLink, đảm bảo có delay giữa các lần gửi để tránh quá tải Gazebo.
class PIDParameterManager:
  
    
    _ROLL_PARAMS  = (b'MC_ROLLRATE_P',  b'MC_ROLLRATE_I',  b'MC_ROLLRATE_D')
    _PITCH_PARAMS = (b'MC_PITCHRATE_P', b'MC_PITCHRATE_I', b'MC_PITCHRATE_D')

    def __init__(self, mav_connection, spin_fn=None):
        self.mav = mav_connection
        self._spin_fn = spin_fn

        # Khởi tạo với giá trị PID mặc định
        self.current_kp = Config.BASE_KP
        self.current_ki = Config.BASE_KI
        self.current_kd = Config.BASE_KD
        self._ensure_target()
    
    # hàm đảm bảo rằng target_system và target_component đã được thiết lập để gửi lệnh MAVLink
    def _ensure_target(self):
        if not getattr(self.mav, 'target_system', 0):
            self.mav.target_system = 1
        if not getattr(self.mav, 'target_component', 0):
            self.mav.target_component = 1

    def _spin_wait(self, duration_sec: float):
        """Chờ NHƯNG vẫn spin ROS để giữ kết nối MAVLink Gazebo."""
        if self._spin_fn is None:
            time.sleep(duration_sec)
            return

        start = time.time()
        while time.time() - start < duration_sec:
            self._spin_fn()
            time.sleep(0.01)
    
    # Hàm gửi lệnh MAVLink để thay đổi một tham số PID
    def _send_param(self, name: bytes, value: float):
        self.mav.mav.param_set_send(
            self.mav.target_system,
            self.mav.target_component,
            name,
            float(value),
            mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
        )
        self._spin_wait(Config.PID_PARAM_DELAY)

    # ── Public API ────────────────────────────────────────────────────────────

# Tính toán PID mới dựa trên action của agent, đảm bảo nằm trong giới hạn cho phép
    def calculate_new_pid(self, action) -> tuple[float, float, float]:
  
        action = np.clip(action, -1.0, 1.0) * Config.SEARCH_RATE

        # Tính toán lượng thay đổi (Delta) dựa trên action và độ nhạy (ACTION_SCALE)
        delta_kp = action[0] * (Config.KP_MAX - Config.KP_MIN) * Config.ACTION_SCALE
        delta_ki = action[1] * (Config.KI_MAX - Config.KI_MIN) * Config.ACTION_SCALE
        delta_kd = action[2] * (Config.KD_MAX - Config.KD_MIN) * Config.ACTION_SCALE

        # Tính PID mới bằng cách cộng delta vào PID hiện tại, sau đó clip để đảm bảo nằm trong giới hạn
        kp_new = float(np.clip(self.current_kp + delta_kp, Config.KP_MIN, Config.KP_MAX))
        ki_new = float(np.clip(self.current_ki + delta_ki, Config.KI_MIN, Config.KI_MAX))
        kd_new = float(np.clip(self.current_kd + delta_kd, Config.KD_MIN, Config.KD_MAX))

        return kp_new, ki_new, kd_new

# Gửi PID mới tới PX4 
    def update_pid_parameters(self, kp: float, ki: float, kd: float):
        
        # làm tròn
        kp = round(float(kp), 3)
        ki = round(float(ki), 3)
        kd = round(float(kd), 3)

        self._ensure_target()

        try:
            # Roll Rate PID
            for name, val in zip(self._ROLL_PARAMS, (kp, ki, kd)):
                self._send_param(name, val)

            # Pitch Rate PID
            for name, val in zip(self._PITCH_PARAMS, (kp, ki, kd)):
                self._send_param(name, val)

        except Exception as e:
            print(f"[WARN] Không thể gửi PID params: {e}")

        self.current_kp = kp
        self.current_ki = ki
        self.current_kd = kd

    def reset_to_base(self):
        """Reset PID về giá trị mặc định"""
        self.update_pid_parameters(Config.BASE_KP, Config.BASE_KI, Config.BASE_KD)