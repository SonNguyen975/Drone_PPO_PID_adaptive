
import numpy as np
from .config import Config

class StateRewardCalculator:
    # ── Observation 

# hàm normalize góc và tốc độ góc về [-1, 1] để làm đầu vào cho mạng neural
    @staticmethod 
    def normalize_observation(
        roll: float,
        pitch: float,
        roll_rate: float,
        pitch_rate: float,
    ) -> np.ndarray:
        """Chuẩn hóa state về [-1, 1]"""
        obs = np.array([
            roll       / Config.ANGLE_NORM,    # ví dụ 30 độ thì thành 1 
            pitch      / Config.ANGLE_NORM,
            roll_rate  / Config.RATE_NORM,
            pitch_rate / Config.RATE_NORM,
        ], dtype=np.float32)
        return np.clip(obs, -1.0, 1.0)   # đảm bảo không vượt quá giới hạn


    # Tính toán lỗi attitude (sai số giữa góc hiện tại và góc mong muốn)
    @staticmethod
    def calculate_errors(
        roll: float,
        pitch: float,
        yaw: float,
    ) -> tuple[float, float, float]:
       
        error_roll  = -roll
        error_pitch = -pitch
        error_yaw   = 0.0 
        
        return error_roll, error_pitch, error_yaw

    # Tính toán reward dựa trên sai số, tốc độ góc, hành động và trạng thái ổn định
    # Tính toán reward dựa trên sai số, tốc độ góc, hành động, trạng thái và ĐỘ CAO
    @staticmethod
    def calculate_reward(
        error_roll: float,
        error_pitch: float,
        error_yaw: float,
        roll_rate: float,
        pitch_rate: float,
        action,
        stable: bool,
        altitude: float  # THÊM THAM SỐ NÀY
    ) -> float:
        
        # 1. HỆ THỐNG PHẠT/THƯỞNG ĐỘ CAO (Bắt buộc phải bay)
        r_altitude = 0.0
        r_survival = 0.0
        r_bonus    = 0.0

        if altitude < 0.3:
            # Nếu dưới 0.3m (đang nằm đất hoặc bay rà rà) -> Trừ điểm nặng
            r_altitude = -5.0 
        else:
            # Đã cất cánh thành công -> Cộng điểm sinh tồn
            r_survival = 1.0  
            # CHỈ thưởng điểm ổn định (stable) khi đang ở trên không
            r_bonus = Config.R_STABILITY_BONUS if stable else 0.0

        # 2. HỆ THỐNG PHẠT ĐỘNG LỰC HỌC (Giữ nguyên của cậu)
        # Phạt nặng bình phương góc lệch (chỉ Roll & Pitch)
        r_attitude = -(error_roll ** 2 + error_pitch ** 2) * Config.R_ATTITUDE_WEIGHT
        
        # Phạt tốc độ góc cao (chống giật cục)
        r_rate     = -Config.R_RATE_WEIGHT * (abs(roll_rate) + abs(pitch_rate))
        
        # Phạt vặn action quá mạnh (khuyến khích AI vặn mượt mà)
        r_effort   = -Config.R_EFFORT_WEIGHT * float(np.sum(np.abs(action)))

        return r_attitude + r_rate + r_effort + r_bonus + r_altitude + r_survival

   

# kiểm tra điều kiện kết thúc
    @staticmethod
    def check_termination(
        error_roll: float,
        error_pitch: float,
        error_yaw: float,
        stable_count: int,
        step_count: int,
    ) -> tuple[bool, str | None]:

        # Nếu drone đã ổn định đủ lâu thì kết thúc episode với lý do "stable"
        if stable_count > Config.STABLE_COUNT_THRESHOLD:
            return True, "stable"

        # drone rơi trong lúc train sẽ bị phạt cực nặng
        if (abs(error_roll)  > Config.CRASH_ANGLE_THRESHOLD or
            abs(error_pitch) > Config.CRASH_ANGLE_THRESHOLD):
            return True, "crash"
        
        # bay quá lâu chưa ổn định cũng end
        if step_count > Config.EPISODE_MAX_STEPS:
            return True, "max_steps"

        # vẫn trong an toàn, tiếp tục bay
        return False, None