
import math


class QuaternionUtils:
   

    @staticmethod
    def quaternion_to_euler(q) -> tuple[float, float, float]:
        """Chuyển quaternion [w, x, y, z] sang (roll, pitch, yaw) theo radian"""
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])

        # Roll (rotation around X axis)
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        # Pitch (rotation around Y axis) — clamp để tránh domain error
        sinp = 2.0 * (w * y - z * x)
        sinp = max(-1.0, min(1.0, sinp))  # clamp [-1, 1]
        pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

        # Yaw (rotation around Z axis)
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return roll, pitch, yaw
