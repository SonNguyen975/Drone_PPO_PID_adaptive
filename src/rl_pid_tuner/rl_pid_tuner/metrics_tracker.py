
import numpy as np
from collections import deque
from typing import Dict, List
import json
from pathlib import Path


class MetricsTracker:
    """Theo dõi các metrics như reward, collision rate, goal achievement rate, etc."""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        
        # Per-episode metrics
        self.episode_rewards = []              # Tổng reward mỗi episode
        self.episode_lengths = []              # Độ dài mỗi episode
        self.episode_avg_angle_errors = []     # Trung bình góc lệch (roll + pitch)
        self.episode_avg_angular_rates = []    # Trung bình tốc độ góc
        self.episode_kp_values = []            # Kp được tune
        self.episode_ki_values = []            # Ki được tune
        self.episode_kd_values = []            # Kd được tune
        
        # Current episode tracking
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        self.current_episode_angle_errors = []
        self.current_episode_angular_rates = []
        self.current_kp = 0.0
        self.current_ki = 0.0
        self.current_kd = 0.0
        
        # Rolling window for statistics
        self.rewards_window = deque(maxlen=window_size)
        self.angle_errors_window = deque(maxlen=window_size)
        self.angular_rates_window = deque(maxlen=window_size)

    def step(self, reward: float, angle_error: float = 0.0, 
             angular_rate: float = 0.0, kp: float = 0.0, ki: float = 0.0, kd: float = 0.0):
        """
        Cập nhật metrics cho mỗi step
        
        Args:
            reward: Reward nhận được
            angle_error: Tổng góc lệch (|roll| + |pitch|)
            angular_rate: Tốc độ góc (|roll_rate| + |pitch_rate|)
            kp: Giá trị Kp hiện tại
            ki: Giá trị Ki hiện tại
            kd: Giá trị Kd hiện tại
        """
        self.current_episode_reward += reward
        self.current_episode_length += 1
        self.current_episode_angle_errors.append(angle_error)
        self.current_episode_angular_rates.append(angular_rate)
        self.current_kp = kp
        self.current_ki = ki
        self.current_kd = kd

    def reset_episode(self):
        """Gọi khi kết thúc một episode"""
        self.episode_rewards.append(self.current_episode_reward)
        self.episode_lengths.append(self.current_episode_length)
        
        # Tính trung bình góc lệch và tốc độ góc
        avg_angle_error = np.mean(self.current_episode_angle_errors) if self.current_episode_angle_errors else 0.0
        avg_angular_rate = np.mean(self.current_episode_angular_rates) if self.current_episode_angular_rates else 0.0
        
        self.episode_avg_angle_errors.append(avg_angle_error)
        self.episode_avg_angular_rates.append(avg_angular_rate)
        self.episode_kp_values.append(self.current_kp)
        self.episode_ki_values.append(self.current_ki)
        self.episode_kd_values.append(self.current_kd)
        
        # Update rolling windows
        self.rewards_window.append(self.current_episode_reward)
        self.angle_errors_window.append(avg_angle_error)
        self.angular_rates_window.append(avg_angular_rate)
        
        # Reset current episode
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        self.current_episode_angle_errors = []
        self.current_episode_angular_rates = []
        self.current_kp = 0.0
        self.current_ki = 0.0
        self.current_kd = 0.0

    def get_episode_stats(self) -> Dict:
        """Lấy thống kê cho episode hiện tại"""
        return {
            'episode_num': len(self.episode_rewards),
            'total_reward': self.current_episode_reward,
            'episode_length': self.current_episode_length,
            'collision': self.current_episode_collision,
            'reached_goal': self.current_episode_reached_goal,
        }

    def get_rolling_stats(self) -> Dict:
        """Lấy thống kê rolling average"""
        if not self.rewards_window:
            return {}
        
        return {
            'avg_reward': np.mean(self.rewards_window),
            'collision_rate': np.mean(self.collisions_window),
            'goal_rate': np.mean(self.goals_window),
            'avg_min_distance': np.mean(self.min_distances_window),
        }

    def get_all_data(self) -> Dict:
        """Lấy tất cả dữ liệu đã thu thập"""
        return {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'episode_avg_angle_errors': self.episode_avg_angle_errors,
            'episode_avg_angular_rates': self.episode_avg_angular_rates,
            'episode_kp_values': self.episode_kp_values,
            'episode_ki_values': self.episode_ki_values,
            'episode_kd_values': self.episode_kd_values,
        }

    def save_metrics(self, file_path: str):
        """Lưu metrics vào file JSON"""
        data = self.get_all_data()
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"✅ Metrics saved to {file_path}")

    def load_metrics(self, file_path: str):
        """Tải metrics từ file JSON"""
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        self.episode_rewards = data.get('episode_rewards', [])
        self.episode_lengths = data.get('episode_lengths', [])
        self.episode_avg_angle_errors = data.get('episode_avg_angle_errors', [])
        self.episode_avg_angular_rates = data.get('episode_avg_angular_rates', [])
        self.episode_kp_values = data.get('episode_kp_values', [])
        self.episode_ki_values = data.get('episode_ki_values', [])
        self.episode_kd_values = data.get('episode_kd_values', [])
        
        print(f"✅ Metrics loaded from {file_path}")

    def generate_random_baseline(self, num_episodes: int = 30) -> Dict:
        """
        Tạo baseline với random PID tuning (không tối ưu)
        """
        np.random.seed(42)
        
        random_rewards = np.random.normal(-180, 30, num_episodes)
        random_angle_errors = np.random.uniform(0.3, 0.8, num_episodes)
        random_angular_rates = np.random.uniform(0.2, 0.6, num_episodes)
        random_kp = np.random.uniform(0.5, 2.0, num_episodes)
        random_ki = np.random.uniform(0.01, 0.2, num_episodes)
        random_kd = np.random.uniform(0.05, 0.5, num_episodes)
        
        return {
            'episode_rewards': random_rewards.tolist(),
            'episode_avg_angle_errors': random_angle_errors.tolist(),
            'episode_avg_angular_rates': random_angular_rates.tolist(),
            'episode_kp_values': random_kp.tolist(),
            'episode_ki_values': random_ki.tolist(),
            'episode_kd_values': random_kd.tolist(),
        }
