
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from typing import Dict, List
from pathlib import Path
from scipy.ndimage import uniform_filter1d


class TrainingVisualizer:
    """Vẽ biểu đồ training metrics"""
    
    def __init__(self, figsize: tuple = (14, 10)):
        # Cài đặt font cho Vietnamese
        rcParams['font.sans-serif'] = ['DejaVu Sans']
        rcParams['axes.unicode_minus'] = False
        self.figsize = figsize

    def plot_training_metrics(
        self,
        rl_data: Dict,
        random_data: Dict = None,
        save_path: str = "training_metrics.png",
        rolling_window: int = 3
    ):

        # Tạo figure với 2x2 subplots
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        fig.suptitle('PID Tuning RL Training Results', 
                     fontsize=16, fontweight='bold', y=0.995)
        
        # Chuẩn bị dữ liệu
        rl_rewards = rl_data.get('episode_rewards', [])
        rl_angle_errors = rl_data.get('episode_avg_angle_errors', [])
        rl_angular_rates = rl_data.get('episode_avg_angular_rates', [])
        rl_kp = rl_data.get('episode_kp_values', [])
        rl_ki = rl_data.get('episode_ki_values', [])
        rl_kd = rl_data.get('episode_kd_values', [])
        
        # Nếu không có random_data, tạo mặc định
        if random_data is None:
            random_data = self._generate_random_baseline(len(rl_rewards))
        
        random_rewards = random_data.get('episode_rewards', [])
        random_angle_errors = random_data.get('episode_avg_angle_errors', [])
        random_angular_rates = random_data.get('episode_avg_angular_rates', [])
        
        # Plot 1: Tổng reward / episode
        self._plot_rewards(axes[0, 0], rl_rewards, random_rewards, rolling_window)
        
        # Plot 2: Góc lệch trung bình
        self._plot_angle_errors(axes[0, 1], rl_angle_errors, random_angle_errors, rolling_window)
        
        # Plot 3: Tốc độ góc trung bình
        self._plot_angular_rates(axes[1, 0], rl_angular_rates, random_angular_rates, rolling_window)
        
        # Plot 4: PID Parameters (Kp, Ki, Kd trends)
        self._plot_pid_parameters(axes[1, 1], rl_kp, rl_ki, rl_kd, rolling_window)
        
        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Training metrics chart saved to: {save_path}")
        plt.close()

    def _plot_rewards(self, ax, rl_rewards, random_rewards, window):
        """Vẽ biểu đồ tổng reward"""
        episodes_rl = np.arange(len(rl_rewards))
        episodes_random = np.arange(len(random_rewards))
        
        # Rolling average
        rl_smooth = self._rolling_average(rl_rewards, window)
        random_smooth = self._rolling_average(random_rewards, window)
        
        ax.plot(episodes_rl, rl_smooth, label='RL', linewidth=2, color='#1f77b4')
        ax.scatter(episodes_rl, rl_rewards, alpha=0.3, s=20, color='#1f77b4')
        
        ax.plot(episodes_random, random_smooth, label='Random', linewidth=2, color='#ff7f0e')
        ax.scatter(episodes_random, random_rewards, alpha=0.3, s=20, color='#ff7f0e')
        
        ax.set_xlabel('Episode', fontsize=11)
        ax.set_ylabel('Return', fontsize=11)
        ax.set_title('Tổng reward / episode', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

    def _plot_angle_errors(self, ax, rl_errors, random_errors, window):
        """Vẽ biểu đồ góc lệch trung bình"""
        episodes_rl = np.arange(len(rl_errors))
        episodes_random = np.arange(len(random_errors))
        
        # Rolling average
        rl_smooth = self._rolling_average(rl_errors, window)
        random_smooth = self._rolling_average(random_errors, window)
        
        ax.plot(episodes_rl, rl_smooth, label='RL', linewidth=2, color='#1f77b4')
        ax.scatter(episodes_rl, rl_errors, alpha=0.3, s=20, color='#1f77b4')
        
        ax.plot(episodes_random, random_smooth, label='Random', linewidth=2, color='#ff7f0e')
        ax.scatter(episodes_random, random_errors, alpha=0.3, s=20, color='#ff7f0e')
        
        ax.set_xlabel('Episode', fontsize=11)
        ax.set_ylabel('Angle Error (rad)', fontsize=11)
        ax.set_title('Góc lệch trung bình (Roll + Pitch)', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

    def _plot_angular_rates(self, ax, rl_rates, random_rates, window):
        """Vẽ biểu đồ tốc độ góc trung bình"""
        episodes_rl = np.arange(len(rl_rates))
        episodes_random = np.arange(len(random_rates))
        
        # Rolling average
        rl_smooth = self._rolling_average(rl_rates, window)
        random_smooth = self._rolling_average(random_rates, window)
        
        ax.plot(episodes_rl, rl_smooth, label='RL', linewidth=2, color='#1f77b4')
        ax.scatter(episodes_rl, rl_rates, alpha=0.3, s=20, color='#1f77b4')
        
        ax.plot(episodes_random, random_smooth, label='Random', linewidth=2, color='#ff7f0e')
        ax.scatter(episodes_random, random_rates, alpha=0.3, s=20, color='#ff7f0e')
        
        ax.set_xlabel('Episode', fontsize=11)
        ax.set_ylabel('Angular Rate (rad/s)', fontsize=11)
        ax.set_title('Tốc độ góc trung bình (Roll + Pitch)', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

    def _plot_pid_parameters(self, ax, kp_values, ki_values, kd_values, window):
        """Vẽ biểu đồ tham số PID được tune"""
        episodes = np.arange(len(kp_values))
        
        # Rolling average
        kp_smooth = self._rolling_average(kp_values, window)
        ki_smooth = self._rolling_average(ki_values, window)
        kd_smooth = self._rolling_average(kd_values, window)
        
        ax.plot(episodes, kp_smooth, label='Kp', linewidth=2.5, color='#2ca02c')
        ax.plot(episodes, ki_smooth, label='Ki', linewidth=2.5, color='#d62728')
        ax.plot(episodes, kd_smooth, label='Kd', linewidth=2.5, color='#9467bd')
        
        ax.set_xlabel('Episode', fontsize=11)
        ax.set_ylabel('Parameter Value', fontsize=11)
        ax.set_title('PID Parameters Tuning Trend', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

    @staticmethod
    def _rolling_average(data, window: int):
        """Tính rolling average"""
        if len(data) < window:
            return data
        return uniform_filter1d(data, size=window, mode='nearest')

    @staticmethod
    def _generate_random_baseline(num_episodes: int):
        """Tạo dữ liệu baseline random"""
        np.random.seed(42)
        
        random_rewards = np.random.normal(-180, 30, num_episodes)
        random_angle_errors = np.random.uniform(0.3, 0.8, num_episodes)
        random_angular_rates = np.random.uniform(0.2, 0.6, num_episodes)
        
        return {
            'episode_rewards': random_rewards.tolist(),
            'episode_avg_angle_errors': random_angle_errors.tolist(),
            'episode_avg_angular_rates': random_angular_rates.tolist(),
        }

    def plot_single_metric(self, metric_data: List, title: str, 
                          ylabel: str, save_path: str):
        """Vẽ một biểu đồ đơn lẻ"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        episodes = np.arange(len(metric_data))
        ax.plot(episodes, metric_data, linewidth=2, marker='o', markersize=4)
        
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Chart saved to: {save_path}")
        plt.close()
