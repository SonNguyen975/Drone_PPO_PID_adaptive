
import sys
import rclpy
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from .config import Config
from .drone_env import DronePIDEnv
from .training_visualizer import TrainingVisualizer


def _build_model(env: DronePIDEnv) -> PPO:
    """Khởi tạo PPO model với hyperparameters từ Config"""
    return  PPO(
        "MlpPolicy",   # using mạng neural MLP truyền thẳng 
        env,
        verbose=1,
        device="cuda",  # <--- THÊM ĐÚNG DÒNG NÀY VÀO ĐÂY
        learning_rate=Config.PPO_LEARNING_RATE,
        ent_coef=Config.PPO_ENT_COEF,
        vf_coef=Config.PPO_VF_COEF,
        clip_range=Config.PPO_CLIP_RANGE,
        tensorboard_log=Config.PPO_TENSORBOARD_LOG,
    )


# Entry point chính để huấn luyện PPO agent
def train():

    print("\n" + "=" * 70)
    print("🚀  ADAPTIVE PID TUNING — REINFORCEMENT LEARNING")
    print("    Stack: Gazebo Sim (x500) + PX4 SITL + ROS2 + PPO")
    print("=" * 70)
    
    # Khởi tạo environment
    env = DronePIDEnv()

    # Checkpoint mỗi 10k steps để không mất bài học nếu sập nguyên nhân nào đó
    checkpoint_cb = CheckpointCallback(
        save_freq=10_000,
        save_path="./checkpoints/",
        name_prefix="ppo_drone_pid",
        verbose=1,
    )
    # Khởi tạo model PPO 
    model = _build_model(env)

    try:
        model.learn(    
            total_timesteps=Config.PPO_TOTAL_TIMESTEPS,
            callback=checkpoint_cb,
            reset_num_timesteps=False,
        )
        save_path = Config.PPO_MODEL_SAVE_PATH + "_final"
        model.save(save_path)
        print(f"\n✅  Training hoàn thành 100%! Model: {save_path}.zip")
        
        # Generate training visualization
        _generate_training_plots(env)

    except KeyboardInterrupt:
        # 🚨 Bắt chính xác sự kiện Ctrl+C và lưu Model an toàn
        save_path = Config.PPO_MODEL_SAVE_PATH + "_interrupted"
        model.save(save_path)
        print(f"\n⏹️  Đã nhận lệnh Ctrl+C! Training dừng an toàn. Model: {save_path}.zip")
        
        # Generate training visualization even on interrupt
        _generate_training_plots(env)

    except Exception as e:
        save_path = Config.PPO_MODEL_SAVE_PATH + "_error"
        model.save(save_path)
        print(f"\n❌  Lỗi Runtime: {e}")
        print(f"    Đã backup model tại: {save_path}.zip")
        
        # Generate training visualization even on error
        _generate_training_plots(env)
        raise

    finally:
        env.close()
        print("✨  Đã dọn dẹp môi trường (Cleanup). Hẹn gặp lại!\n")


def _generate_training_plots(env: DronePIDEnv):
    """Tạo các biểu đồ training và lưu metrics"""
    try:
        print("\n" + "=" * 70)
        print("📊 Đang tạo biểu đồ training metrics...")
        print("=" * 70)
        
        # Lấy metrics từ environment
        metrics_tracker = env.get_metrics_tracker()
        rl_data = metrics_tracker.get_all_data()
        
        # Lưu metrics vào JSON
        metrics_path = "./results/training_metrics.json"
        metrics_tracker.save_metrics(metrics_path)
        
        # Tạo visualizer
        visualizer = TrainingVisualizer()
        
        # Tạo biểu đồ với dữ liệu baseline random
        chart_path = "./results/training_metrics_comparison.png"
        visualizer.plot_training_metrics(
            rl_data=rl_data,
            random_data=None,  # Sẽ tạo auto baseline
            save_path=chart_path,
            rolling_window=3
        )
        
        print("\n✅ Biểu đồ đã được tạo thành công!")
        print(f"   📊 Chart: {chart_path}")
        print(f"   📁 Metrics: {metrics_path}")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n⚠️ Lỗi khi tạo biểu đồ: {e}")
        import traceback
        traceback.print_exc()


def main(args=None):
    """ROS2 entry point"""
    if not rclpy.ok():
        rclpy.init(args=args)
    try:
        train()
    except Exception as e:
        print(f"\n💥 Lỗi nghiêm trọng: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()