
import json
import argparse
from pathlib import Path
from rl_pid_tuner.training_visualizer import TrainingVisualizer


def load_metrics_from_json(json_path: str):
    """Tải metrics từ file JSON"""
    with open(json_path, 'r') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Vẽ biểu đồ training metrics từ file JSON"
    )
    parser.add_argument(
        '--metrics-file',
        type=str,
        default='./results/training_metrics.json',
        help='Đường dẫn file metrics (mặc định: ./results/training_metrics.json)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='./results/training_metrics_comparison.png',
        help='Đường dẫn lưu biểu đồ (mặc định: ./results/training_metrics_comparison.png)'
    )
    parser.add_argument(
        '--window',
        type=int,
        default=3,
        help='Rolling average window size (mặc định: 3)'
    )
    
    args = parser.parse_args()
    
    # Kiểm tra file metrics tồn tại
    if not Path(args.metrics_file).exists():
        print(f"❌ Không tìm thấy file: {args.metrics_file}")
        return
    
    print(f"📥 Đang tải metrics từ: {args.metrics_file}")
    rl_data = load_metrics_from_json(args.metrics_file)
    
    print(f"📊 Đang tạo biểu đồ...")
    visualizer = TrainingVisualizer()
    visualizer.plot_training_metrics(
        rl_data=rl_data,
        random_data=None,  # Tạo baseline random tự động
        save_path=args.output,
        rolling_window=args.window
    )
    
    print(f"✅ Hoàn thành! Biểu đồ: {args.output}")


if __name__ == '__main__':
    main()
