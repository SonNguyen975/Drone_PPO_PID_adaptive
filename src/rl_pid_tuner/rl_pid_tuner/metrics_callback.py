"""
Custom callback cho stable_baselines3 để theo dõi metrics
"""
from stable_baselines3.common.callbacks import BaseCallback
from .metrics_tracker import MetricsTracker


class MetricsTrackingCallback(BaseCallback):
    """Callback để theo dõi metrics trong quá trình training"""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.metrics_tracker = MetricsTracker()
        self.episode_returns = []
        self.current_return = 0.0

    def _on_step(self) -> bool:
        """Gọi sau mỗi step trong environment"""
        # Lấy reward từ info
        if len(self.model.ep_info_buffer) > 0:
            # Update metrics từ episode info
            # Stable baselines 3 sử dụng ep_info_buffer để lưu episode stats
            pass
        
        return True

    def _on_training_end(self) -> None:
        """Gọi khi training kết thúc"""
        pass

    def get_metrics_tracker(self) -> MetricsTracker:
        """Lấy metrics tracker"""
        return self.metrics_tracker
