
class Config:

    # ── PID Base Parameters (Chuẩn an toàn cho x500) 
    # Trong config.py - Ví dụ làm hỏng PID có chủ đích
    BASE_KP = 0.15
    BASE_KI = 0.05
    BASE_KD = 0.01  

    # ── Giới hạn PID 
  
    KP_MIN, KP_MAX = 0.05, 2.0  
    KI_MIN, KI_MAX = 0.002, 0.10  
    KD_MIN, KD_MAX = 0.001, 0.008 

    # ── MAVLink Connection 
    MAV_CONNECTION_STRING = 'udp:127.0.0.1:14540'
    MAV_HEARTBEAT_TIMEOUT = 10   #timeout chờ heartbeat từ PX4 (giây)

    # ── Gazebo Sim Model (Cập nhật cho x500) 
    GAZEBO_MODEL_NAMES = ['x500_0', 'x500'] 

    # ── ROS2 Topics 
    ATTITUDE_TOPIC    = '/fmu/out/vehicle_attitude'
    ANGULAR_VEL_TOPIC = '/fmu/out/vehicle_angular_velocity'
    COMMAND_TOPIC     = '/fmu/in/vehicle_command'
    RESET_SERVICE     = '/reset_simulation'


    # ── Normalization factors 
    ANGLE_NORM = 30.0   # chia góc drone cho 30 để chuẩn hóa góc về [-1, 1] 
    RATE_NORM  = 5.0    # chia toc độ góc cho 5 để chuẩn hóa về [-1, 1]

    # ── RL / Training 
    SEARCH_RATE     = 0.5  # hê số khám phá để điều chỉnh PID (tăng để khám phá rộng hơn, giảm để tinh chỉnh mượt mà hơn)
    ACTION_SCALE    = 0.1   # AI quyết định tăng thì nó chỉ tăng tối đa 5% dải thông số PID
    UPDATE_INTERVAL = 100    # `Mỗi 100 bước, AI sẽ gửi PID mới tới PX4 
    EPISODE_MAX_STEPS = 1000 

    # ── PID MAVLink timing 
    PID_PARAM_DELAY = 0.08  

    # GIỚI HẠN VẶN NÚM CỦA AI (Action Scale)
    # Ví dụ AI xuất ra action = 1 -> Kp sẽ cộng thêm 0.05
    SCALE_KP = 1.0
    SCALE_KI = 0.1
    SCALE_KD = 0.05

    # ── Stability / Crash thresholds
    STABLE_ANGLE_THRESHOLD = 2.0     # góc nhỏ hơn 2 độ là ok 
    STABLE_COUNT_THRESHOLD = 2000    # cứ từng đó bước ổn định liên tiếp thì cho là bay đã ổn định và end episode
    CRASH_ANGLE_THRESHOLD  = 30.0    # nghiêng quá 30 độ là crash 


    # ── Reward weights 
    R_ATTITUDE_WEIGHT  = 3.0  # phạt lỗi góc lệch chỉ roll và pich
    R_YAW_WEIGHT       = 0.05   # phat lỗi góc yaw
    R_RATE_WEIGHT      = 2.0  # phạt tốc độ góc cao (chống giật cục)
    R_EFFORT_WEIGHT    = 0.01  # phạt vặn action quá mạnh (khuyến khích AI vặn mượt mà)
    R_STABILITY_BONUS  = 20.0   # thưởng khi bay ổn định
    R_CRASH_PENALTY    = 5000.0  # phạt nặng khi crash để AI học cách tránh crash hơn nữa
    R_EFFORT_PENALTY_WEIGHT = 2.0 # Hệ số phạt nếu AI vặn cần quá gắt

    # ── ROS2 QoS 
    QOS_DEPTH    = 10  # lưu lượng message tối đa trong buffer
    SPIN_TIMEOUT = 0.05   # thời gian chờ mỗi lần spin (giây)
    SPIN_TIMES   = 3      


    # ── PPO Hyperparameters
    PPO_LEARNING_RATE  = 3e-4 # tốc dộ học
    PPO_BATCH_SIZE      = 64     # kích thước batch cho mỗi lần cập nhật (64 bước bay/lần)
    PPO_ENT_COEF       = 0.01  # khuyến khích khám phá
    PPO_VF_COEF        = 0.5   
    PPO_CLIP_RANGE     = 0.2   # 
    PPO_TOTAL_TIMESTEPS = 200_000   # Tăng tổng số bước để AI có nhiều thời gian học và cải thiện hiệu suất
    PPO_TENSORBOARD_LOG = './ppo_drone_tensorboard/'
    PPO_MODEL_SAVE_PATH = 'ppo_drone_pid_model'
    MAX_STEPS_PER_EPISODE = 1500  # Giới hạn số bước tối đa cho một episode (ván đấu) để tránh kéo dài vô tận