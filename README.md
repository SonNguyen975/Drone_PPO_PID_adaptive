<div align="center">

# 🚁 Drone Adaptive PID Tuning via Reinforcement Learning

**A PPO-based RL agent that autonomously tunes PID controller gains for a quadrotor drone in real-time simulation.**

[![ROS2 Humble](https://img.shields.io/badge/ROS2-Humble-blue?logo=ros&logoColor=white)](https://docs.ros.org/en/humble/)
[![PX4 SITL](https://img.shields.io/badge/PX4-SITL%20v1.14-orange?logo=data:image/svg+xml;base64,)](https://px4.io/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Stable Baselines3](https://img.shields.io/badge/SB3-PPO-8E44AD)](https://stable-baselines3.readthedocs.io/)
[![Gazebo Classic](https://img.shields.io/badge/Gazebo-Classic%2011-FF6600)](http://gazebosim.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

</div>

---

## Overview

This project uses **Proximal Policy Optimization (PPO)** from Stable-Baselines3 to learn an adaptive PID controller for the **PX4 x500** quadrotor. Instead of manually tuning PID gains, an RL agent observes the drone's attitude (roll, pitch, yaw rates) and continuously adjusts **Kp, Ki, Kd** via MAVLink to maintain stability and track attitude setpoints.

The simulation stack is: **PX4 SITL → MicroXRCE-DDS → ROS2 Humble → Gazebo Classic**.

---

## Table of Contents

- [System Architecture](#-system-architecture)
- [Requirements](#-requirements)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Configuration](#-configuration)
- [Training](#-training)
- [Testing a Trained Model](#-testing-a-trained-model)
- [Monitoring with TensorBoard](#-monitoring-with-tensorboard)
- [Troubleshooting](#-troubleshooting)

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        FULL SYSTEM STACK                        │
│                                                                 │
│  ┌───────────┐   DDS Bridge    ┌────────────────────────────┐  │
│  │  PX4 SITL │◄───────────────►│     ROS2 Humble            │  │
│  │  (x500)   │   MicroXRCE    │  /fmu/out/vehicle_attitude  │  │
│  └─────┬─────┘                │  /fmu/out/vehicle_ang_vel   │  │
│        │ MAVLink UDP          └──────────┬─────────────────┘  │
│        │ (14540)                         │ subscribe           │
│  ┌─────▼─────┐                ┌──────────▼─────────────────┐  │
│  │  Gazebo   │                │     DronePIDEnv (Gym)       │  │
│  │ Simulator │                │  ┌────────┐  ┌──────────┐  │  │
│  └───────────┘                │  │  Obs   │  │  Reward  │  │  │
│                                │  │(4 dim) │  │  Calc.   │  │  │
│  PID Params sent               │  └────────┘  └──────────┘  │  │
│  via MAVLink ◄─────────────── │  ┌──────────────────────┐   │  │
│  (MC_ROLLRATE_P/I/D)          │  │   PPO Agent (SB3)    │   │  │
│                                │  │  action: ΔKp,ΔKi,ΔKd │   │  │
│                                │  └──────────────────────┘   │  │
│                                └────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

| Component | Role |
|---|---|
| **PX4 SITL** | Real drone firmware running in simulation |
| **Gazebo Classic** | 3D physics simulation environment |
| **MicroXRCE-DDS Agent** | Bridge between PX4 uORB and ROS2 DDS |
| **ROS2 Humble** | Middleware for sensor data subscription |
| **PPO (SB3)** | RL algorithm that outputs PID gain deltas |
| **pymavlink** | Sends ARM / TAKEOFF / PID parameter commands |

---

## 📋 Requirements

### Hardware
| Resource | Minimum | Recommended |
|---|---|---|
| CPU | 4 cores | 8+ cores |
| RAM | 8 GB | 16 GB |
| GPU | — | NVIDIA (CUDA) |
| Disk | 30 GB free | 50 GB free |

### Software
| Package | Version | Install |
|---|---|---|
| Ubuntu | 22.04 LTS | [ubuntu.com](https://ubuntu.com/) |
| ROS2 | Humble Hawksbill | [docs.ros.org](https://docs.ros.org/en/humble/Installation.html) |
| PX4-Autopilot | ≥ v1.14 | [PX4 Dev Guide](https://docs.px4.io/main/en/dev_setup/dev_env_linux_ubuntu.html) |
| Gazebo | Classic 11 | bundled with PX4 |
| Micro-XRCE-DDS-Agent | latest | [GitHub](https://github.com/eProsima/Micro-XRCE-DDS-Agent) |
| Python | ≥ 3.10 | bundled with Ubuntu 22.04 |

---

## 🛠 Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/drone_rl_ws.git
cd drone_rl_ws
```

### 2. Install Python dependencies

```bash
pip install stable-baselines3[extra] pymavlink gymnasium numpy matplotlib tensorboard
```

### 3. Add `px4_msgs` to the workspace

`px4_msgs` provides the ROS2 message types used by PX4. Clone it into `src/` if it is not already present:

```bash
cd src/
git clone https://github.com/PX4/px4_msgs.git --branch release/1.14
cd ..
```

### 4. Build the workspace

```bash
colcon build --symlink-install
source install/setup.bash
```

> **Tip:** Add the source line to your shell profile so you don't have to run it in every new terminal:
> ```bash
> echo "source ~/drone_rl_ws/install/setup.bash" >> ~/.bashrc
> ```

---

## ⚡ Quick Start

You need **three separate terminals** running simultaneously, started in this exact order.

### Terminal 1 — PX4 SITL + Gazebo

```bash
cd ~/PX4-Autopilot
make px4_sitl gz_x500
```

Wait until the Gazebo window opens and the PX4 console shows:

```
[commander] Ready for takeoff!
```

> **First-time setup only** — run these commands once inside the PX4 console to disable safety checks that would block headless simulation:
> ```
> param set COM_ARM_MAG_ANG -1
> param set COM_ARM_WO_GPS 1
> param set NAV_DLL_ACT 0
> param set NAV_RCL_ACT 0
> param set COM_PREARM_MODE 0
> param save
> ```

---

### Terminal 2 — MicroXRCE-DDS Bridge

```bash
MicroXRCEAgent udp4 -p 8888
```

Verify the bridge is working:

```bash
# In a separate shell
source /opt/ros/humble/setup.bash
ros2 topic list | grep fmu
```

You should see topics like `/fmu/out/vehicle_attitude`.

---

### Terminal 3 — Start Training

```bash
cd ~/drone_rl_ws
source install/setup.bash
ros2 run rl_pid_tuner train
```

The agent will start arming, taking off, and tuning PID gains automatically. Checkpoints are saved every 10,000 steps to `checkpoints/`.

---

## 📁 Project Structure

```
drone_rl_ws/
├── src/
│   ├── rl_pid_tuner/                  # Main RL package
│   │   ├── rl_pid_tuner/
│   │   │   ├── config.py              # All hyperparameters & constants
│   │   │   ├── drone_env.py           # Gymnasium environment (Gym API)
│   │   │   ├── train.py               # PPO training entry point
│   │   │   ├── test_model.py          # Model evaluation + plots
│   │   │   ├── pid_manager.py         # MAVLink PID parameter sender
│   │   │   ├── ros_manager.py         # ROS2 topic subscriber
│   │   │   ├── reward_calculator.py   # Reward function
│   │   │   ├── metrics_tracker.py     # Episode metrics logging
│   │   │   └── training_visualizer.py # Post-training chart generator
│   │   ├── package.xml
│   │   └── setup.py
│   └── px4_msgs/                      # PX4 ROS2 message definitions
├── checkpoints/                       # Auto-saved model checkpoints
│   ├── ppo_drone_pid_10000_steps.zip
│   ├── ppo_drone_pid_20000_steps.zip
│   └── ...
├── results/                           # Training metrics & plots
│   ├── training_metrics.json
│   └── training_metrics_comparison.png
├── ppo_drone_tensorboard/             # TensorBoard log directory
└── README.md
```

---

## ⚙️ Configuration

All parameters are centralized in [`src/rl_pid_tuner/rl_pid_tuner/config.py`](src/rl_pid_tuner/rl_pid_tuner/config.py).

<details>
<summary><strong>PID Parameters</strong></summary>

```python
BASE_KP = 0.15            # Starting Kp value
BASE_KI = 0.05            # Starting Ki value
BASE_KD = 0.01            # Starting Kd value

KP_MIN, KP_MAX = 0.05, 2.0    # Allowed Kp range
KI_MIN, KI_MAX = 0.002, 0.10  # Allowed Ki range
KD_MIN, KD_MAX = 0.001, 0.008 # Allowed Kd range
```

</details>

<details>
<summary><strong>PPO Hyperparameters</strong></summary>

```python
PPO_LEARNING_RATE   = 3e-4      # Adam optimizer step size
PPO_TOTAL_TIMESTEPS = 200_000   # Total environment steps
PPO_ENT_COEF        = 0.01      # Entropy coefficient (exploration)
PPO_CLIP_RANGE      = 0.2       # PPO clip ratio
PPO_TENSORBOARD_LOG = './ppo_drone_tensorboard/'
```

</details>

<details>
<summary><strong>Reward Weights</strong></summary>

```python
R_ATTITUDE_WEIGHT  = 3.0     # Penalty for attitude error (roll/pitch)
R_RATE_WEIGHT      = 2.0     # Penalty for high angular rates
R_STABILITY_BONUS  = 20.0    # Bonus reward for sustained stability
R_CRASH_PENALTY    = 5000.0  # Heavy penalty on crash (|angle| > 30°)
```

</details>

<details>
<summary><strong>Episode & Crash Thresholds</strong></summary>

```python
STABLE_ANGLE_THRESHOLD = 2.0    # Angle < 2° is considered stable
CRASH_ANGLE_THRESHOLD  = 30.0   # Angle > 30° triggers episode reset
MAX_STEPS_PER_EPISODE  = 1500   # Maximum steps before truncation
```

</details>

---

## 🏋️ Training

### Start / Resume Training

```bash
ros2 run rl_pid_tuner train
```

Training will:
1. Auto-arm and take off the simulated drone.
2. Run PPO for `PPO_TOTAL_TIMESTEPS` steps (default: 200,000).
3. Save a checkpoint every **10,000 steps** to `checkpoints/`.
4. On completion (or `Ctrl+C`), save the final model and generate training plots in `results/`.

### Stopping Safely

Press `Ctrl+C` at any time. The model is saved as `ppo_drone_pid_model_interrupted.zip` before exiting.

---

## 🧪 Testing a Trained Model

```bash
ros2 run rl_pid_tuner test_model
```

The test script runs **500 steps** through a setpoint-tracking scenario:

| Steps | Setpoint |
|---|---|
| 0 – 99 | Roll = 0° (hover) |
| 100 – 299 | Roll = **+15°** (step change) |
| 300 – 499 | Roll = **−15°** (reverse step) |

Results are saved to `adaptive_pid_test_results.png` with four subplots: PID gains over time, reward signal, roll tracking, and pitch stability.

**To test a specific checkpoint**, edit the last line of `test_model.py`:

```python
test_with_chart(model_path="checkpoints/ppo_drone_pid_60000_steps", max_steps=500)
```

---

## 📊 Monitoring with TensorBoard

```bash
cd ~/drone_rl_ws
tensorboard --logdir ppo_drone_tensorboard/
```

Open `http://localhost:6006` in your browser.

### Key Metrics

| Metric | Description | Target |
|---|---|---|
| `rollout/ep_rew_mean` | Average episode reward | Higher is better |
| `rollout/ep_len_mean` | Average episode length (steps) | Should approach `MAX_STEPS` |
| `train/explained_variance` | How well the critic predicts returns | → 1.0 |
| `train/entropy_loss` | Exploration entropy | → 0 as policy converges |
| `train/approx_kl` | Policy update magnitude | Should stay < 0.05 |

---

## 🔍 Debugging

```bash
# Live IMU data from ROS2
ros2 run rl_pid_tuner state_listener

# Raw topic inspection
ros2 topic echo /fmu/out/vehicle_attitude
ros2 topic echo /fmu/out/vehicle_angular_velocity
```

---

## ❗ Troubleshooting

<details>
<summary><strong>No heartbeat received from PX4</strong></summary>

Make sure PX4 SITL is running and the console shows `Ready for takeoff!` **before** starting training. Check the MAVLink port:

```bash
netstat -uln | grep 14540
```

</details>

<details>
<summary><strong>ImportError: No module named 'px4_msgs'</strong></summary>

Rebuild and source:

```bash
cd ~/drone_rl_ws
colcon build --packages-select px4_msgs rl_pid_tuner
source install/setup.bash
```

</details>

<details>
<summary><strong>Drone fails to ARM</strong></summary>

Re-apply the PX4 safety parameter overrides in the PX4 console:

```
param set COM_ARM_MAG_ANG -1
param set COM_PREARM_MODE 0
param save
```

</details>

<details>
<summary><strong>Training is very slow (< 5 FPS)</strong></summary>

The PPO model is likely running on CPU. Verify your CUDA installation and confirm `device="cuda"` is set in `train.py`. Check GPU usage with `nvidia-smi`.

</details>

<details>
<summary><strong>Stale processes after Ctrl+C</strong></summary>

Kill all related processes before restarting:

```bash
pkill -f px4
pkill -f gz_server
pkill -f MicroXRCEAgent
```

</details>

---

## 📚 References

- [PX4 Developer Guide](https://docs.px4.io/main/en/)
- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Gymnasium API Reference](https://gymnasium.farama.org/)
- [ROS2 Humble Documentation](https://docs.ros.org/en/humble/)
- [Micro-XRCE-DDS-Agent](https://github.com/eProsima/Micro-XRCE-DDS-Agent)

---

## 📄 License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.
