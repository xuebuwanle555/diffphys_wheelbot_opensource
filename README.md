# Differentiable Physics-Based Wheeled Robot Simulation

This repository contains the core training code, differentiable physics environment, and deployment scripts for our proposed **Diff-Wheelbot** model.

## 🚀 Prerequisites
Before running the simulation, you **must** have the following components installed and configured:

1. **[YOPO-Sim (Unity Simulator)](https://github.com/tju-aerial-robotics/yopo-sim)**: The core visual simulation environment.
2. **[ROS-TCP-Endpoint](https://github.com/Unity-Technologies/ROS-TCP-Endpoint)**: The essential communication bridge between ROS2 and Unity.

## Acknowledgements
We would like to express our sincere gratitude to the authors of the paper **"Back to Newton"** from **Shanghai Jiao Tong University (SJTU)**. Our differentiable physics implementation is heavily inspired by and modified upon their foundational open-source codebase. 

## Code Structure
```text
diffphyswheelbot_sim_ws
└── src
    ├── dynamics_kerner.cu  # Robot dynamics formulation
    ├── quadsim_kernel.cu   # Physics simulation environment
    ├── quadsim.cpp         # CUDA to Python interface definition
    ├── setup.py            # Build script for CUDA extensions
    ├── test.py             # Physics gradient testing script
├── diffphys_wheelbot_ros2.py    # Model deployment script
├── env_cuda.py             # Physics simulation environment configuration
├── model.py                # Network architecture
├── train.py                # Core training script

## Environment Setup
The code is tested with the following environment:
- **PyTorch** 2.9.1
- **Python** 3.10.12
- **CUDA** 12.8
- **ROS2 Humble** ## Dependencies & Reproduction
To fully reproduce the model evaluation and visualize the simulation, you will need to set up the Unity simulator and the ROS2 communication bridge.

1. **YOPO-Sim (Unity Simulator)**: Required for visual evaluation. Please ensure you have the YOPO-Sim environment ready.
2. **ROS-TCP-Endpoint**: Required for the communication between our ROS2 node and the Unity simulator.

### 1. Compile CUDA Extensions
First, compile the differentiable physics CUDA kernels:
```bash
pip install -e src
# or
cd src 
python3 setup.py develop --user
```

### 2. Build & Run ROS2 TCP Endpoint
Clone and build the `ROS-TCP-Endpoint` package to establish the communication bridge:
```bash
git clone [https://github.com/Unity-Technologies/ROS-TCP-Endpoint.git](https://github.com/Unity-Technologies/ROS-TCP-Endpoint.git)
cd ..
colcon build --packages-select ros_tcp_endpoint
source install/setup.bash
```
Launch the endpoint server (Ensure this is running before starting the Unity simulator):
```bash
ros2 run ros_tcp_endpoint default_server_endpoint --ros-args -p ROS_IP:=127.0.0.1 -p ROS_TCP_PORT:=10000
```

### 3. Run the Simulation & Training
1. Start the **YOPO-Sim** Unity executable/editor and enter the simulation scene.
2. Once the ROS2 endpoint and Unity simulator are connected, open a new terminal and run the training or deployment script:
```bash
# To train the Diff-Wheel model
python3 train.py

# To deploy and evaluate the trained model
python3 diffphys_wheelbot.py
```