import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from cv_bridge import CvBridge

from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, PoseStamped
from scipy.spatial.transform import Rotation as R


import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, dim_obs=6, dim_action=2, hidden_dim=192, input_w=32, input_h=24):
        super().__init__()
        self.conv_net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=2, stride=2, bias=False),  
            nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, kernel_size=3, bias=False), 
            nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, kernel_size=3, bias=False), 
            nn.LeakyReLU(0.05),
            nn.Flatten()
        )
        
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_h, input_w)
            out = self.conv_net(dummy)
            self.conv_out_dim = out.shape[1]
        self.fc_visual = nn.Linear(self.conv_out_dim, 192, bias=False)
        self.fc_state = nn.Linear(dim_obs, 64)
        self.fc_state.weight.data.mul_(0.5)
        self.gru = nn.GRUCell(192 + 64, hidden_dim)
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.LeakyReLU(0.05),
            nn.Linear(128, dim_action),
            nn.Tanh() 
        )
        self.action_head[2].weight.data.mul_(0.01)
        self.max_v = 5.0      
        self.max_omega = 3.0 

    def reset(self):
        pass

    def forward(self, depth, state, h=None):
        B = depth.size(0)
        visual_feat = self.fc_visual(self.conv_net(depth))
        state_feat = F.leaky_relu(self.fc_state(state), 0.05)
        fusion = torch.cat([visual_feat, state_feat], dim=1)
        if h is None:
            h = torch.zeros(B, self.gru.hidden_size, device=depth.device, dtype=depth.dtype)
        h_new = self.gru(fusion, h)
        raw_action = self.action_head(h_new)
        v = (raw_action[:, 0:1] + 1.0) / 2.0 * self.max_v 
        omega = raw_action[:, 1:2] * self.max_omega
        action = torch.cat([v, omega], dim=1)
        return action, h_new
    

class WheelbotInferenceNode(Node):
    def __init__(self):
        super().__init__('wheelbot_inference_node')
        

        self.declare_parameter('model_path', 'save/checkpoint_base00_30000.pth') 
        self.declare_parameter('device', 'cuda') 
        

        self.model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.device_name = self.get_parameter('device').get_parameter_value().string_value
        self.device = torch.device(self.device_name if torch.cuda.is_available() else 'cpu')
        
        self.get_logger().info(f"Using device: {self.device}")
        

        self.current_pose = None 
        self.current_vel = 0.0   
        self.goal_pose = [10.0, -2.0]  
        self.gru_h = None
        
        self.bridge = CvBridge()
        self.load_model()


        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        # --- ROS2 Sub ---
        self.odom_sub = self.create_subscription(Odometry, "/odom", self.odom_callback, qos_sensor)
        self.depth_sub = self.create_subscription(Image, "/camera/depth/image", self.depth_callback, qos_sensor)
        self.goal_sub = self.create_subscription(PoseStamped, "/goal_pose", self.goal_callback, 1)

        # 2. ROS2 Pub ---
        self.ctrl_pub = self.create_publisher(Twist, "/cmd_vel", 1)
        
        self.get_logger().info("Wheelbot Inference Node Initialized.")


        self.last_omega = 0.0
        self.smooth_alpha = 0.8

    def load_model(self):
        try:
            self.model = Model(dim_obs=6, dim_action=2, input_w=32, input_h=24).to(self.device)
            checkpoint = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
            self.model.eval()
            self.get_logger().info(f"Model loaded successfully from {self.model_path}")
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")

    def odom_callback(self, msg: Odometry):


        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        

        q = msg.pose.pose.orientation
        rot = R.from_quat([q.x, q.y, q.z, q.w])
        yaw = rot.as_euler('zxy')[0] 
        
        self.current_pose = np.array([x, y, yaw])
        

        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        self.current_vel = np.sqrt(vx**2 + vy**2)

    def goal_callback(self, msg: PoseStamped):
        x = msg.pose.position.x
        y = msg.pose.position.y
        new_goal = np.array([x, y])


        if self.goal_pose is not None:
            old_goal = np.array(self.goal_pose)
            dist = np.linalg.norm(new_goal - old_goal)
            if dist < 1.0:
                return
            
        self.goal_pose = new_goal
        self.get_logger().info(f"New goal received: [{x:.2f}, {y:.2f}]")
    

        self.gru_h = None

    def depth_callback(self, msg: Image):
        if self.current_pose is None or self.goal_pose is None:
            return 


        try:
            #  16UC1 (mm) & 32FC1 (m)
            if "16UC" in msg.encoding:
                cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                cv_image = cv_image.copy() 
                cv_image[cv_image == 0] = 10000 
                
                depth_in_meters = cv_image.astype(np.float32) / 1000.0
                
            elif "32FC" in msg.encoding:
                cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                depth_in_meters = cv_image.copy()
                depth_in_meters = np.nan_to_num(depth_in_meters, nan=10.0, posinf=10.0, neginf=0.1)
                
            else:
                self.get_logger().error(f"Unsupported encoding: {msg.encoding}")
                return

        except Exception as e:
            self.get_logger().error(f"CV Bridge Error: {e}")
            return

        input_h, input_w = 24, 32
        depth_resized = cv2.resize(depth_in_meters, (input_w, input_h), interpolation=cv2.INTER_AREA)
        depth_tensor = torch.from_numpy(depth_resized).float().to(self.device)
        # (B, C, H, W) （1, 1, 24, 32）
        depth_tensor = depth_tensor.unsqueeze(0).unsqueeze(0)
        depth_input = 3.0 / depth_tensor.clamp(0.2, 10.0) -0.6

        dx = self.goal_pose[0] - self.current_pose[0]
        dy = self.goal_pose[1] - self.current_pose[1]
        
        yaw = self.current_pose[2]
        cos_th = np.cos(yaw)
        sin_th = np.sin(yaw)
        
        # global frame to local frame
        local_x = dx * cos_th + dy * sin_th
        local_y = dx * (-sin_th) + dy * cos_th

        dist_target = np.sqrt(local_x**2 + local_y**2)

        dist_target = np.sqrt(local_x**2 + local_y**2)

        max_dist = 10.0
        if dist_target > max_dist:
            scale = max_dist / dist_target
            local_x = local_x * scale
            local_y = local_y * scale
            dist_target = max_dist
        
        if dist_target < 1.0:
            self.publish_stop()
            # self.goal_pose = None 
            return
        
        # map size 10m x 10m
        state_list = [
            local_x / 10.0,
            local_y / 10.0,
            cos_th,
            sin_th,
            dist_target / 10.0,
            self.current_vel
        ]
        
        state_tensor = torch.tensor(state_list, dtype=torch.float32, device=self.device).unsqueeze(0) # (1, 6)


        with torch.no_grad():
            # action, _, self.gru_h = self.model(depth_input, state_tensor, self.gru_h)
            action, self.gru_h = self.model(depth_input, state_tensor, self.gru_h)
            
            v_cmd = action[0, 0].item()
            w_cmd = action[0, 1].item()

            # filtered_w = self.smooth_alpha * self.last_omega + (1.0 - self.smooth_alpha) * w_cmd
            # self.last_omega = filtered_w 

        # cmd_vel pub
        twist = Twist()
        twist.linear.x = float(v_cmd)
        # twist.angular.z = float(filtered_w)
        twist.angular.z = float(w_cmd)
        self.ctrl_pub.publish(twist)

    def publish_stop(self):
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.ctrl_pub.publish(twist)

def main(args=None):
    rclpy.init(args=args)
    node = WheelbotInferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_stop()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()