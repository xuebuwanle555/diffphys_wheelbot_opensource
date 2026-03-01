import torch
import numpy as np
import quadsim_cuda 

class DiffDriveDynamics(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p_2d, v, theta, omega, dt, grad_decay):
        p_2d = p_2d.contiguous()
        v = v.contiguous()
        theta = theta.contiguous()
        omega = omega.contiguous()
        
        ctx.save_for_backward(v, theta)
        ctx.dt = dt
        ctx.grad_decay = grad_decay
        
        results = quadsim_cuda.run_forward(p_2d, v, theta, omega, dt)
        return results[0], results[1], results[2], results[3]

    @staticmethod
    def backward(ctx, d_p_next, d_v_next, d_theta_next, d_omega_next):
        v, theta = ctx.saved_tensors
        dt = ctx.dt
        grad_decay = ctx.grad_decay
        
        grads = quadsim_cuda.run_backward(
            v.contiguous(),      
            theta.contiguous(), 
            d_p_next.contiguous(), 
            d_v_next.contiguous(), 
            d_theta_next.contiguous(), 
            grad_decay, dt
        )
        
        d_p, d_v, d_theta, d_omega = grads[0], grads[1], grads[2], grads[3]
        if d_omega_next is not None:
            d_omega += d_omega_next

        return d_p, d_v, d_theta, d_omega, None, None

class Env:
    def __init__(self, batch_size, width, height, grad_decay, device,
                 fov_x_half_tan=0.82, 
                 single=False, gate=False, ground_voxels=True, scaffold=False, pitch_noise=0.349): # 弧度制，0.26约15度
        self.batch_size = batch_size
        self.width = width
        self.height = height
        self.device = device
        self.grad_decay = grad_decay
        self.fov_x_half_tan = fov_x_half_tan
        self.ground_voxels = ground_voxels 
        self.camera_height = 0.25 
        self.dtype = torch.float32
        self.pitch_noise = pitch_noise 
        
        self.p = torch.zeros((batch_size, 3), device=device)
        self.v = torch.zeros((batch_size, 1), device=device)
        self.theta = torch.zeros((batch_size, 3), device=device)
        self.omega = torch.zeros((batch_size, 3), device=device)
        self.R = torch.eye(3, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
        self.p_target = torch.zeros((batch_size, 3), device=device)

        self.R_cam = torch.eye(3, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
        
        self.single = single
        self.gate = gate
        self.scaffold = scaffold
        
        self.cyl = torch.zeros((self.batch_size, 0, 3), device=self.device)
        self.cyl_h = torch.zeros((self.batch_size, 0, 3), device=self.device)
        self.balls = torch.zeros((self.batch_size, 0, 4), device=self.device) 
        self.voxels = torch.zeros((self.batch_size, 0, 6), device=self.device) 
        
        self.canvas = torch.zeros((batch_size, height, width), device=device)
        self.flow = torch.zeros((batch_size, 2, height, width), device=device)
        self.nearest_pt = torch.zeros((batch_size, 3), device=device)
        
        self.p_old = self.p.clone()
        self.R_old = self.R.clone()
        
        self.n_drones_per_group = 1 

        self.drone_radius = 0.15   

    def randomize_obstacles(self):
        if self.single:
            self.cyl = torch.zeros((self.batch_size, 0, 6), device=self.device)
            self.balls = torch.zeros((self.batch_size, 0, 8), device=self.device)
            self.voxels = torch.zeros((self.batch_size, 0, 12), device=self.device)
            return

        start_pos = self.p[:, :2]      
        end_pos = self.p_target[:, :2] 
        safe_margin_sq = 1.5 ** 2      
        
        def generate_safe_coords(num_obs):
            coords = (torch.rand((self.batch_size, num_obs, 2), device=self.device) - 0.5) * 20.0
            while True:
                d_start_sq = ((coords - start_pos.unsqueeze(1)) ** 2).sum(dim=-1)
                d_end_sq = ((coords - end_pos.unsqueeze(1)) ** 2).sum(dim=-1)
                
                conflict_mask = (d_start_sq < safe_margin_sq) | (d_end_sq < safe_margin_sq)
                
                if not conflict_mask.any():
                    break
                n_conflicts = conflict_mask.sum()
                new_coords = (torch.rand((n_conflicts, 2), device=self.device) - 0.5) * 20.0
                coords[conflict_mask] = new_coords
                
            return coords

        n_cyl = 25 
        cyl_xy = generate_safe_coords(n_cyl) 
        
        min_r, max_r = 0.2, 0.6

        cyl_r = torch.rand((self.batch_size, n_cyl, 1), device=self.device) * (max_r - min_r) + min_r
        
        self.cyl = torch.cat([cyl_xy, cyl_r], dim=-1)

        n_balls = 15
        ball_xy = generate_safe_coords(n_balls)
        
        ball_r = torch.rand((self.batch_size, n_balls, 1), device=self.device) * 0.3 + 0.3

        ball_z = ball_r.clone() 
        
        ball_zr = torch.cat([ball_z, ball_r], dim=-1) # (B, N, 2)
        self.balls = torch.cat([ball_xy, ball_zr], dim=-1)

        n_vox = 15
        vox_xy = generate_safe_coords(n_vox)
        
        vox_rx = torch.rand((self.batch_size, n_vox, 1), device=self.device) * 0.4 + 0.3
        vox_ry = torch.rand((self.batch_size, n_vox, 1), device=self.device) * 0.4 + 0.3
        vox_rz = torch.full((self.batch_size, n_vox, 1), 0.5, device=self.device)
        vox_z = vox_rz.clone()
        
        vox_params = torch.cat([vox_z, vox_rx, vox_ry, vox_rz], dim=-1)
        
        obstacles_vox = torch.cat([vox_xy, vox_params], dim=-1)

        if self.ground_voxels:
            ground = torch.zeros((self.batch_size, 1, 6), device=self.device)
            ground[:, :, 0:3] = torch.tensor([0.0, 0.0, -0.05], device=self.device)
            ground[:, :, 3:6] = torch.tensor([40.0, 40.0, 0.05], device=self.device)
            self.voxels = torch.cat([ground, obstacles_vox], dim=1)
        else:
            self.voxels = obstacles_vox

        self.cyl_h = torch.zeros((self.batch_size, 0, 3), device=self.device)

    def reset(self):
        # 1. start 
        start_noise = (torch.rand(self.batch_size, 2, device=self.device) - 0.5) * 1.0
        start_base = torch.tensor([-9.0, -9.0], device=self.device).expand(self.batch_size, 2)
        
        self.p = torch.zeros((self.batch_size, 3), device=self.device)
        self.p[:, :2] = start_base + start_noise
        self.p[:, 2] = self.camera_height

        # goal
        target_noise = (torch.rand(self.batch_size, 2, device=self.device) - 0.5) * 1.0
        target_base = torch.tensor([9.0, 9.0], device=self.device).expand(self.batch_size, 2)
        
        self.p_target = torch.zeros((self.batch_size, 3), device=self.device)
        self.p_target[:, :2] = target_base + target_noise
        self.p_target[:, 2] = self.camera_height 
        

        self.randomize_obstacles()
        

        self.v = torch.zeros((self.batch_size, 1), device=self.device)
        self.omega = torch.zeros((self.batch_size, 3), device=self.device)
        self.theta = torch.zeros((self.batch_size, 3), device=self.device)


        vec_to_target = self.p_target[:, :2] - self.p[:, :2]
        ideal_yaw = torch.atan2(vec_to_target[:, 1], vec_to_target[:, 0])
        

        yaw_noise = (torch.rand(self.batch_size, device=self.device) - 0.5) * 0.35
        self.theta[:, 2] = ideal_yaw + yaw_noise

        self.R = quadsim_cuda.update_state_vec(self.theta)


        rand_pitch = (torch.rand(self.batch_size, device=self.device) - 0.5) * 2.0 *self.pitch_noise

        c = torch.cos(rand_pitch)
        s = torch.sin(rand_pitch)
        zeros = torch.zeros_like(c)
        ones = torch.ones_like(c)
        
        self.R_cam = torch.stack([
            c, zeros, -s,
            zeros, ones, zeros,
            s, zeros, c
        ], dim=-1).reshape(self.batch_size, 3, 3)
        
        self.p_old = self.p.clone()
        self.R_old = self.R.clone()

    def run(self, action, dt):
        self.p_old = self.p.clone()
        self.R_old = self.R.clone()
        
        v_cmd = action[:, 0:1] 
        w_cmd = action[:, 1:2] 

        zeros = torch.zeros_like(v_cmd)
        omega_in = torch.cat([zeros, zeros, w_cmd], dim=1)


        # v_cmd_target = action[:, 0:1] 
        # w_cmd_target = action[:, 1:2]
        # max_acc_v = 2.0
        # max_acc_w = 3.0
        # dv = v_cmd_target - self.v
        # dw = w_cmd_target - self.omega[:, 2:3] 
        # dv_clamped = torch.clamp(dv, -max_acc_v * dt, max_acc_v * dt)
        # dw_clamped = torch.clamp(dw, -max_acc_w * dt, max_acc_w * dt)
        # v_actual = self.v + dv_clamped
        # w_actual = self.omega[:, 2:3] + dw_clamped
        # zeros = torch.zeros_like(v_actual)
        # omega_in = torch.cat([zeros, zeros, w_actual], dim=1)
        
        p_next_2d, _, theta_next, _ = DiffDriveDynamics.apply(
            self.p[:, :2], 
            # v_actual,
            v_cmd,        
            self.theta, 
            omega_in, 
            dt, 
            self.grad_decay
        )
        
        self.p = torch.cat([p_next_2d, self.p[:, 2:3]], dim=1)
        self.theta = theta_next
        # self.v = v_actual
        self.v = v_cmd      
        self.omega = omega_in
        
        self.R = quadsim_cuda.update_state_vec(self.theta)

    def render(self, dt):
        quadsim_cuda.render(
            self.canvas, self.flow,
            self.balls, self.cyl, self.cyl_h, 
            self.voxels, 
            self.R @ self.R_cam,   # current camera R
            self.R_old @ self.R_cam, # old camera R 
            self.p, self.p_old,
            self.drone_radius, self.n_drones_per_group,
            self.fov_x_half_tan
        )
        # depth = 1.0 / (self.canvas.unsqueeze(1) + 1e-5)
        #  (B, H, W) -> (B, 1, H, W)
        depth = self.canvas.unsqueeze(1) + 1e-5
        return depth, self.flow

    def find_vec_to_nearest_pt(self):
        nearest_pt_ex = self.nearest_pt.unsqueeze(0)
        pos_ex = self.p.unsqueeze(0)
        
        if self.ground_voxels and self.voxels.shape[1] > 0:
            collision_voxels = self.voxels[:, 1:, :].contiguous()
        else:
            collision_voxels = self.voxels
        
        quadsim_cuda.find_nearest_pt(
            nearest_pt_ex,
            self.balls, self.cyl, self.cyl_h, 
            collision_voxels, 
            pos_ex,
            self.drone_radius, self.n_drones_per_group
        )
        
        vec = nearest_pt_ex[0] - self.p
        return vec