#!/usr/bin/env python3
"""
渲染 96 个标准视角图像的脚本
基于 FAL Qwen-Image-Edit-2511-Multiple-Angles-LoRA 的相机位置定义:
- 8 个视角方向 (Azimuth): front, front-right, right, back-right, back, back-left, left, front-left
- 4 个高度角度 (Elevation): low-angle, eye-level, elevated, high-angle
- 3 个拍摄距离 (Distance): close-up, medium, wide

总计: 8 × 4 × 3 = 96 个相机位置
"""

import os
import sys
import json
import math
import argparse
import numpy as np
from datetime import datetime
from plyfile import PlyData

import torch
import torchvision

import gsplat

VIEW_DIRECTIONS = {
    "front": 0,
    "front-right": 45,
    "right": 90,
    "back-right": 135,
    "back": 180,
    "back-left": 225,
    "left": 270,
    "front-left": 315,
}

# 4 个高度角度 (仰角 Elevation)
HEIGHT_ANGLES = {
    "low-angle": -20,      # 仰拍
    "eye-level": 0,        # 平视 (基准)
    "elevated": 25,        # 略微俯拍
    "high-angle": 50,      # 俯拍
}

# 3 个拍摄距离
SHOT_SIZES = {
    "close-up": 0.6,       # 近景
    "medium": 1.0,         # 中景 (基准)
    "wide": 1.8,           # 远景
}


class PipelineParams:
    def __init__(self):
        self.debug = False
        self.compute_cov3D_python = False
        self.convert_SHs_python = False
        self.antialiasing = False


class SimpleGaussianModel:
    """简化的高斯模型加载器"""
    def __init__(self, ply_path, sh_degree=3):
        self.max_sh_degree = sh_degree
        self.active_sh_degree = sh_degree
        self._load_ply(ply_path)
    
    def _load_ply(self, path):
        plydata = PlyData.read(path)
        
        xyz = np.stack((
            np.asarray(plydata.elements[0]["x"]),
            np.asarray(plydata.elements[0]["y"]),
            np.asarray(plydata.elements[0]["z"])
        ), axis=1)
        
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]
        
        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])
        
        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split('_')[-1]))
        
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))
        
        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])
        
        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])
        
        self._xyz = torch.tensor(xyz, dtype=torch.float, device="cuda")
        self._features_dc = torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous()
        self._features_rest = torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous()
        self._opacity = torch.tensor(opacities, dtype=torch.float, device="cuda")
        self._scaling = torch.tensor(scales, dtype=torch.float, device="cuda")
        self._rotation = torch.tensor(rots, dtype=torch.float, device="cuda")
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)
    
    @property
    def get_scaling(self):
        return torch.exp(self._scaling)
    
    @property
    def get_rotation(self):
        return torch.nn.functional.normalize(self._rotation)


class SimpleCam:
    """简化的相机类，用于渲染"""
    def __init__(self, width, height, fovy, fovx, znear, zfar, 
                 world_view_transform, full_proj_transform, camera_center):
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        self.camera_center = camera_center


def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
    """计算世界到视图的变换矩阵"""
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    C2W = np.linalg.inv(Rt)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center
    Rt = np.linalg.inv(C2W)
    return np.float32(Rt)


def getProjectionMatrix(znear, zfar, fovX, fovY):
    """计算投影矩阵"""
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))
    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right
    P = torch.zeros(4, 4)
    z_sign = 1.0
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def build_scaling_rotation(s, r):
    """构建缩放旋转矩阵"""
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)
    L[:,0,0] = s[:,0]
    L[:,1,1] = s[:,1]
    L[:,2,2] = s[:,2]
    L = R @ L
    return L


def build_rotation(r):
    """从四元数构建旋转矩阵"""
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])
    q = r / norm[:, None]
    R = torch.zeros((q.size(0), 3, 3), device='cuda')
    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]
    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R


def strip_symmetric(sym):
    """提取对称矩阵的上三角元素"""
    return torch.stack([
        sym[:, 0, 0], sym[:, 0, 1], sym[:, 0, 2],
        sym[:, 1, 1], sym[:, 1, 2], sym[:, 2, 2]
    ], dim=-1)


def eval_sh(deg, sh, dirs):
    """
    评估球谐函数，根据方向计算颜色
    deg: SH阶数
    sh: SH系数 [N, K, 3]，K = (deg+1)^2
    dirs: 方向向量 [N, 3]，已归一化
    """
    C0 = 0.28209479177387814
    C1 = 0.4886025119029199
    C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
    C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435]
    
    result = C0 * sh[:, 0, :]
    
    if deg > 0:
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        result = result - C1 * y * sh[:, 1, :] + C1 * z * sh[:, 2, :] - C1 * x * sh[:, 3, :]
        
        if deg > 1:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = result + \
                C2[0] * xy * sh[:, 4, :] + \
                C2[1] * yz * sh[:, 5, :] + \
                C2[2] * (2.0 * zz - xx - yy) * sh[:, 6, :] + \
                C2[3] * xz * sh[:, 7, :] + \
                C2[4] * (xx - yy) * sh[:, 8, :]
            
            if deg > 2:
                result = result + \
                    C3[0] * y * (3 * xx - yy) * sh[:, 9, :] + \
                    C3[1] * xy * z * sh[:, 10, :] + \
                    C3[2] * y * (4 * zz - xx - yy) * sh[:, 11, :] + \
                    C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12, :] + \
                    C3[4] * x * (4 * zz - xx - yy) * sh[:, 13, :] + \
                    C3[5] * z * (xx - yy) * sh[:, 14, :] + \
                    C3[6] * x * (xx - 3 * yy) * sh[:, 15, :]
    
    return result + 0.5


def render_gaussian(viewpoint_camera, gaussians, bg_color):
    """使用gsplat渲染高斯场景"""
    means = gaussians.get_xyz  # [N, 3]
    quats = gaussians.get_rotation  # [N, 4]
    scales = gaussians.get_scaling  # [N, 3]
    opacities = gaussians.get_opacity.squeeze(-1)  # [N]
    
    # 获取相机中心位置
    cam_pos = viewpoint_camera.camera_center  # [3]
    
    # 计算每个高斯点到相机的方向向量
    dirs = cam_pos.unsqueeze(0) - means  # [N, 3]
    dirs = dirs / (torch.norm(dirs, dim=1, keepdim=True) + 1e-8)  # 归一化
    
    # 使用完整SH评估计算视角相关颜色
    sh_coeffs = gaussians.get_features  # [N, K, 3]
    sh_deg = gaussians.active_sh_degree
    colors = eval_sh(sh_deg, sh_coeffs, dirs)
    colors = colors.clamp(0, 1)
    
    # 构建视图矩阵和投影矩阵
    viewmat = viewpoint_camera.world_view_transform.T  # gsplat expects [4, 4]
    
    W = viewpoint_camera.image_width
    H = viewpoint_camera.image_height
    
    # 内参
    fx = W / (2 * math.tan(viewpoint_camera.FoVx / 2))
    fy = H / (2 * math.tan(viewpoint_camera.FoVy / 2))
    cx = W / 2
    cy = H / 2
    
    K = torch.tensor([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=torch.float32, device="cuda")
    
    # 背景颜色需要扩展为 [C, H, W] 格式
    bg = bg_color.view(3, 1, 1).expand(3, H, W)
    
    # 使用 gsplat 进行光栅化
    rendered, alpha, info = gsplat.rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat.unsqueeze(0),
        Ks=K.unsqueeze(0),
        width=W,
        height=H,
        near_plane=viewpoint_camera.znear,
        far_plane=viewpoint_camera.zfar,
    )
    
    # rendered shape: [1, H, W, 3] -> [3, H, W]
    rendered_image = rendered[0].permute(2, 0, 1)
    alpha_image = alpha[0].permute(2, 0, 1)  # [1, H, W]
    
    # 与背景混合
    rendered_image = rendered_image * alpha_image + bg * (1 - alpha_image)
    
    return rendered_image.clamp(0, 1)


def rotation_matrix_from_angles(azimuth_deg, elevation_deg):
    """
    从方位角和仰角计算旋转矩阵
    azimuth: 水平方向角度，0度为正前方，顺时针增加
    elevation: 垂直方向角度，正值为向上看，负值为向下看
    """
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    
    # 相机看向原点，位于球面上
    # 先绕Y轴旋转(方位角)，再绕X轴旋转(仰角)
    
    # 旋转矩阵: R = Rx(elevation) @ Ry(azimuth)
    cos_a, sin_a = math.cos(azimuth), math.sin(azimuth)
    cos_e, sin_e = math.cos(elevation), math.sin(elevation)
    
    # Ry (绕Y轴)
    Ry = np.array([
        [cos_a, 0, sin_a],
        [0, 1, 0],
        [-sin_a, 0, cos_a]
    ])
    
    # Rx (绕X轴)
    Rx = np.array([
        [1, 0, 0],
        [0, cos_e, -sin_e],
        [0, sin_e, cos_e]
    ])
    
    R = Rx @ Ry
    return R


def create_camera_pose(center, radius, azimuth_deg, elevation_deg, distance_scale):
    """
    创建相机位姿，兼容原始GS代码的cameras.json格式
    center: 场景中心点
    radius: 基准距离
    azimuth_deg: 方位角 (0=front, 90=right, 180=back, 270=left)
    elevation_deg: 仰角 (正值=向上看，负值=向下看)
    distance_scale: 距离缩放因子
    
    返回: R (旋转矩阵), T (相机位置), position (相机位置)
    """
    actual_radius = radius * distance_scale
    
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    
    # 相机位置 (球坐标转笛卡尔坐标)
    # azimuth=0 -> 相机在+Z方向看向原点
    # elevation=0 -> 相机在XZ平面上
    x = actual_radius * math.cos(elevation) * math.sin(azimuth)
    y = actual_radius * math.sin(elevation)
    z = actual_radius * math.cos(elevation) * math.cos(azimuth)
    
    position = np.array([x, y, z]) + center
    
    # 相机朝向场景中心
    forward = center - position
    forward = forward / np.linalg.norm(forward)
    
    # 计算右向量和上向量
    world_up = np.array([0, -1, 0])  # Y轴向下
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        world_up = np.array([1, 0, 0])
        right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    
    # 构建相机旋转矩阵 (camera-to-world)
    # R的列向量是相机坐标轴在世界坐标系中的方向
    # 相机坐标系: X=right, Y=up, Z=-forward (OpenGL约定)
    R_c2w = np.stack([right, up, -forward], axis=1)
    
    # 对于getWorld2View2，需要传入R和T
    # 其中R是相机的旋转矩阵(camera-to-world)，T是相机位置
    R = R_c2w
    T = position  # getWorld2View2会正确处理这个
    
    return R, T, position


def generate_96_cameras(scene_center, base_radius, width, height, fov_deg=50):
    """
    生成 96 个标准相机位姿
    """
    cameras = []
    fovy = math.radians(fov_deg)
    fovx = 2 * math.atan(math.tan(fovy / 2) * width / height)
    
    znear = 0.01
    zfar = 100.0
    
    for view_name, azimuth in VIEW_DIRECTIONS.items():
        for height_name, elevation in HEIGHT_ANGLES.items():
            for shot_name, distance_scale in SHOT_SIZES.items():
                R, T, position = create_camera_pose(
                    scene_center, base_radius, azimuth, elevation, distance_scale
                )
                
                # 计算变换矩阵
                world_view_transform = torch.tensor(
                    getWorld2View2(R, T)
                ).transpose(0, 1).cuda().float()
                
                projection_matrix = getProjectionMatrix(
                    znear=znear, zfar=zfar, fovX=fovx, fovY=fovy
                ).transpose(0, 1).cuda().float()
                
                full_proj_transform = world_view_transform @ projection_matrix
                camera_center = world_view_transform.inverse()[3, :3]
                
                cam = SimpleCam(
                    width=width,
                    height=height,
                    fovy=fovy,
                    fovx=fovx,
                    znear=znear,
                    zfar=zfar,
                    world_view_transform=world_view_transform,
                    full_proj_transform=full_proj_transform,
                    camera_center=camera_center
                )
                
                # 生成 LoRA 格式的标签
                lora_label = f"<sks> {view_name.replace('-', ' ')} view {height_name.replace('-', ' ')} shot {shot_name.replace('-', ' ')}"
                
                # 相对于基准位置的偏移信息
                offset_info = {
                    "view_direction": view_name,
                    "height_angle": height_name,
                    "shot_size": shot_name,
                    "azimuth_deg": azimuth,
                    "elevation_deg": elevation,
                    "distance_scale": distance_scale,
                    "position": position.tolist(),
                    "rotation": R.tolist(),
                    "translation": T.tolist(),
                    "lora_label": lora_label
                }
                
                cameras.append({
                    "camera": cam,
                    "info": offset_info
                })
    
    return cameras


def compute_scene_bounds(gaussians, model_path=None):
    """
    计算场景的边界和中心
    优先从cameras.json获取原始相机位置来确定合适的观察距离
    """
    # 尝试从cameras.json读取原始相机位置
    cameras_json_path = os.path.join(model_path, "cameras.json") if model_path else None
    
    if cameras_json_path and os.path.exists(cameras_json_path):
        with open(cameras_json_path, 'r') as f:
            cams = json.load(f)
        
        if cams:
            # 从原始相机位置计算场景中心和观察距离
            positions = np.array([c['position'] for c in cams])
            
            # 场景中心：使用相机位置的均值作为参考点（相机通常围绕场景中心）
            cam_center = positions.mean(axis=0)
            
            # 使用高斯点云中心作为实际场景中心
            xyz = gaussians.get_xyz.detach().cpu().numpy()
            # 只考虑相机附近的点
            point_center = xyz.mean(axis=0)
            
            # 场景中心取高斯点云中心
            center = point_center
            
            # 基准距离：使用原始相机到场景中心的平均距离
            dists = np.linalg.norm(positions - center, axis=1)
            base_camera_radius = np.mean(dists)
            
            print(f"   (使用cameras.json中的{len(cams)}个原始相机位置)")
            return center, base_camera_radius
    
    # 回退：从高斯点云计算
    xyz = gaussians.get_xyz.detach().cpu().numpy()
    center = xyz.mean(axis=0)
    distances = np.linalg.norm(xyz - center, axis=1)
    radius = np.percentile(distances, 90)
    base_camera_radius = radius * 2.5
    
    print(f"   (从点云边界计算，可能不准确)")
    return center, base_camera_radius


def render_96_angles(model_path, output_dir, iteration=-1, width=512, height=512, 
                     sh_degree=3, white_background=False):
    """
    主渲染函数
    """
    print(f"=" * 60)
    print(f"渲染 96 个标准视角图像")
    print(f"模型路径: {model_path}")
    print(f"输出目录: {output_dir}")
    print(f"=" * 60)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    # 查找 point_cloud.ply
    print("\n[1/4] 加载高斯模型...")
    if iteration == -1:
        pc_dir = os.path.join(model_path, "point_cloud")
        if os.path.exists(pc_dir):
            iterations = [int(d.split("_")[-1]) for d in os.listdir(pc_dir) if d.startswith("iteration_")]
            if iterations:
                iteration = max(iterations)
    
    ply_path = os.path.join(model_path, "point_cloud", f"iteration_{iteration}", "point_cloud.ply")
    if not os.path.exists(ply_path):
        raise FileNotFoundError(f"找不到点云文件: {ply_path}")
    
    print(f"   加载: {ply_path}")
    gaussians = SimpleGaussianModel(ply_path, sh_degree)
    print(f"   高斯点数量: {gaussians.get_xyz.shape[0]}")
    
    # 计算场景边界
    print("\n[2/4] 计算场景边界...")
    scene_center, base_radius = compute_scene_bounds(gaussians, model_path)
    print(f"   场景中心: {scene_center}")
    print(f"   基准相机距离: {base_radius:.3f}")
    
    # 生成 96 个相机
    print("\n[3/4] 生成 96 个标准相机位姿...")
    cameras = generate_96_cameras(scene_center, base_radius, width, height)
    print(f"   生成相机数量: {len(cameras)}")
    
    # 准备渲染
    bg_color = [1, 1, 1] if white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    # 渲染所有视角
    print("\n[4/4] 渲染图像...")
    metadata = {
        "model_path": model_path,
        "iteration": iteration,
        "render_time": datetime.now().isoformat(),
        "image_size": {"width": width, "height": height},
        "scene_info": {
            "center": scene_center.tolist(),
            "base_radius": float(base_radius),
            "num_gaussians": int(gaussians.get_xyz.shape[0])
        },
        "baseline": {
            "description": "基准视角: front view, eye-level shot, medium shot",
            "azimuth_deg": 0,
            "elevation_deg": 0,
            "distance_scale": 1.0
        },
        "views": []
    }
    
    with torch.no_grad():
        for idx, cam_data in enumerate(cameras):
            cam = cam_data["camera"]
            info = cam_data["info"]
            
            # 渲染
            rendering = render_gaussian(cam, gaussians, background)
            
            # 生成文件名
            filename = f"{idx:03d}_{info['view_direction']}_{info['height_angle']}_{info['shot_size']}.png"
            filepath = os.path.join(images_dir, filename)
            
            # 保存图像
            torchvision.utils.save_image(rendering, filepath)
            
            # 添加元数据
            view_meta = {
                "index": idx,
                "filename": filename,
                **info
            }
            metadata["views"].append(view_meta)
            
            if (idx + 1) % 10 == 0:
                print(f"   进度: {idx + 1}/{len(cameras)}")
    
    # 保存元数据
    metadata_path = os.path.join(output_dir, "camera_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'=' * 60}")
    print(f"渲染完成!")
    print(f"图像保存至: {images_dir}")
    print(f"元数据保存至: {metadata_path}")
    print(f"{'=' * 60}")
    
    return metadata


def main():
    parser = argparse.ArgumentParser(description="渲染 96 个标准视角图像")
    parser.add_argument("--model_path", "-m", type=str, required=True,
                        help="GS 模型路径 (包含 point_cloud 目录)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="输出目录 (默认: model_path/render_96_angles)")
    parser.add_argument("--iteration", "-i", type=int, default=-1,
                        help="使用的迭代次数 (-1 表示最新)")
    parser.add_argument("--width", "-W", type=int, default=512,
                        help="输出图像宽度")
    parser.add_argument("--height", "-H", type=int, default=512,
                        help="输出图像高度")
    parser.add_argument("--sh_degree", type=int, default=3,
                        help="球谐函数阶数")
    parser.add_argument("--white_background", "-w", action="store_true",
                        help="使用白色背景")
    
    args = parser.parse_args()
    
    if args.output is None:
        args.output = os.path.join(args.model_path, "render_96_angles")
    
    render_96_angles(
        model_path=args.model_path,
        output_dir=args.output,
        iteration=args.iteration,
        width=args.width,
        height=args.height,
        sh_degree=args.sh_degree,
        white_background=args.white_background
    )


if __name__ == "__main__":
    main()
