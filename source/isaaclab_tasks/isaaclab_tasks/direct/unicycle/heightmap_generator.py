import cv2
import torch
import torch.nn.functional as F
import io
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import omni.ui as ui
import omni.kit.app
from isaaclab.utils.math import (
    convert_camera_frame_orientation_convention,
    matrix_from_quat,
)
from PIL import Image, ImageDraw

class HeightMapGenerator:
    def __init__(
        self,
        resolution=0.1,
        map_size=8.0,
        kernel_size=7,
        sigma=1.5,
        device="cuda",
        gui_enabled=False,
        gui_update_interval=10,
        num_envs=1,
    ):
        self.resolution = resolution
        self.map_size = map_size
        self.map_W = int(map_size / resolution)
        self.map_H = int(map_size / resolution)
        self.device = device
        self.num_envs = num_envs
        self.prev_height_map = None
        self.prev_robot_pos = None
        self.shift_accum_x = torch.zeros(self.num_envs, device=self.device)
        self.shift_accum_y = torch.zeros(self.num_envs, device=self.device)
        self.prev_valid = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        self.gui_update_counter = 0

        # ============================================================
        # Gaussian kernel
        # ============================================================
        ax = (
            torch.arange(
                kernel_size,
                device=device,
                dtype=torch.float32,
            )
            - kernel_size // 2
        )
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        gaussian_kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        gaussian_kernel /= gaussian_kernel.sum()
        self.gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
        self.kernel_size = kernel_size
        # ================================================================
        # GUI
        # ================================================================
        self.gui_enabled = gui_enabled
        self.gui_update_interval = gui_update_interval
        self.gui_counter = 0
        self.height_window = None
        self.image_widget = None

        if self.gui_enabled:
            self._create_gui()

    # ================================================================
    # GUI
    # ================================================================
    def _create_gui(self):
        self.height_window = ui.Window("Height Map", width=600, height=650)
        with self.height_window.frame:
            with ui.VStack(spacing=5):
                self.info_label = ui.Label("HeightMap: waiting...")
                self.image_widget = ui.Image(width=550, height=550)

    # ================================================================
    # ロボット前方合わせ
    # ================================================================
    def rotate_to_robot_frame(self, height_maps, robot_yaw):
        N, H, W = height_maps.shape
        # 高さマップ上の各画素の正規化座標を作成
        # x: 横方向、y: 縦方向を [-1, 1] で表す
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=height_maps.device),
            torch.linspace(-1.0, 1.0, W, device=height_maps.device),
            indexing="ij",
        )
        # 全環境分に座標グリッドを複製
        x = x.unsqueeze(0).expand(N, -1, -1)
        y = y.unsqueeze(0).expand(N, -1, -1)
        # 各環境のロボットのyaw角からsin/cosを計算
        cos_yaw = torch.cos(robot_yaw).view(N, 1, 1)
        sin_yaw = torch.sin(robot_yaw).view(N, 1, 1)
        # ロボットの向きに合わせるため、座標グリッドを逆回転
        # 出力画像の各位置に対して、元画像のどの位置を参照するかを計算
        x_src = cos_yaw * x + sin_yaw * y
        y_src = -sin_yaw * x + cos_yaw * y
        # grid_sample用にx,y座標を最後の次元にまとめる
        grid = torch.stack([x_src, y_src], dim=-1)
        # 高さマップを回転して、ロボット前方を基準としたマップに変換
        rotated = F.grid_sample(
            height_maps.unsqueeze(1),
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )
        # 追加したチャンネル次元を削除して[N,H,W]に戻す
        return rotated.squeeze(1)
    
    # ================================================================
    # HeightMap -> colored texture
    # ================================================================
    def heightmap_to_texture(self, height_map):
        # hmin = height_map.min()
        # hmax = height_map.max()
        # if hmax - hmin < 1e-6:
        #     norm = np.zeros_like(height_map)
        # else:
        #     norm = (height_map - hmin) / (hmax - hmin)
        # 0～1にクリップ（地面=0、カメラ高さ=1）
        hm = np.clip(height_map, 0.0, 1.0)
        norm = hm
        rgb = plt.get_cmap("jet")(norm)
        rgb = (rgb[:, :, :3] * 255).astype(np.uint8)
        img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        y0, y1 = 22, 32
        x0, x1 = 26, 38
        draw.rectangle(
            [x0, y0, x1 - 1, y1 - 1],
            fill=(255, 255, 255, 100)
        )
        img = Image.alpha_composite(img, overlay)
        buffer = io.BytesIO()
        img.convert("RGB").save(buffer, format="PNG")
        return buffer.getvalue()

    # ================================================================
    # Robot marker
    # ================================================================
    def add_robot_marker(self, height_map):
        ix = self.map_W // 2
        iy = self.map_H // 2
        marker_value = height_map.max() + 0.2
        y0 = max(0, iy - 3)
        y1 = min(self.map_H, iy + 4)
        x0 = max(0, ix - 3)
        x1 = min(self.map_W, ix + 4)
        height_map[y0:y1, x0:x1] = marker_value
        return height_map

    # ================================================================
    # Cube -> points
    # ================================================================
    def create_cube_points(self, center, size):
        half = size / 2.0
        x = torch.arange(
            center[0] - half[0],
            center[0] + half[0] + self.resolution,
            self.resolution,
            device=center.device,
        )
        y = torch.arange(
            center[1] - half[1],
            center[1] + half[1] + self.resolution,
            self.resolution,
            device=center.device,
        )
        xx, yy = torch.meshgrid(x, y, indexing="xy")
        zz = torch.full_like(xx, center[2] + half[2])
        points = torch.stack([xx, yy, zz], dim=-1)
        return points.reshape(-1, 3)

    # ================================================================
    # Point cloud -> HeightMap
    # ================================================================
    def create_height_map(self, points_world, xmin, ymin):
        ix = ((points_world[:, 0] - xmin) / self.resolution).long()
        iy = ((points_world[:, 1] - ymin) / self.resolution).long()

        valid = (ix >= 0) & (ix < self.map_W) & (iy >= 0) & (iy < self.map_H)
        ix = ix[valid]
        iy = iy[valid]
        z = points_world[:, 2][valid]
        z = torch.clamp(z, min=0.0)

        iy = (self.map_H - 1) - iy
        linear = iy * self.map_W + ix

        height_map = torch.zeros(
            self.map_H * self.map_W,
            device=points_world.device,
            dtype=torch.float32,
        )
        height_map.scatter_reduce_(0, linear, z, reduce="amax", include_self=True)
        height_map = height_map.view(self.map_H, self.map_W)

        observed_mask = torch.zeros(
            self.map_H * self.map_W,
            device=points_world.device,
            dtype=torch.bool,
        )
        observed_mask[linear] = True
        observed_mask = observed_mask.view(self.map_H, self.map_W)

        return height_map
    
    # ================================================================
    # GUI update
    # ================================================================
    def update_gui(self, height_map, robot_pos):
        if not self.gui_enabled:
            return
        self.gui_counter += 1
        # if self.gui_counter % self.gui_update_interval != 0:
        #     return
        hm = height_map[0]
        hm_np = hm.detach().cpu().numpy().copy()
        robot_pos_np = robot_pos[0].detach().cpu().numpy()
        # hm_np = self.add_robot_marker(hm_np)
        texture = self.heightmap_to_texture(hm_np)
        texture_path = f"/tmp/heightmap_gui_{self.gui_counter}.png"
        with open(texture_path, "wb") as f:
            f.write(texture)
        self.image_widget.source_url = texture_path
        self.info_label.text = (
            f"HeightMap | env=0 | "
            f"robot=({robot_pos_np[0]:.3f}, {robot_pos_np[1]:.3f}) | "
            f"shape={hm_np.shape} | "
            f"min={hm_np.min():.3f} | "
            f"max={hm_np.max():.3f}"
        )
        omni.kit.app.get_app().update()

    # ================================================================
    # 過去マップシフト
    # ================================================================
    def shift_height_map(self, height_map, shift_y, shift_x):
        h, w = height_map.shape
        shifted = torch.zeros_like(height_map)
        if shift_y >= 0:
            src_y0, src_y1 = shift_y, h
            dst_y0, dst_y1 = 0, h - shift_y
        else:
            src_y0, src_y1 = 0, h + shift_y
            dst_y0, dst_y1 = -shift_y, h
        if shift_x >= 0:
            src_x0, src_x1 = shift_x, w
            dst_x0, dst_x1 = 0, w - shift_x
        else:
            src_x0, src_x1 = 0, w + shift_x
            dst_x0, dst_x1 = -shift_x, w
        if src_y1 > src_y0 and src_x1 > src_x0:
            shifted[dst_y0:dst_y1, dst_x0:dst_x1] = height_map[
                src_y0:src_y1,
                src_x0:src_x1,
            ]

        return shifted

    # ================================================================
    # マップリセット
    # ================================================================
    def reset(self, env_ids):
        if self.prev_height_map is not None:
            self.prev_height_map[env_ids] = 0.0
        if self.prev_robot_pos is not None:
            self.prev_robot_pos[env_ids] = 0.0
        if self.prev_height_map is not None:
            self.prev_height_map[env_ids] = 0.0
        self.shift_accum_x[env_ids] = 0.0
        self.shift_accum_y[env_ids] = 0.0
        self.prev_valid[env_ids] = False

    # 高さをカメラ位置で正規化
    def normalize_heightmap(self, height_map, ground_height, camera_height):
        if isinstance(camera_height, torch.Tensor) and camera_height.ndim == 1:
            camera_height = camera_height[:, None, None]

        height_map = (height_map - ground_height) / (
            camera_height - ground_height
        )
        return torch.clamp(height_map, 0.0, 1.0)

    # ================================================================
    # Generate
    # ================================================================
    def generate(self, robot_pos, robot_yaw, obstacle_positions, obstacle_sizes):
        height_maps = []
        for env_id in range(robot_pos.shape[0]):
            xmin = robot_pos[env_id, 0] - self.map_size / 2.0
            ymin = robot_pos[env_id, 1] - self.map_size / 2.0
            all_points = []
            for obstacle_id in range(obstacle_positions.shape[1]):
                points = self.create_cube_points(
                    obstacle_positions[env_id, obstacle_id],
                    obstacle_sizes[env_id, obstacle_id],
                )
                all_points.append(points)
            points = torch.cat(all_points, dim=0)
            height_map, observed_mask = self.create_height_map(points, xmin, ymin)
            height_map = F.conv2d(
                height_map.unsqueeze(0).unsqueeze(0),
                self.gaussian_kernel,
                padding=self.kernel_size // 2,
            ).squeeze(0).squeeze(0)
            height_maps.append(height_map)
        height_maps = torch.stack(height_maps)
        #ロボット回転に追従してヒートマップも回転
        height_maps = self.rotate_to_robot_frame(height_maps, robot_yaw)
        if self.gui_enabled:
            self.update_gui(height_maps, robot_pos)
            
        return height_maps

    # ================================================================
    # Generateカメラで
    # ================================================================
    def generate_from_depth_yolo(self, depth, camera, robot_pos, robot_yaw, camera_height, yolo_mask=None):
        N = depth.shape[0]
        device = depth.device
        depth = depth.squeeze(-1)
        scale = 2
        depth = depth[:, ::scale, ::scale]
        if yolo_mask is not None:
            yolo_mask = yolo_mask[:, ::scale, ::scale]
        camera_positions, camera_quats_gl = camera._view.get_world_poses()
        camera_quats_ros = convert_camera_frame_orientation_convention(
            camera_quats_gl,
            origin="opengl",
            target="ros",
        )
        H, W = depth.shape[1], depth.shape[2]
        height_maps = []
        for env_id in range(N):
            d = depth[env_id]
            cam_pos = camera_positions[env_id]
            cam_quat = camera_quats_ros[env_id]
            fx = camera.data.intrinsic_matrices[env_id][0, 0] / scale
            fy = camera.data.intrinsic_matrices[env_id][1, 1] / scale
            cx = camera.data.intrinsic_matrices[env_id][0, 2] / scale
            cy = camera.data.intrinsic_matrices[env_id][1, 2] / scale
            u, v = torch.meshgrid(
                torch.arange(W, device=device),
                torch.arange(H, device=device),
                indexing="xy",
            )
            valid = torch.isfinite(d) & (d > 0.0) & (d < 10.0)
            if yolo_mask is not None:
                # Tensor → NumPy
                mask_np = yolo_mask[env_id].detach().cpu().numpy().astype(np.uint8)
                # YOLOマスクの拡大補正
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (30, 30)
                )
                expanded_mask = cv2.dilate(
                    mask_np,
                    kernel,
                    iterations=1
                ).astype(bool)
                # NumPy → Tensor
                expanded_mask = torch.as_tensor(
                    expanded_mask,
                    device=valid.device,
                    dtype=torch.bool
                )
                valid &= ~expanded_mask
            z = torch.where(valid, d, torch.zeros_like(d))
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
            points_cam = torch.stack([x, y, z], dim=-1)
            R = matrix_from_quat(cam_quat)
            points_world = (R @ points_cam.reshape(-1, 3).T).T + cam_pos
            points_world = points_world.reshape(H, W, 3)
            xmin = robot_pos[env_id, 0] - self.map_size / 2.0
            ymin = robot_pos[env_id, 1] - self.map_size / 2.0
            valid_mask = (
                valid
                & torch.isfinite(points_world).all(dim=-1)
                & (points_world[..., 2] > -0.1)
                & (points_world[..., 2] < 3.0)
                & (points_world[..., 0] >= xmin)
                & (points_world[..., 0] < xmin + self.map_size)
                & (points_world[..., 1] >= ymin)
                & (points_world[..., 1] < ymin + self.map_size)
            )
            points_world = points_world[valid_mask]
            if points_world.numel() == 0:
                height_map = torch.zeros(
                    (self.map_H, self.map_W),
                    device=device,
                    dtype=torch.float32,
                )
            else:
                height_map = self.create_height_map(
                    points_world,
                    xmin,
                    ymin,
                )
                height_map = F.max_pool2d(
                    height_map.unsqueeze(0).unsqueeze(0),
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ).squeeze(0).squeeze(0)
                height_map = F.conv2d(
                    height_map.unsqueeze(0).unsqueeze(0),
                    self.gaussian_kernel,
                    padding=self.kernel_size // 2,
                ).squeeze(0).squeeze(0)
            height_maps.append(height_map)
        height_maps = torch.stack(height_maps)
        fov_deg = 30.0
        ys, xs = torch.meshgrid(
            torch.arange(self.map_H, device=device),
            torch.arange(self.map_W, device=device),
            indexing="ij",
        )
        x = (xs.float() - self.map_W / 2.0) * self.resolution
        y = (self.map_H / 2.0 - ys.float()) * self.resolution
        angle = torch.atan2(y, x)
        fov_mask = torch.abs(angle) < (fov_deg * torch.pi / 180.0 / 2.0)
        fov_masks = fov_mask.unsqueeze(0).expand(N, -1, -1)
        if self.prev_height_map is None:
            persistent_height_maps = height_maps.clone()
            self.prev_robot_pos = robot_pos.clone()
        else:
            persistent_height_maps = torch.zeros_like(height_maps)
            for env_id in range(N):
                if not self.prev_valid[env_id]:
                    persistent_height_maps[env_id] = height_maps[env_id].clone()
                    self.prev_robot_pos[env_id] = robot_pos[env_id]
                    self.prev_valid[env_id] = True
                    continue
                dx = robot_pos[env_id, 0] - self.prev_robot_pos[env_id, 0]
                dy = robot_pos[env_id, 1] - self.prev_robot_pos[env_id, 1]
                self.shift_accum_x[env_id] += dx
                self.shift_accum_y[env_id] += dy
                shift_x = torch.trunc(
                    self.shift_accum_x[env_id] / self.resolution
                ).long()
                shift_y = torch.trunc(
                    self.shift_accum_y[env_id] / self.resolution
                ).long()
                self.shift_accum_x[env_id] -= shift_x.float() * self.resolution
                self.shift_accum_y[env_id] -= shift_y.float() * self.resolution
                persistent_height_maps[env_id] = self.shift_height_map(
                    self.prev_height_map[env_id],
                    -shift_y.item(),
                    +shift_x.item(),
                )
            rotated_fov_masks = self.rotate_to_robot_frame(
                fov_masks.float(),
                -robot_yaw,
            ).bool()
            persistent_height_maps = torch.where(
                rotated_fov_masks,
                height_maps,
                persistent_height_maps,
            )
            self.prev_robot_pos = robot_pos.clone()
        self.prev_height_map = persistent_height_maps.clone()
        height_maps = persistent_height_maps
        height_maps = self.rotate_to_robot_frame(
            height_maps,
            robot_yaw - torch.pi / 2,
        )
        # if self.gui_enabled:
        #     self.update_gui(height_maps, robot_pos)
        height_maps = self.normalize_heightmap(
            height_maps, 0, camera_height
        )
        #uncycle_humanoidではgui表示で重くて歩行失敗するので間引く
        # if self.gui_enabled and self.gui_update_counter % 50 == 0:
        #     self.update_gui(height_maps, robot_pos)
        self.update_gui(height_maps, robot_pos)
        self.gui_update_counter += 1

        return height_maps

    # ================================================================
    # Generateカメラで
    # ================================================================
    def generate_from_depth(self, depth, camera, robot_pos, robot_yaw, camera_height, semantic=None, pushable_color=None):
        N = depth.shape[0]
        device = depth.device
        depth = depth.squeeze(-1)
        scale = 2
        depth = depth[:, ::scale, ::scale]
        if semantic is not None:
            semantic = semantic.squeeze(-1)
            semantic = semantic[:, ::scale, ::scale]
        camera_positions, camera_quats_gl = camera._view.get_world_poses()
        camera_quats_ros = convert_camera_frame_orientation_convention(
            camera_quats_gl,
            origin="opengl",
            target="ros",
        )
        H, W = depth.shape[1], depth.shape[2]
        height_maps = []
        for env_id in range(N):
            d = depth[env_id]
            cam_pos = camera_positions[env_id]
            cam_quat = camera_quats_ros[env_id]
            fx = camera.data.intrinsic_matrices[env_id][0, 0] / scale
            fy = camera.data.intrinsic_matrices[env_id][1, 1] / scale
            cx = camera.data.intrinsic_matrices[env_id][0, 2] / scale
            cy = camera.data.intrinsic_matrices[env_id][1, 2] / scale
            u, v = torch.meshgrid(
                torch.arange(W, device=device),
                torch.arange(H, device=device),
                indexing="xy",
            )
            valid = torch.isfinite(d) & (d > 0.0) & (d < 10.0)
            if semantic is not None and pushable_color is not None:
                valid &= ~(semantic[env_id] == torch.tensor(
                    pushable_color, device=device, dtype=semantic.dtype
                )).all(dim=-1)
            z = torch.where(valid, d, torch.zeros_like(d))
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
            points_cam = torch.stack([x, y, z], dim=-1)
            R = matrix_from_quat(cam_quat)
            points_world = (R @ points_cam.reshape(-1, 3).T).T + cam_pos
            points_world = points_world.reshape(H, W, 3)
            xmin = robot_pos[env_id, 0] - self.map_size / 2.0
            ymin = robot_pos[env_id, 1] - self.map_size / 2.0
            valid_mask = (
                valid
                & torch.isfinite(points_world).all(dim=-1)
                & (points_world[..., 2] > -0.1)
                & (points_world[..., 2] < 3.0)
                & (points_world[..., 0] >= xmin)
                & (points_world[..., 0] < xmin + self.map_size)
                & (points_world[..., 1] >= ymin)
                & (points_world[..., 1] < ymin + self.map_size)
            )
            points_world = points_world[valid_mask]
            if points_world.numel() == 0:
                height_map = torch.zeros(
                    (self.map_H, self.map_W),
                    device=device,
                    dtype=torch.float32,
                )
            else:
                height_map = self.create_height_map(
                    points_world,
                    xmin,
                    ymin,
                )
                height_map = F.max_pool2d(
                    height_map.unsqueeze(0).unsqueeze(0),
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ).squeeze(0).squeeze(0)
                height_map = F.conv2d(
                    height_map.unsqueeze(0).unsqueeze(0),
                    self.gaussian_kernel,
                    padding=self.kernel_size // 2,
                ).squeeze(0).squeeze(0)
            height_maps.append(height_map)
        height_maps = torch.stack(height_maps)
        fov_deg = 30.0
        ys, xs = torch.meshgrid(
            torch.arange(self.map_H, device=device),
            torch.arange(self.map_W, device=device),
            indexing="ij",
        )
        x = (xs.float() - self.map_W / 2.0) * self.resolution
        y = (self.map_H / 2.0 - ys.float()) * self.resolution
        angle = torch.atan2(y, x)
        fov_mask = torch.abs(angle) < (fov_deg * torch.pi / 180.0 / 2.0)
        fov_masks = fov_mask.unsqueeze(0).expand(N, -1, -1)
        if self.prev_height_map is None:
            persistent_height_maps = height_maps.clone()
            self.prev_robot_pos = robot_pos.clone()
        else:
            persistent_height_maps = torch.zeros_like(height_maps)
            for env_id in range(N):
                if not self.prev_valid[env_id]:
                    persistent_height_maps[env_id] = height_maps[env_id].clone()
                    self.prev_robot_pos[env_id] = robot_pos[env_id]
                    self.prev_valid[env_id] = True
                    continue
                dx = robot_pos[env_id, 0] - self.prev_robot_pos[env_id, 0]
                dy = robot_pos[env_id, 1] - self.prev_robot_pos[env_id, 1]
                self.shift_accum_x[env_id] += dx
                self.shift_accum_y[env_id] += dy
                shift_x = torch.trunc(
                    self.shift_accum_x[env_id] / self.resolution
                ).long()
                shift_y = torch.trunc(
                    self.shift_accum_y[env_id] / self.resolution
                ).long()
                self.shift_accum_x[env_id] -= shift_x.float() * self.resolution
                self.shift_accum_y[env_id] -= shift_y.float() * self.resolution
                persistent_height_maps[env_id] = self.shift_height_map(
                    self.prev_height_map[env_id],
                    -shift_y.item(),
                    +shift_x.item(),
                )
            rotated_fov_masks = self.rotate_to_robot_frame(
                fov_masks.float(),
                -robot_yaw,
            ).bool()
            persistent_height_maps = torch.where(
                rotated_fov_masks,
                height_maps,
                persistent_height_maps,
            )
            self.prev_robot_pos = robot_pos.clone()
        self.prev_height_map = persistent_height_maps.clone()
        height_maps = persistent_height_maps
        height_maps = self.rotate_to_robot_frame(
            height_maps,
            robot_yaw - torch.pi / 2,
        )
        # if self.gui_enabled:
        #     self.update_gui(height_maps, robot_pos)
        height_maps = self.normalize_heightmap(
            height_maps, 0, camera_height
        )
        #uncycle_humanoidではgui表示で重くて歩行失敗するので間引く
        # if self.gui_enabled and self.gui_update_counter % 50 == 0:
        #     self.update_gui(height_maps, robot_pos)
        self.update_gui(height_maps, robot_pos)
        self.gui_update_counter += 1

        return height_maps

    # ================================================================
    # 水平ray
    # ================================================================
    def generate_from_ray(self, ray_hits_w, robot_pos, robot_yaw, camera_height):
        N = ray_hits_w.shape[0]
        device = ray_hits_w.device
        xmin = robot_pos[:, 0] - self.map_size / 2.0
        ymin = robot_pos[:, 1] - self.map_size / 2.0
        valid = (
            torch.isfinite(ray_hits_w).all(dim=-1)
            & (ray_hits_w[..., 2] > -0.1)
            & (ray_hits_w[..., 2] < 3.0)
        )
        height_maps = []
        for env_id in range(N):
            points_world = ray_hits_w[env_id][valid[env_id]]
            if points_world.numel() == 0:
                height_map = torch.zeros(
                    (self.map_H, self.map_W),
                    device=device,
                    dtype=torch.float32,
                )
            else:
                mask = (
                    (points_world[:, 0] >= xmin[env_id])
                    & (points_world[:, 0] < xmin[env_id] + self.map_size)
                    & (points_world[:, 1] >= ymin[env_id])
                    & (points_world[:, 1] < ymin[env_id] + self.map_size)
                )
                points_world = points_world[mask]
                if points_world.numel() == 0:
                    height_map = torch.zeros(
                        (self.map_H, self.map_W),
                        device=device,
                        dtype=torch.float32,
                    )
                else:
                    height_map = self.create_height_map(
                        points_world,
                        xmin[env_id],
                        ymin[env_id],
                    )
                    height_map = F.max_pool2d(
                        height_map.unsqueeze(0).unsqueeze(0),
                        kernel_size=3,
                        stride=1,
                        padding=1,
                    ).squeeze(0).squeeze(0)
                    height_map = F.conv2d(
                        height_map.unsqueeze(0).unsqueeze(0),
                        self.gaussian_kernel,
                        padding=self.kernel_size // 2,
                    ).squeeze(0).squeeze(0)
            height_maps.append(height_map)
        height_maps = torch.stack(height_maps)

        fov_deg = 30.0
        ys, xs = torch.meshgrid(
            torch.arange(self.map_H, device=device),
            torch.arange(self.map_W, device=device),
            indexing="ij",
        )
        x = (xs.float() - self.map_W / 2.0) * self.resolution
        y = (self.map_H / 2.0 - ys.float()) * self.resolution
        angle = torch.atan2(y, x)
        fov_mask = torch.abs(angle) < (fov_deg * torch.pi / 180.0 / 2.0)
        fov_masks = fov_mask.unsqueeze(0).expand(N, -1, -1)
        if self.prev_height_map is None:
            persistent_height_maps = height_maps.clone()
            self.prev_robot_pos = robot_pos.clone()
        else:
            persistent_height_maps = torch.zeros_like(height_maps)
            for env_id in range(N):
                if not self.prev_valid[env_id]:
                    persistent_height_maps[env_id] = height_maps[env_id].clone()
                    self.prev_robot_pos[env_id] = robot_pos[env_id]
                    self.prev_valid[env_id] = True
                    continue
                dx = robot_pos[env_id, 0] - self.prev_robot_pos[env_id, 0]
                dy = robot_pos[env_id, 1] - self.prev_robot_pos[env_id, 1]
                self.shift_accum_x[env_id] += dx
                self.shift_accum_y[env_id] += dy
                shift_x = torch.trunc(
                    self.shift_accum_x[env_id] / self.resolution
                ).long()
                shift_y = torch.trunc(
                    self.shift_accum_y[env_id] / self.resolution
                ).long()
                self.shift_accum_x[env_id] -= shift_x.float() * self.resolution
                self.shift_accum_y[env_id] -= shift_y.float() * self.resolution
                persistent_height_maps[env_id] = self.shift_height_map(
                    self.prev_height_map[env_id],
                    -shift_y.item(),
                    +shift_x.item(),
                )
            # 例：ロボットの向きに合わせて fov_masks 自体も回転させる
            rotated_fov_masks = self.rotate_to_robot_frame(
                fov_masks.float(), 
                -robot_yaw,
            ).bool()
            persistent_height_maps = torch.where(
                rotated_fov_masks,
                height_maps,
                persistent_height_maps,
            )
            # persistent_height_maps = torch.maximum(height_maps, persistent_height_maps)
            self.prev_robot_pos = robot_pos.clone()

        self.prev_height_map = persistent_height_maps.clone()
        height_maps = persistent_height_maps

        height_maps = self.rotate_to_robot_frame(
            height_maps,
            robot_yaw - torch.pi / 2,
        )
        height_maps = self.normalize_heightmap(
            height_maps, 0, camera_height
        )
        if self.gui_enabled:
            self.update_gui(height_maps, robot_pos)

        return height_maps