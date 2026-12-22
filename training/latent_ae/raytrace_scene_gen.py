"""
raytrace_scene_gen.py — Vectorized PyTorch 3D Ray-Traced Dynamic Scene Generator.

Runs on CPU or CUDA (Vast.ai) with ZERO external rendering dependencies
(no Blender / Mitsuba / EGL required).

Generates realistic multi-object video sequences with:
  1. Distinct 3D object classes:
       - 0: sphere (ball / orange)
       - 1: box (cube / carton / obstacle)
       - 2: cylinder (bottle / cup)
  2. Mutual occlusions: objects move across each other's line of sight.
  3. Independent velocities: each object has its own 3D velocity vector (and
     mild acceleration/bounce inside the workspace).
  4. Robot-arm eye-in-hand camera motion: smooth 6-DOF orbit, pan/tilt, and
     approach/retreat trajectories around the workspace with variable real Δt.
  5. Exact analytic ray-tracing outputs per frame:
       - frames:        [L, 3, H, W] uint8 RGB (Blinn-Phong + shadow rays)
       - depth:         [L, 1, H_d, W_d] float32 normalized metric z-depth in (0, 1)
       - flow:          [L, 2, H, W] float32 exact optical flow (object + camera ego-motion)
       - delta_t:       [L] float32 real inter-frame Δt (seconds)
       - cam_pos:       [L, 3] float32 robot camera world position
       - cam_rot:       [L, 3, 3] float32 camera-to-world rotation matrix
       - det_boxes:     [L, M, 4] float32 normalized (cx, cy, w, h)
       - det_classes:   [L, M] int64 class id (-1 for padding)
       - det_depths:    [L, M] float32 visible median depth normalized in (0, 1)
       - det_occlusion: [L, M] float32 occlusion ratio in [0, 1] (0=visible, 1=hidden)
       - det_valid:     [L, M] bool (True if visible above min_vis_px)

Usage (local quick test):
    python3 -m training.latent_ae.raytrace_scene_gen --num-videos 4 --frames 12 --img-size 128 --out-dir data/raytrace_demo

Usage (Vast.ai GPU dataset generation):
    python3 -m training.latent_ae.raytrace_scene_gen --num-videos 200 --frames 32 --img-size 256 --depth-size 64 --out-dir /workspace/datasets/raytrace_npz --device cuda
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch


INF = 1e9


@dataclass
class SceneObject:
    obj_id: int
    cls_id: int  # 0=sphere, 1=box, 2=cylinder
    pos: torch.Tensor       # [3]
    vel: torch.Tensor       # [3]
    size: torch.Tensor      # [3] (radius for sphere; half-extents for box; [r, half_h, r] for cylinder)
    color: torch.Tensor     # [3] in [0, 1]


def _normalize(v: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return v / (torch.linalg.norm(v, dim=dim, keepdim=True) + eps)


def _look_at(cam_pos: torch.Tensor, target: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Return camera-to-world rotation matrix [3, 3] with +Z pointing forward."""
    forward = _normalize(target - cam_pos)
    right = _normalize(torch.linalg.cross(forward, up))
    true_up = _normalize(torch.linalg.cross(right, forward))
    return torch.stack([right, -true_up, forward], dim=1)


def _build_camera_rays(
    height: int,
    width: int,
    fov_deg: float,
    cam_pos: torch.Tensor,
    cam_rot: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Build world-space ray origins [H, W, 3], unit directions [H, W, 3], and focal length (px)."""
    fy = 0.5 * height / math.tan(math.radians(fov_deg) * 0.5)
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5 - 0.5 * height) / fy
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5 - 0.5 * width) / fy
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    dirs_cam = _normalize(torch.stack([gx, gy, torch.ones_like(gx)], dim=-1))
    dirs_world = dirs_cam @ cam_rot.T
    origins = cam_pos.view(1, 1, 3).expand(height, width, 3)
    return origins, dirs_world, fy


def _intersect_sphere(
    ro: torch.Tensor, rd: torch.Tensor, center: torch.Tensor, radius: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    oc = ro - center
    b = (oc * rd).sum(dim=-1)
    c = (oc * oc).sum(dim=-1) - radius * radius
    disc = b * b - c
    hit = disc >= 0.0
    sqrt_d = torch.sqrt(disc.clamp(min=0.0))
    t0 = -b - sqrt_d
    t1 = -b + sqrt_d
    t = torch.where(t0 > 1e-4, t0, t1)
    valid = hit & (t > 1e-4)
    t = torch.where(valid, t, torch.full_like(t, INF))
    hp = ro + rd * t.unsqueeze(-1)
    normal = _normalize(hp - center)
    return t, normal


def _intersect_box(
    ro: torch.Tensor, rd: torch.Tensor, center: torch.Tensor, half_ext: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_rd = 1.0 / torch.where(rd.abs() > 1e-8, rd, torch.full_like(rd, 1e-8))
    bmin = center - half_ext
    bmax = center + half_ext
    t1 = (bmin - ro) * inv_rd
    t2 = (bmax - ro) * inv_rd
    tmin_xyz = torch.minimum(t1, t2)
    tmax_xyz = torch.maximum(t1, t2)
    t_enter = tmin_xyz.amax(dim=-1)
    t_exit = tmax_xyz.amin(dim=-1)
    valid = (t_exit >= t_enter.clamp(min=1e-4)) & (t_exit > 1e-4)
    t = torch.where(t_enter > 1e-4, t_enter, t_exit)
    t = torch.where(valid, t, torch.full_like(t, INF))

    hp = ro + rd * t.unsqueeze(-1)
    rel = (hp - center) / (half_ext + 1e-6)
    abs_rel = rel.abs()
    axis = abs_rel.argmax(dim=-1)
    normal = torch.zeros_like(hp)
    normal.scatter_(-1, axis.unsqueeze(-1), torch.sign(rel.gather(-1, axis.unsqueeze(-1))))
    return t, _normalize(normal)


def _intersect_cylinder(
    ro: torch.Tensor, rd: torch.Tensor, center: torch.Tensor, radius: float, half_h: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Capped vertical cylinder aligned with the Y axis."""
    oc = ro - center
    a = rd[..., 0] ** 2 + rd[..., 2] ** 2
    b = 2.0 * (oc[..., 0] * rd[..., 0] + oc[..., 2] * rd[..., 2])
    c = oc[..., 0] ** 2 + oc[..., 2] ** 2 - radius * radius
    disc = b * b - 4.0 * a * c
    a_safe = torch.where(a.abs() > 1e-8, a, torch.full_like(a, 1e-8))
    sqrt_d = torch.sqrt(disc.clamp(min=0.0))
    ts0 = (-b - sqrt_d) / (2.0 * a_safe)
    ts1 = (-b + sqrt_d) / (2.0 * a_safe)
    ts = torch.where(ts0 > 1e-4, ts0, ts1)
    ys = oc[..., 1] + ts * rd[..., 1]
    side_valid = (disc >= 0.0) & (a > 1e-8) & (ts > 1e-4) & (ys.abs() <= half_h)
    t_side = torch.where(side_valid, ts, torch.full_like(ts, INF))

    # Top and bottom caps (y = +-half_h)
    rdy = torch.where(rd[..., 1].abs() > 1e-8, rd[..., 1], torch.full_like(rd[..., 1], 1e-8))
    t_top = (half_h - oc[..., 1]) / rdy
    t_bot = (-half_h - oc[..., 1]) / rdy

    def _cap_valid(tc: torch.Tensor) -> torch.Tensor:
        px = oc[..., 0] + tc * rd[..., 0]
        pz = oc[..., 2] + tc * rd[..., 2]
        return (tc > 1e-4) & ((px * px + pz * pz) <= radius * radius)

    t_top = torch.where(_cap_valid(t_top), t_top, torch.full_like(t_top, INF))
    t_bot = torch.where(_cap_valid(t_bot), t_bot, torch.full_like(t_bot, INF))

    t = torch.minimum(t_side, torch.minimum(t_top, t_bot))
    hp = ro + rd * t.unsqueeze(-1)
    n_side = _normalize(torch.stack([hp[..., 0] - center[0], torch.zeros_like(t), hp[..., 2] - center[2]], dim=-1))
    n_top = torch.tensor([0.0, 1.0, 0.0], device=ro.device).expand_as(n_side)
    n_bot = torch.tensor([0.0, -1.0, 0.0], device=ro.device).expand_as(n_side)
    normal = torch.where((t == t_top).unsqueeze(-1), n_top, n_side)
    normal = torch.where((t == t_bot).unsqueeze(-1), n_bot, normal)
    return t, normal


def _intersect_object(
    ro: torch.Tensor, rd: torch.Tensor, obj: SceneObject
) -> Tuple[torch.Tensor, torch.Tensor]:
    if obj.cls_id == 0:
        return _intersect_sphere(ro, rd, obj.pos, float(obj.size[0].item()))
    if obj.cls_id == 1:
        return _intersect_box(ro, rd, obj.pos, obj.size)
    return _intersect_cylinder(ro, rd, obj.pos, float(obj.size[0].item()), float(obj.size[1].item()))


def _intersect_plane_y(
    ro: torch.Tensor, rd: torch.Tensor, y_level: float = 0.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    rdy = torch.where(rd[..., 1].abs() > 1e-8, rd[..., 1], torch.full_like(rd[..., 1], 1e-8))
    t = (y_level - ro[..., 1]) / rdy
    valid = (rd[..., 1] < -1e-6) & (t > 1e-4) & (t < 25.0)
    t = torch.where(valid, t, torch.full_like(t, INF))
    n = torch.tensor([0.0, 1.0, 0.0], device=ro.device).expand_as(ro)
    return t, n


def _project_points_to_uv(
    pts_world: torch.Tensor,
    cam_pos: torch.Tensor,
    cam_rot: torch.Tensor,
    fy: float,
    height: int,
    width: int,
) -> torch.Tensor:
    """Project [H, W, 3] world points into pixel coordinates [H, W, 2] (x, y)."""
    pts_cam = (pts_world - cam_pos) @ cam_rot
    z = pts_cam[..., 2].clamp(min=1e-4)
    u = pts_cam[..., 0] / z * fy + 0.5 * width
    v = pts_cam[..., 1] / z * fy + 0.5 * height
    return torch.stack([u, v], dim=-1)


def _sample_objects(rng: np.random.Generator, num_objs: int, device: torch.device) -> List[SceneObject]:
    palette = [
        [0.90, 0.25, 0.22],
        [0.20, 0.72, 0.35],
        [0.22, 0.45, 0.92],
        [0.94, 0.75, 0.18],
        [0.82, 0.30, 0.85],
        [0.18, 0.80, 0.82],
        [0.95, 0.50, 0.16],
    ]
    objs: List[SceneObject] = []
    for i in range(num_objs):
        cls_id = int(rng.integers(0, 3))
        if cls_id == 0:
            r = float(rng.uniform(0.14, 0.28))
            size = torch.tensor([r, r, r], device=device)
            y0 = r
        elif cls_id == 1:
            hx = float(rng.uniform(0.14, 0.28))
            hy = float(rng.uniform(0.16, 0.34))
            hz = float(rng.uniform(0.14, 0.28))
            size = torch.tensor([hx, hy, hz], device=device)
            y0 = hy
        else:
            r = float(rng.uniform(0.11, 0.20))
            hh = float(rng.uniform(0.22, 0.42))
            size = torch.tensor([r, hh, r], device=device)
            y0 = hh

        # Place objects across staggered depth planes to encourage mutual occlusions
        px = float(rng.uniform(-1.3, 1.3))
        pz = float(rng.uniform(-1.0, 1.0))
        vx = float(rng.uniform(-1.2, 1.2))
        vz = float(rng.uniform(-0.8, 0.8))
        # Ensure at least moderate speed diversity
        if abs(vx) + abs(vz) < 0.25:
            vx = 0.6 * (1.0 if rng.random() > 0.5 else -1.0)
        color = torch.tensor(palette[i % len(palette)], device=device) * float(rng.uniform(0.85, 1.1))
        objs.append(
            SceneObject(
                obj_id=i,
                cls_id=cls_id,
                pos=torch.tensor([px, y0, pz], device=device),
                vel=torch.tensor([vx, 0.0, vz], device=device),
                size=size,
                color=color.clamp(0.05, 0.98),
            )
        )
    return objs


def _sample_robot_camera_trajectory(
    rng: np.random.Generator, num_frames: int, delta_t: np.ndarray, device: torch.device
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """
    Smooth 6-DOF robot-arm eye-in-hand camera trajectory:
    orbit angle + radial approach/retreat + vertical elevation sweep.
    """
    az0 = float(rng.uniform(-math.pi, math.pi))
    az_speed = float(rng.uniform(-0.85, 0.85))
    dist0 = float(rng.uniform(2.8, 4.2))
    dist_amp = float(rng.uniform(0.25, 0.85))
    dist_freq = float(rng.uniform(0.6, 1.4))
    elev0 = float(rng.uniform(0.75, 1.65))
    elev_amp = float(rng.uniform(0.15, 0.45))
    target0 = torch.tensor(
        [float(rng.uniform(-0.25, 0.25)), 0.32, float(rng.uniform(-0.25, 0.25))],
        device=device,
    )
    up = torch.tensor([0.0, 1.0, 0.0], device=device)

    positions: List[torch.Tensor] = []
    rotations: List[torch.Tensor] = []
    t_acc = 0.0
    for f in range(num_frames):
        az = az0 + az_speed * t_acc
        dist = dist0 + dist_amp * math.sin(dist_freq * t_acc)
        elev = elev0 + elev_amp * math.cos(0.9 * t_acc)
        cam_pos = torch.tensor(
            [dist * math.cos(az), elev, dist * math.sin(az)],
            device=device,
        )
        # Subtle target drift like a tracked end-effector
        target = target0 + torch.tensor([0.12 * math.sin(0.8 * t_acc), 0.0, 0.10 * math.cos(0.7 * t_acc)], device=device)
        cam_rot = _look_at(cam_pos, target, up)
        positions.append(cam_pos)
        rotations.append(cam_rot)
        t_acc += float(delta_t[f])
    return positions, rotations


def generate_video(
    seed: int,
    num_frames: int = 16,
    img_size: int = 256,
    depth_size: int = 64,
    max_objs: int = 6,
    max_depth_m: float = 10.0,
    fov_deg: float = 55.0,
    min_vis_px: int = 12,
    device: torch.device = torch.device("cpu"),
) -> dict:
    rng = np.random.default_rng(seed)
    num_objs = int(rng.integers(max(2, max_objs - 2), max_objs + 1))
    delta_t = rng.uniform(0.025, 0.055, size=(num_frames,)).astype(np.float32)

    objs = _sample_objects(rng, num_objs, device)
    cam_positions, cam_rotations = _sample_robot_camera_trajectory(rng, num_frames, delta_t, device)
    light_dir = _normalize(torch.tensor([0.45, 0.85, 0.35], device=device))

    # Pre-advance states so we can compute exact next-frame optical flow
    obj_positions_by_t: List[List[torch.Tensor]] = []
    obj_vels_by_t: List[List[torch.Tensor]] = []
    for f in range(num_frames):
        obj_positions_by_t.append([o.pos.clone() for o in objs])
        obj_vels_by_t.append([o.vel.clone() for o in objs])
        dt = float(delta_t[f])
        for o in objs:
            o.pos = o.pos + o.vel * dt
            # Elastic bounce inside workspace bounds
            for axis, bound in ((0, 1.55), (2, 1.35)):
                if o.pos[axis] > bound:
                    o.pos[axis] = bound
                    o.vel[axis] = -o.vel[axis].abs()
                elif o.pos[axis] < -bound:
                    o.pos[axis] = -bound
                    o.vel[axis] = o.vel[axis].abs()

    frames_out = np.zeros((num_frames, 3, img_size, img_size), dtype=np.uint8)
    depth_out = np.zeros((num_frames, 1, depth_size, depth_size), dtype=np.float32)
    flow_out = np.zeros((num_frames, 2, img_size, img_size), dtype=np.float32)
    cam_pos_out = np.zeros((num_frames, 3), dtype=np.float32)
    cam_rot_out = np.zeros((num_frames, 3, 3), dtype=np.float32)
    det_boxes = np.zeros((num_frames, max_objs, 4), dtype=np.float32)
    det_classes = np.full((num_frames, max_objs), -1, dtype=np.int64)
    det_depths = np.zeros((num_frames, max_objs), dtype=np.float32)
    det_occlusion = np.zeros((num_frames, max_objs), dtype=np.float32)
    det_valid = np.zeros((num_frames, max_objs), dtype=bool)

    ys_px = torch.arange(img_size, device=device, dtype=torch.float32).view(img_size, 1).expand(img_size, img_size)
    xs_px = torch.arange(img_size, device=device, dtype=torch.float32).view(1, img_size).expand(img_size, img_size)
    uv_curr = torch.stack([xs_px + 0.5, ys_px + 0.5], dim=-1)

    for f in range(num_frames):
        cam_pos = cam_positions[f]
        cam_rot = cam_rotations[f]
        cam_pos_out[f] = cam_pos.cpu().numpy()
        cam_rot_out[f] = cam_rot.cpu().numpy()

        ro, rd, fy = _build_camera_rays(img_size, img_size, fov_deg, cam_pos, cam_rot, device)

        # Ground plane base
        t_min, n_min = _intersect_plane_y(ro, rd, 0.0)
        hit_id = torch.full((img_size, img_size), -1, dtype=torch.long, device=device)

        # Checkerboard floor albedo
        hp_floor = ro + rd * t_min.unsqueeze(-1)
        chk = ((torch.floor(hp_floor[..., 0] * 2.0) + torch.floor(hp_floor[..., 2] * 2.0)) % 2.0).abs()
        albedo = torch.where(
            chk.unsqueeze(-1) > 0.5,
            torch.tensor([0.72, 0.71, 0.68], device=device),
            torch.tensor([0.36, 0.38, 0.42], device=device),
        )
        # Sky gradient for rays missing geometry
        sky = torch.stack(
            [
                0.55 - 0.25 * rd[..., 1].clamp(0.0, 1.0),
                0.68 - 0.22 * rd[..., 1].clamp(0.0, 1.0),
                0.85 - 0.12 * rd[..., 1].clamp(0.0, 1.0),
            ],
            dim=-1,
        )

        # Track unoccluded hit masks for exact occlusion ratio computation
        unocc_counts = {}
        obj_t_list = []
        for idx, o in enumerate(objs):
            o.pos = obj_positions_by_t[f][idx]
            o.vel = obj_vels_by_t[f][idx]
            t_o, n_o = _intersect_object(ro, rd, o)
            obj_t_list.append(t_o)
            unocc_counts[idx] = int((t_o < INF * 0.5).sum().item())
            closer = t_o < t_min
            t_min = torch.where(closer, t_o, t_min)
            n_min = torch.where(closer.unsqueeze(-1), n_o, n_min)
            hit_id = torch.where(closer, torch.full_like(hit_id, idx), hit_id)
            albedo = torch.where(closer.unsqueeze(-1), o.color.view(1, 1, 3), albedo)

        hit_mask = t_min < INF * 0.5
        hp = ro + rd * t_min.unsqueeze(-1)

        # Shadow ray toward directional light
        shadow_ro = hp + n_min * 1e-3
        shadow_rd = light_dir.view(1, 1, 3).expand_as(shadow_ro)
        in_shadow = torch.zeros((img_size, img_size), dtype=torch.bool, device=device)
        for o in objs:
            t_s, _ = _intersect_object(shadow_ro, shadow_rd, o)
            in_shadow |= (t_s < INF * 0.5) & hit_mask

        # Blinn-Phong shading
        diff = (n_min * light_dir).sum(dim=-1).clamp(min=0.0)
        half_v = _normalize(light_dir - rd)
        spec = (n_min * half_v).sum(dim=-1).clamp(min=0.0) ** 24
        shade = 0.25 + (1.0 - in_shadow.float()) * (0.75 * diff + 0.25 * spec)
        rgb = torch.where(hit_mask.unsqueeze(-1), (albedo * shade.unsqueeze(-1)).clamp(0.0, 1.0), sky)
        frames_out[f] = (rgb.permute(2, 0, 1) * 255.0).byte().cpu().numpy()

        # Exact metric z-depth in camera frame (normalized to [0, 1])
        z_cam = ((hp - cam_pos) @ cam_rot)[..., 2]
        z_norm = torch.where(hit_mask, (z_cam / max_depth_m).clamp(1e-4, 1.0), torch.ones_like(z_cam))
        z_down = torch.nn.functional.interpolate(
            z_norm.view(1, 1, img_size, img_size),
            size=(depth_size, depth_size),
            mode="bilinear",
            align_corners=False,
        )[0]
        depth_out[f] = z_down.cpu().numpy()

        # Exact optical flow (object velocity + robot-arm camera ego-motion)
        if f + 1 < num_frames:
            dt = float(delta_t[f])
            vel_world = torch.zeros_like(hp)
            for idx, o in enumerate(objs):
                m_i = hit_id == idx
                if m_i.any():
                    vel_world[m_i] = o.vel
            hp_next = hp + vel_world * dt
            uv_next = _project_points_to_uv(hp_next, cam_positions[f + 1], cam_rotations[f + 1], fy, img_size, img_size)
            flow = torch.where(hit_mask.unsqueeze(-1), uv_next - uv_curr, torch.zeros_like(uv_curr))
            flow_out[f] = flow.permute(2, 0, 1).cpu().numpy()

        # Automatic detection & occlusion targets per object
        for idx, o in enumerate(objs):
            vis_mask = hit_id == idx
            vis_px = int(vis_mask.sum().item())
            tot_px = max(1, unocc_counts[idx])
            occ = 1.0 - min(1.0, vis_px / float(tot_px))
            if vis_px >= min_vis_px:
                ys_i = ys_px[vis_mask]
                xs_i = xs_px[vis_mask]
                x0, x1 = float(xs_i.min().item()), float(xs_i.max().item())
                y0, y1 = float(ys_i.min().item()), float(ys_i.max().item())
                cx = 0.5 * (x0 + x1) / img_size
                cy = 0.5 * (y0 + y1) / img_size
                bw = (x1 - x0 + 1.0) / img_size
                bh = (y1 - y0 + 1.0) / img_size
                det_boxes[f, idx] = [cx, cy, bw, bh]
                det_classes[f, idx] = o.cls_id
                det_depths[f, idx] = float(z_norm[vis_mask].median().item())
                det_occlusion[f, idx] = occ
                det_valid[f, idx] = True

    return {
        "frames": frames_out,
        "delta_t": delta_t,
        "depth": depth_out,
        "flow": flow_out,
        "cam_pos": cam_pos_out,
        "cam_rot": cam_rot_out,
        "det_boxes": det_boxes,
        "det_classes": det_classes,
        "det_depths": det_depths,
        "det_occlusion": det_occlusion,
        "det_valid": det_valid,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Vectorized 3D Ray-Traced Dynamic Scene Generator")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--num-videos", type=int, default=8)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--depth-size", type=int, default=64)
    p.add_argument("--max-objs", type=int, default=6)
    p.add_argument("--max-depth-m", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"[RAYTRACE] Generating {args.num_videos} videos ({args.frames}f @ {args.img_size}x{args.img_size}) on {device} -> {out_dir}")

    for v in range(args.num_videos):
        data = generate_video(
            seed=args.seed + v,
            num_frames=args.frames,
            img_size=args.img_size,
            depth_size=args.depth_size,
            max_objs=args.max_objs,
            max_depth_m=args.max_depth_m,
            device=device,
        )
        out_path = out_dir / f"rayscene_{v:04d}.npz"
        np.savez_compressed(out_path, **data)
        vis_mean = float(data["det_valid"].sum(axis=1).mean())
        occ_max = float(data["det_occlusion"][data["det_valid"]].max()) if data["det_valid"].any() else 0.0
        print(f"  [{v + 1}/{args.num_videos}] {out_path.name} | avg_visible_objs={vis_mean:.2f} | max_occlusion={occ_max:.2f}")


if __name__ == "__main__":
    main()
