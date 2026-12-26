"""Wavelet shrinkage via self-distillation (final stage of our pipeline).

1. Opacity rule: Gaussians whose summed blending weight T * alpha over the training views is
   below --tau pixels (i.e. never observed by an input view) get opacity x --tau_factor.
2. Self-distillation: a frozen copy (teacher) renders random orbit views; their two-level Haar
   HF subbands are scaled by f1 (level 1) and f2 (level 2). The student is fine-tuned to match
   these shrunk novel views (L1, weight --lambda_novel) while keeping the usual 3DGS loss on the
   input views, so detail the photos observed is kept. Geometry is frozen; colours (SH) and
   opacities are trained.

Usage: python shrink_distill.py -m <coarse 3DGS dir> --load_ply <repaired.ply> --out_ply <final.ply>
       --sparse_view_num 4 --sh_degree 2 --init_pcd_name visual_hull_4 --white_background
"""
import json
import math
import os
import random
import time
from argparse import ArgumentParser

import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import GaussianModel, Scene
from scene.cameras import Render_Camera
from utils.general_utils import inverse_sigmoid
from utils.loss_utils import l1_loss, ssim
from utils.wavelet import shrink


def training_contribution(gaussians, cams, pipe):
    """Summed blending weight T * alpha (in pixels) of every Gaussian over the given views,
    computed as d(sum of the rendered image) / d(DC colour) / (3 C0)."""
    C0 = 0.28209479177387814
    black = torch.zeros(3, device="cuda")
    weight = torch.zeros(gaussians.get_xyz.shape[0], device="cuda")
    gaussians._features_dc.requires_grad_(True)
    for cam in cams:
        gaussians._features_dc.grad = None
        render(cam, gaussians, pipe, black)["render"].sum().backward()
        weight += gaussians._features_dc.grad.reshape(weight.shape[0], -1).sum(-1) / (3 * C0)
    gaussians._features_dc.grad = None
    return weight


def orbit_sampler(train_cams, center):
    """Random cameras looking at `center`: mean training-camera distance, any azimuth,
    elevation within the training cameras' range +-10 degrees."""
    up = -torch.stack([c.world_view_transform[:3, :3].T[1] for c in train_cams]).mean(0)
    up = up / up.norm()
    d = torch.stack([c.camera_center for c in train_cams]) - center[None]
    dist = d.norm(dim=-1).mean()
    elev = torch.asin(((d / d.norm(dim=-1, keepdim=True)) @ up).clamp(-1, 1))
    lo, hi = float(elev.min()) - math.radians(10), float(elev.max()) + math.radians(10)
    e1 = torch.linalg.cross(up, torch.tensor([1.0, 0.0, 0.0], device=up.device))
    if e1.norm() < 1e-3:
        e1 = torch.linalg.cross(up, torch.tensor([0.0, 1.0, 0.0], device=up.device))
    e1 = e1 / e1.norm()
    e2 = torch.linalg.cross(up, e1)
    ref = train_cams[0]

    def sample():
        az, el = random.uniform(0, 2 * math.pi), random.uniform(lo, hi)
        cam_center = center + dist * (math.cos(el) * (math.cos(az) * e1 + math.sin(az) * e2) + math.sin(el) * up)
        z = (center - cam_center) / (center - cam_center).norm()
        y = -up + (up @ z) * z
        y = y / y.norm()
        R_wc = torch.stack([torch.linalg.cross(y, z), y, z])
        return Render_Camera(R_wc.T.cpu(), (-R_wc @ cam_center).cpu(), ref.FoVx, ref.FoVy,
                             torch.zeros(3, ref.image_height, ref.image_width), None, None, white_background=True)
    return sample


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--sparse_view_num", default=-1, type=int)
    parser.add_argument("--init_pcd_name", default="origin", type=str)
    parser.add_argument("--use_mask", default=True)
    parser.add_argument("--load_ply", required=True, type=str, help="repaired 3DGS")
    parser.add_argument("--out_ply", required=True, type=str)
    parser.add_argument("--tau", default=1.0, type=float, help="opacity rule: observed-weight threshold (px)")
    parser.add_argument("--tau_factor", default=0.5, type=float, help="opacity rule: factor (1 = off)")
    parser.add_argument("--iters", default=2000, type=int, help="distillation steps (0 = opacity rule only)")
    parser.add_argument("--f1", default=0.5, type=float, help="level-1 HF shrinkage factor")
    parser.add_argument("--f2", default=0.75, type=float, help="level-2 HF shrinkage factor")
    parser.add_argument("--lambda_novel", default=4.0, type=float)
    parser.add_argument("--seed", default=0, type=int)
    args = get_combined_args(parser)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset, pipe = model.extract(args), pipeline.extract(args)

    student = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, student, load_iteration=args.iteration, shuffle=False, extra_opts=args, load_ply=args.load_ply)
    train_cams = scene.getTrainCameras()
    t0 = time.time()

    # 1. opacity rule
    weight = training_contribution(student, train_cams, pipe)
    with torch.no_grad():
        scale = torch.where(weight < args.tau, args.tau_factor, 1.0)
        opacity = (student.get_opacity * scale[:, None]).clamp(1e-6, 1 - 1e-6)
        student._opacity.data.copy_(inverse_sigmoid(opacity))
    print(f"opacity rule: {int((weight < args.tau).sum())} / {weight.numel()} Gaussians x {args.tau_factor}")

    # 2. self-distillation towards HF-shrunk novel views
    teacher = GaussianModel(dataset.sh_degree)
    teacher.load_ply(args.load_ply)
    teacher._opacity.data.copy_(student._opacity.data)
    with torch.no_grad():
        alpha = teacher.get_opacity[:, 0]
        center = teacher.get_xyz[alpha > 0.5].mean(0) if (alpha > 0.5).sum() > 100 else teacher.get_xyz.mean(0)
    sample_camera = orbit_sampler(train_cams, center)

    for name in ("_xyz", "_scaling", "_rotation"):
        getattr(student, name).requires_grad_(False)
    optimizer = torch.optim.Adam([{"params": [student._features_dc], "lr": 0.0025},
                                  {"params": [student._features_rest], "lr": 0.0025 / 20},
                                  {"params": [student._opacity], "lr": 0.05}], eps=1e-15)
    white = torch.ones(3, device="cuda")
    for it in range(args.iters):
        cam = random.choice(train_cams)
        image, gt = render(cam, student, pipe, white)["render"], cam.original_image.cuda()
        loss_known = 0.8 * l1_loss(image, gt) + 0.2 * (1 - ssim(image, gt))
        novel_cam = sample_camera()
        with torch.no_grad():
            target = shrink(render(novel_cam, teacher, pipe, white)["render"], args.f1, args.f2)
        loss_novel = l1_loss(render(novel_cam, student, pipe, white)["render"], target)
        loss = loss_known + args.lambda_novel * loss_novel
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if it % 500 == 0 or it == args.iters - 1:
            print(f"[{it}] known-view loss {loss_known.item():.4f}, novel-view loss {loss_novel.item():.4f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_ply)), exist_ok=True)
    student.save_ply(args.out_ply)
    with open(os.path.splitext(args.out_ply)[0] + ".json", "w") as f:
        json.dump({"seconds": time.time() - t0, **{k: getattr(args, k) for k in
                   ("load_ply", "tau", "tau_factor", "iters", "f1", "f2", "lambda_novel", "seed")}}, f, indent=2)


if __name__ == "__main__":
    main()
