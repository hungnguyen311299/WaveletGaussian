"""Online random masking (ORM, WaveletGaussian): one masked 3DGS replaces the leave-one-out models.

A single 3DGS is trained on the input views while n_m random rectangles inside the object's
bounding box (total area = area_frac x box area) are painted with the background colour in
the references; the rectangles drift sinusoidally during training. Its renders of the input
views, paired with the clean references, are the corrupted / clean pairs for LoRA fine-tuning.

Schedule (as leave_one_out_stage1/2): masked training up to the end of densification; then two
continuations from that state: a masked one that caches renders of all input views, and a clean
one; diffs.pkl = statistics of (clean - masked) Gaussian attributes, used by train_lora.py for
its on-the-fly corruptions. The output layout is that of the LOO stage, so
`train_lora.py --loo_dir <out>` works unchanged.

Usage: python orm.py -s <data dir> -m <out dir> -r <res> --sparse_view_num 4 --sh_degree 2
       --init_pcd_name visual_hull_4 --white_background --random_background
"""
import io
import math
import os
import pickle
import random
import sys
import time
from argparse import ArgumentParser, Namespace

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state
from utils.loss_utils import monodisp, ssim

ATTRIBUTE_KEYS = ['_xyz', '_features_dc', '_features_rest', '_scaling', '_rotation', '_opacity']


class RegionMasks:
    """num_regions drifting rectangles per input view, inside the object's bounding box."""

    def __init__(self, cameras, num_regions, area_frac, drift_frac, total_iters, seed):
        self.total = max(total_iters, 1)
        self.states = {}
        gen = torch.Generator().manual_seed(seed)
        uni = lambda a, b: a + (b - a) * torch.rand((), generator=gen).item()
        for cam in cameras:
            ys, xs = (cam.mask[0] > 0.5).nonzero(as_tuple=True)
            y1, y2, x1, x2 = ys.min().item(), ys.max().item() + 1, xs.min().item(), xs.max().item() + 1
            bh, bw = y2 - y1, x2 - x1
            regions = []
            for _ in range(num_regions):
                ar = uni(0.5, 2.0)
                h = max(2, min(bh, int(round(math.sqrt(area_frac * bh * bw / num_regions / ar)))))
                w = max(2, min(bw, int(round(h * ar))))
                regions.append({'y': uni(y1, y2 - h), 'x': uni(x1, x2 - w), 'h': h, 'w': w,
                                'ay': uni(0.5, 1.0) * drift_frac * bh, 'ax': uni(0.5, 1.0) * drift_frac * bw,
                                'py': uni(0, 2 * math.pi), 'px': uni(0, 2 * math.pi)})
            self.states[cam.uid] = {'bbox': (y1, x1, y2, x2), 'regions': regions, 'hw': tuple(cam.mask.shape[-2:])}

    def get(self, uid, iteration):
        """(H, W) bool mask; each rectangle is offset by (a_y sin(2 pi t + p_y), a_x cos(2 pi t + p_x))."""
        st = self.states[uid]
        y1, x1, y2, x2 = st['bbox']
        t = 2 * math.pi * min(max(iteration / self.total, 0.0), 1.0)
        out = torch.zeros(st['hw'], dtype=torch.bool, device='cuda')
        for r in st['regions']:
            top = int(round(min(max(r['y'] + r['ay'] * math.sin(t + r['py']), y1), y2 - r['h'])))
            left = int(round(min(max(r['x'] + r['ax'] * math.cos(t + r['px']), x1), x2 - r['w'])))
            out[top:top + r['h'], left:left + r['w']] = True
        return out


def loss_fn(opt, args, image, render_pkg, cam, bg, region):
    """leave_one_out_stage1's loss; the masked rectangles of the reference are painted white."""
    gt = cam.original_image.to(image.dtype).cuda()
    obj = cam.mask.cuda()
    if region is not None:
        gt = gt.clone()
        gt[:, region] = 1.0
    if opt.random_background:
        gt = gt * obj + bg[:, None, None] * (1 - obj).squeeze()
    alpha = render_pkg["rendered_alpha"]
    loss = (1.0 - opt.lambda_dssim) * (image - gt).abs().mean() + opt.lambda_dssim * (1.0 - ssim(image, gt))
    loss = loss + opt.lambda_silhouette * F.binary_cross_entropy(alpha, obj)
    if getattr(cam, "mono_depth", None) is not None:
        keep = (obj > 0.5) & (alpha > 0.5)
        if keep.sum() >= 10:
            disp_mono = 1 / cam.mono_depth.cuda()[keep].clamp(1e-6)
            disp_render = 1 / render_pkg["rendered_depth"][keep].clamp(1e-6)
            loss = loss + args.mono_depth_weight * monodisp(disp_mono, disp_render, 'l1')[-1]
    return loss


def train_phase(args, opt, pipe, scene, gaussians, cameras, masks, first, last, masked, state, cache=None):
    """Iterations first..last with leave_one_out_stage1's densification schedule."""
    white_bg = torch.tensor([1, 1, 1] if args.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    for iteration in range(first, last + 1):
        gaussians.update_learning_rate(iteration)
        if iteration % 10000 == 0:
            gaussians.oneupSHdegree()
        if not state['stack']:
            state['stack'] = cameras.copy()
        cam = state['stack'].pop(random.randint(0, len(state['stack']) - 1))
        bg = torch.rand((3), device="cuda") if opt.random_background else white_bg
        render_pkg = render(cam, gaussians, pipe, bg)
        region = masks.get(cam.uid, iteration) if masked else None
        loss = loss_fn(opt, args, render_pkg["render"], render_pkg, cam, bg, region)
        loss.backward()
        with torch.no_grad():
            if iteration < opt.densify_until_iter:
                vis, radii = render_pkg["visibility_filter"], render_pkg["radii"]
                gaussians.max_radii2D[vis] = torch.max(gaussians.max_radii2D[vis], radii[vis])
                gaussians.add_densification_stats(render_pkg["viewspace_points"], vis)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                if iteration % opt.opacity_reset_interval == 0 or (args.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
                if iteration % opt.remove_outliers_interval == 0 or (args.white_background and iteration == opt.densify_from_iter):
                    gaussians.remove_outliers(opt, iteration, linear=True)
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
            # every time all views were visited once: cache renders of all input views
            if cache is not None and not state['stack'] and cache['saved'] < args.cache_samples:
                for view_cam, image_id in zip(cameras, cache['ids']):
                    rendering = render(view_cam, gaussians, pipe, white_bg)["render"]
                    vdir = os.path.join(args.model_path, f'leave_{image_id}')
                    torchvision.utils.save_image(rendering, os.path.join(vdir, 'left_image', f'sample_{iteration}.png'))
                    # its masked regions: the holes for an inpainting LoRA (train_lora.py --inpaint)
                    torchvision.utils.save_image(masks.get(view_cam.uid, iteration).float()[None],
                                                 os.path.join(vdir, 'region_mask', f'mask_{iteration}.png'))
                cache['saved'] += 1
        if iteration % 1000 == 0:
            print(f"[ITER {iteration}] {'masked' if masked else 'clean'} loss {loss.item():.4f} "
                  f"n={gaussians.get_xyz.shape[0]}", flush=True)


def main():
    parser = ArgumentParser(description="Online random masking")
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--sparse_view_num", type=int, default=4)
    parser.add_argument("--use_mask", default=True)
    parser.add_argument("--init_pcd_name", default="origin", type=str)
    parser.add_argument("--mono_depth_weight", type=float, default=0.0005)
    parser.add_argument("--num_regions", type=int, default=10)
    parser.add_argument("--area_frac", type=float, default=0.5)
    parser.add_argument("--drift_frac", type=float, default=0.1)
    parser.add_argument("--cache_samples", type=int, default=25)
    parser.add_argument("--mask_seed", type=int, default=0)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations = []

    start = time.time()
    safe_state(args.quiet)
    ids = np.atleast_1d(np.loadtxt(os.path.join(args.source_path, f"sparse_{args.sparse_view_num}.txt"), dtype=np.int32)).tolist()
    dataset, opt, pipe = lp.extract(args), op.extract(args), pp.extract(args)
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as f:
        f.write(str(Namespace(**vars(args))))
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, shuffle=False, extra_opts=args)
    gaussians.training_setup(opt)
    cameras = scene.getTrainCameras().copy()
    assert len(cameras) == len(ids), (len(cameras), ids)
    for cam, image_id in zip(cameras, ids):
        os.makedirs(os.path.join(args.model_path, f'leave_{image_id}', 'left_image'), exist_ok=True)
        os.makedirs(os.path.join(args.model_path, f'leave_{image_id}', 'region_mask'), exist_ok=True)
        torchvision.utils.save_image(cam.original_image[0:3], os.path.join(args.model_path, f'leave_{image_id}', 'gt.png'))
    masks = RegionMasks(cameras, args.num_regions, args.area_frac, args.drift_frac, opt.iterations, args.mask_seed)

    # masked training until densification ends, then a masked branch (caches renders) and a clean branch
    branch = opt.densify_until_iter
    state = {'stack': None}
    train_phase(args, opt, pipe, scene, gaussians, cameras, masks, 1, branch, True, state)
    snapshot = io.BytesIO()  # deep copy: capture() returns the live tensors
    torch.save(gaussians.capture(), snapshot)
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
    stack_uids = [c.uid for c in (state['stack'] or [])]

    train_phase(args, opt, pipe, scene, gaussians, cameras, masks, branch + 1, opt.iterations, True, state,
                cache={'saved': 0, 'ids': ids})
    masked_final = [t.detach().clone() for t in gaussians.cache]

    snapshot.seek(0)
    gaussians.restore(torch.load(snapshot, weights_only=False), opt)
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2]); torch.cuda.set_rng_state_all(rng[3])
    by_uid = {c.uid: c for c in cameras}
    state = {'stack': [by_uid[u] for u in stack_uids]}
    train_phase(args, opt, pipe, scene, gaussians, cameras, masks, branch + 1, opt.iterations, False, state)
    clean_final = [t.detach() for t in gaussians.cache]

    stats = {key: [torch.mean((c - m).float(), 0).cpu().numpy(), torch.std((c - m).float(), 0).cpu().numpy()]
             for key, c, m in zip(ATTRIBUTE_KEYS, clean_final, masked_final) if c.numel() > 0}
    for image_id in ids:
        with open(os.path.join(args.model_path, f'leave_{image_id}', 'diffs.pkl'), 'wb') as f:
            pickle.dump(stats, f)
    with open(os.path.join(args.model_path, "time.txt"), "w") as f:
        f.write(f"{time.time() - start}")
    print(f"ORM done in {time.time() - start:.1f} s -> {args.model_path}")


if __name__ == "__main__":
    main()
