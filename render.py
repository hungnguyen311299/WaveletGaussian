#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
"""Test-view evaluation: render the held-out views with a trained 3DGS and report PSNR / SSIM / LPIPS
(the GaussianObject protocol). Writes <results_folder>/test/ours_<iter>/{renders,gt,results.json}.
Usage: python render.py -m <coarse dir> --load_ply <model.ply> --results_folder <out dir>
       --sparse_view_num 4 --sh_degree 2 --init_pcd_name visual_hull_4 --white_background"""
import json
import os
from argparse import ArgumentParser

import lpips
import torch
import torchvision
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import ssim


@torch.no_grad()
def evaluate(dataset, pipeline, args):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False, extra_opts=args,
                  load_ply=args.load_ply)
    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    out = os.path.join(args.results_folder or dataset.model_path, "test", f"ours_{scene.loaded_iter}")
    os.makedirs(os.path.join(out, "renders"), exist_ok=True)
    os.makedirs(os.path.join(out, "gt"), exist_ok=True)
    lpips_fn = lpips.LPIPS(net="vgg").cuda()

    views = scene.getTestCameras()
    ssims = psnrs = lpipss = 0.0
    for idx, view in enumerate(tqdm(views, desc="Evaluating")):
        rendering = render(view, gaussians, pipeline, background)["render"]
        gt = view.original_image[0:3, :, :]
        ssims += ssim(rendering, gt).mean().item()
        psnrs += psnr(rendering, gt).mean().item()
        lpipss += lpips_fn(rendering, gt).item()
        torchvision.utils.save_image(rendering, os.path.join(out, "renders", f"{idx:05d}.png"))
        torchvision.utils.save_image(gt, os.path.join(out, "gt", f"{idx:05d}.png"))
    results = {"SSIM": ssims / len(views), "PSNR": psnrs / len(views), "LPIPS": lpipss / len(views)}
    with open(os.path.join(out, "results.json"), "w") as fp:
        json.dump(results, fp, indent=True)
    print(results)


if __name__ == "__main__":
    parser = ArgumentParser(description="Test-view evaluation")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--sparse_view_num", type=int, default=-1)
    parser.add_argument("--init_pcd_name", default="origin", type=str)
    parser.add_argument("--use_mask", default=True)
    parser.add_argument("--load_ply", default=None, type=str, help="model to evaluate (default: the -m folder's)")
    parser.add_argument("--results_folder", default=None, type=str, help="output folder (default: the -m folder)")
    args = get_combined_args(parser)
    safe_state(args.quiet)
    evaluate(model.extract(args), pipeline.extract(args), args)
