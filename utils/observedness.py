"""Which Gaussians / pixels the input views observe (holes for the inpainting repair).

hidden_gaussians: a Gaussian is seen by an input view if its centre projects inside the image and
is not behind the rendered surface there (z <= D + max(rel * D, k * s_max), D = rendered depth /
alpha), or the pixel is background (alpha < 0.5: the view carves it away). Hidden = seen by none.
unobserved_pixels: pixels of a view whose colour comes mostly from hidden Gaussians.
"""
import cv2
import numpy as np
import torch

from gaussian_renderer import render


@torch.no_grad()
def hidden_gaussians(gaussians, cams, pipe, rel=0.01, k=3.0):
    xyz1 = torch.cat([gaussians.get_xyz, torch.ones_like(gaussians.get_xyz[:, :1])], 1)
    smax = gaussians.get_scaling.max(1).values
    seen = torch.zeros(xyz1.shape[0], dtype=torch.bool, device=xyz1.device)
    for cam in cams:
        pkg = render(cam, gaussians, pipe, torch.ones(3, device=xyz1.device))
        alpha = pkg["rendered_alpha"].reshape(pkg["rendered_alpha"].shape[-2:])
        depth = pkg["rendered_depth"].reshape(alpha.shape)
        H, W = alpha.shape
        p = xyz1 @ cam.full_proj_transform
        ndc = p[:, :2] / (p[:, 3:4] + 1e-7)
        u, v = ((ndc[:, 0] + 1.0) * W - 1.0) * 0.5, ((ndc[:, 1] + 1.0) * H - 1.0) * 0.5
        z = (xyz1 @ cam.world_view_transform)[:, 2]
        ok = (p[:, 3] > 0) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
        a = alpha[v[ok].round().long(), u[ok].round().long()]
        d = depth[v[ok].round().long(), u[ok].round().long()] / a.clamp_min(1e-4)
        front = (a < 0.5) | (z[ok] <= d + torch.maximum(rel * d, k * smax[ok]))
        seen[ok.nonzero(as_tuple=True)[0][front]] = True
    return ~seen


@torch.no_grad()
def unobserved_pixels(cam, gaussians, pipe, hidden, frac=0.5, min_alpha=0.5, dilate=3):
    """HxW bool: alpha > min_alpha and more than frac of the pixel's alpha from hidden Gaussians."""
    color = hidden.float()[:, None].expand(-1, 3).contiguous()
    pkg = render(cam, gaussians, pipe, torch.zeros(3, device=color.device), override_color=color)
    alpha = pkg["rendered_alpha"].reshape(pkg["render"].shape[-2:])
    hole = ((alpha > min_alpha) & (pkg["render"][0] > frac * alpha)).cpu().numpy()
    if dilate > 0 and hole.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        hole = cv2.dilate(hole.astype(np.uint8), kernel) > 0
    return hole
