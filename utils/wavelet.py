"""Haar wavelet transform used for LL-domain diffusion and wavelet shrinkage.

Per 2x2 block [[a, b], [c, d]] and colour channel:
    LL = (a + b + c + d) / 4   (block mean: stays in the image's value range,
                                so the SD VAE can encode it as a half-size image)
    H  = (a - b + c - d) / 4,  V = (a + b - c - d) / 4,  D = (a - b - c + d) / 4
Inverse: a = LL + H + V + D, b = LL - H + V - D, c = LL + H - V - D, d = LL - H - V + D.
"""
import torch
import torch.nn.functional as F

# rows: LL, H, V, D; columns: block positions a, b, c, d
_SIGNS = torch.tensor([[1., 1., 1., 1.],
                       [1., -1., 1., -1.],
                       [1., 1., -1., -1.],
                       [1., -1., -1., 1.]])


def haar_dwt(x):
    """B,C,H,W (H, W even) -> LL [B,C,H/2,W/2], HF [B,3C,H/2,W/2] (H, V, D per channel)."""
    b, c = x.shape[:2]
    weight = (_SIGNS / 4).view(4, 1, 2, 2).repeat(c, 1, 1, 1).to(x)
    bands = F.conv2d(x, weight, stride=2, groups=c).view(b, c, 4, x.shape[-2] // 2, x.shape[-1] // 2)
    return bands[:, :, 0], bands[:, :, 1:].reshape(b, 3 * c, *bands.shape[-2:])


def haar_idwt(ll, hf):
    """Exact inverse of haar_dwt."""
    b, c = ll.shape[:2]
    bands = torch.cat([ll.unsqueeze(2), hf.view(b, c, 3, *ll.shape[-2:])], 2).view(b, 4 * c, *ll.shape[-2:])
    weight = _SIGNS.view(4, 1, 2, 2).repeat(c, 1, 1, 1).to(ll)
    return F.conv_transpose2d(bands, weight, stride=2, groups=c)


def haar_ll(x):
    """Level-1 LL subband (2x2 block mean) of a B,C,H,W tensor."""
    return haar_dwt(x)[0]


def _pad_even(x):
    return F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="replicate")


def shrink(img, f1, f2):
    """Wavelet shrinkage of a C,H,W image: two-level Haar DWT, HF subbands of
    level k scaled by f_k, inverse DWT (the LL2 subband is kept)."""
    h, w = img.shape[-2:]
    ll1, hf1 = haar_dwt(_pad_even(img[None]))
    ll2, hf2 = haar_dwt(_pad_even(ll1))
    rec1 = haar_idwt(ll2, f2 * hf2)[..., :ll1.shape[-2], :ll1.shape[-1]]
    return haar_idwt(rec1, f1 * hf1)[0, :, :h, :w]


class LearnableIDWT(torch.nn.Module):
    """Inverse DWT with learnable 4x4 synthesis filters (stride 2), initialised to exact Haar;
    regularization() penalises the drift from Haar."""

    def __init__(self, channels=3):
        super().__init__()
        self.channels = channels
        haar = torch.zeros(4, 1, 4, 4)
        haar[:, :, 1:3, 1:3] = _SIGNS.view(4, 1, 2, 2)
        haar = haar.repeat(channels, 1, 1, 1)
        self.register_buffer("haar", haar.clone(), persistent=False)
        self.weight = torch.nn.Parameter(haar)

    def forward(self, ll, hf):
        b, c = ll.shape[:2]
        bands = torch.cat([ll.unsqueeze(2), hf.view(b, c, 3, *ll.shape[-2:])], 2).view(b, 4 * c, *ll.shape[-2:])
        return F.conv_transpose2d(bands, self.weight.to(bands.dtype), stride=2, padding=1, groups=c)

    def regularization(self):
        return (self.weight - self.haar).square().mean()


def _block(cin, cout):
    return torch.nn.Sequential(torch.nn.Conv2d(cin, cout, 3, padding=1), torch.nn.SiLU(),
                               torch.nn.Conv2d(cout, cout, 3, padding=1), torch.nn.SiLU())


class HFRefiner(torch.nn.Module):
    """Lightweight two-level U-Net (~0.3M parameters) at LL resolution:
    (render HF, repaired LL) -> refined HF = render HF + residual. The output layer starts at
    zero, so an untrained refiner returns the render's HF unchanged."""

    def __init__(self, channels=3, widths=(32, 64, 64)):
        super().__init__()
        w0, w1, w2 = widths
        self.enc0, self.enc1, self.mid = _block(4 * channels, w0), _block(w0, w1), _block(w1, w2)
        self.dec1, self.dec0 = _block(w2 + w1, w1), _block(w1 + w0, w0)
        self.out = torch.nn.Conv2d(w0, 3 * channels, 3, padding=1)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, render_hf, ll):
        e0 = self.enc0(torch.cat([render_hf, ll], 1))
        e1 = self.enc1(F.avg_pool2d(e0, 2))
        m = self.mid(F.avg_pool2d(e1, 2))
        d1 = self.dec1(torch.cat([F.interpolate(m, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], 1))
        d0 = self.dec0(torch.cat([F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], 1))
        return render_hf + self.out(d0)


def ll_hint(control):
    """LL subband of a ControlNet hint (B,3,H,W in [0, 1]). Inpainting holes (-1) stay -1: a 2x2
    block with any hole pixel is a hole. Without holes this equals haar_ll."""
    hole = F.max_pool2d((control < 0).any(1, keepdim=True).float(), 2) > 0
    return torch.where(hole, torch.full_like(hole, -1.0, dtype=control.dtype), haar_ll(control))
