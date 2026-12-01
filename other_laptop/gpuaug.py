"""Batched augmentation on the GPU, for machines with too few CPU cores.

Why this exists
---------------
The CPU pipeline in ``finetune.TileSet`` decodes a uint8 tile into a PIL
image and runs grayscale, autocontrast, resized crop, rotation, jitter,
blur and sharpness in DataLoader worker processes.  Measured on a 12-core
laptop that supplies 382 tiles/s, comfortably ahead of a GTX 1650's 59.
On a Colab T4 the machine has **2 vCPUs**, which projects to about 65
tiles/s against a GPU that wants 350+, so the GPU would idle most of the
time and a 5-fold run would take all day.

So the workers here do nothing but copy uint8 bytes out of the memmap, and
every transform runs on the GPU on the whole batch at once, with
**per-sample** random parameters.  That last point is the reason this is
hand-written rather than a call to ``transforms.v2``: v2 accepts a batched
tensor but draws one set of parameters and applies it to every image in
the batch, so all 32 tiles would get the same crop, the same rotation and
the same brightness.  That is a much weaker augmentation than the CPU path
and it would quietly change the experiment.

Deviations from the CPU path
----------------------------
Two, both documented rather than hidden, and neither favours the result:

1. ``RandomRotation`` on the CPU interpolates NEAREST (torchvision's
   default).  Here the crop and the rotation are composed into a single
   affine matrix and resampled once, bilinearly.  One resample instead of
   two is less destructive, and bilinear is smoother than nearest.
2. ``ColorJitter`` permutes its operations per call.  Only brightness and
   contrast are active here and both are affine in the pixel value, so the
   order is drawn once per batch instead of once per image.

Everything else matches torchvision's functional definitions, including
autocontrast's handling of a flat tile, ``adjust_contrast`` blending
against the grayscale mean, reflect padding in the blur, and
``adjust_sharpness`` leaving the one-pixel border untouched.

Grayscale tiles are carried as a single channel all the way through and
only expanded to three at the end, which makes every op here three times
cheaper than it looks.
"""
import math

import torch
import torch.nn.functional as F

# RandomRotation(5, fill=(128, 128, 128)) on the CPU side.
FILL = 128.0 / 255.0
# torchvision's rgb_to_grayscale weights.
LUMA = (0.2989, 0.587, 0.114)


def _u(n, lo, hi, device):
    return torch.empty(n, device=device).uniform_(lo, hi)


class GpuAug:
    """Call on a uint8 (N, H, W, C) batch already on the device.

    Returns a normalised float32 (N, 3, H, W) batch, exactly what the
    model expects and exactly what the CPU ``TileSet`` returned.
    """

    def __init__(self, train, mean, std, tile_px=224, gray=True,
                 device="cuda", degrees=5.0, scale=(0.6, 1.0),
                 ratio=(0.8, 1.25), jitter=0.6, blur_p=0.3, sharp_p=0.3):
        self.train = bool(train)
        self.gray = bool(gray)
        self.P = int(tile_px)
        self.device = device
        self.degrees = float(degrees)
        self.scale = tuple(scale)
        self.ratio = tuple(ratio)
        self.jitter = float(jitter)
        self.blur_p = float(blur_p)
        self.sharp_p = float(sharp_p)

        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self.luma = torch.tensor(LUMA, device=device).view(1, 3, 1, 1)

        # adjust_sharpness' degenerate kernel: ones with a 5 in the middle.
        k = torch.ones(3, 3, device=device)
        k[1, 1] = 5.0
        self.sharp_k = (k / k.sum()).view(1, 1, 3, 3)

        self._off = torch.arange(-2, 3, device=device, dtype=torch.float32)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, u8):
        x = u8.permute(0, 3, 1, 2).float().div_(255.0)      # N,3,H,W in [0,1]

        if self.gray:
            # One channel from here on; re-expanded to three at the end so
            # the ImageNet-pretrained conv1 still sees what it expects.
            x = (x * self.luma).sum(1, keepdim=True)

        x = self._autocontrast(x)

        if self.train:
            x = self._geometry(x)
            x = self._jitter(x)
            x = self._blur(x)
            x = self._sharpen(x)

        if self.gray:
            x = x.expand(-1, 3, -1, -1)
        return (x - self.mean) / self.std

    # ------------------------------------------------------------------
    def _autocontrast(self, x):
        """F.autocontrast: stretch each image to fill [0, 1].

        Deterministic, and applied to train and test alike, so absolute
        exposure carries no session information either way.
        """
        mn = x.amin(dim=(-2, -1), keepdim=True)
        mx = x.amax(dim=(-2, -1), keepdim=True)
        flat = mx <= mn                      # a constant tile: leave it alone
        mn = torch.where(flat, torch.zeros_like(mn), mn)
        mx = torch.where(flat, torch.ones_like(mx), mx)
        return ((x - mn) / (mx - mn)).clamp_(0.0, 1.0)

    # ------------------------------------------------------------------
    def _rrc(self, n, H, W, device):
        """RandomResizedCrop.get_params, vectorised over the batch.

        The rejection loop is reproduced rather than approximated: with
        scale up to 1.0 and ratio up to 1.25 a proposal really can exceed
        the tile, so clamping instead of rejecting would bias the crops.
        """
        area = float(H * W)
        lr0, lr1 = math.log(self.ratio[0]), math.log(self.ratio[1])
        h = torch.zeros(n, device=device)
        w = torch.zeros(n, device=device)
        ok = torch.zeros(n, dtype=torch.bool, device=device)

        for _ in range(10):
            ta = area * _u(n, self.scale[0], self.scale[1], device)
            ar = torch.exp(_u(n, lr0, lr1, device))
            cw = torch.sqrt(ta * ar).round()
            ch = torch.sqrt(ta / ar).round()
            good = (~ok) & (cw > 0) & (cw <= W) & (ch > 0) & (ch <= H)
            w = torch.where(good, cw, w)
            h = torch.where(good, ch, h)
            ok |= good

        side = float(min(H, W))              # torchvision's centre-crop fallback
        w = torch.where(ok, w, torch.full_like(w, side))
        h = torch.where(ok, h, torch.full_like(h, side))
        i = (torch.rand(n, device=device) * (H - h + 1.0)).floor()
        j = (torch.rand(n, device=device) * (W - w + 1.0)).floor()
        return i, j, h, w

    def _geometry(self, x):
        """Crop, resize and rotate in one resample.

        grid_sample maps output coordinates back to input coordinates, so
        the matrix is the inverse of crop-then-resize-then-rotate read
        right to left: undo the rotation in the square output frame, then
        scale to the crop rectangle's aspect, then translate onto it.
        """
        n, C, H, W = x.shape
        dev = x.device
        i, j, h, w = self._rrc(n, H, W, dev)

        sx = w / W                                   # half-extent, normalised
        sy = h / H
        cx = (2.0 * (j + w / 2.0) / W) - 1.0         # centre, normalised
        cy = (2.0 * (i + h / 2.0) / H) - 1.0

        a = _u(n, -self.degrees, self.degrees, dev) * (math.pi / 180.0)
        cos, sin = torch.cos(a), torch.sin(a)

        theta = torch.zeros(n, 2, 3, device=dev)
        theta[:, 0, 0] = sx * cos
        theta[:, 0, 1] = -sx * sin
        theta[:, 0, 2] = cx
        theta[:, 1, 0] = sy * sin
        theta[:, 1, 1] = sy * cos
        theta[:, 1, 2] = cy

        grid = F.affine_grid(theta, (n, C, self.P, self.P),
                             align_corners=False)
        # Sampling around FILL rather than 0 makes 'zeros' padding produce
        # the same mid-gray the CPU path fills rotated corners with.
        out = F.grid_sample(x - FILL, grid, mode="bilinear",
                            padding_mode="zeros", align_corners=False)
        return (out + FILL).clamp_(0.0, 1.0)

    # ------------------------------------------------------------------
    def _jitter(self, x):
        """ColorJitter(brightness=j, contrast=j).

        Heavy on both because exposure and contrast ARE a photo session's
        signature; under grayscale there is no saturation or hue left for
        them to move.
        """
        n = x.shape[0]
        dev = x.device
        lo, hi = max(0.0, 1.0 - self.jitter), 1.0 + self.jitter
        b = _u(n, lo, hi, dev).view(n, 1, 1, 1)
        c = _u(n, lo, hi, dev).view(n, 1, 1, 1)

        def bright(t):
            return (t * b).clamp(0.0, 1.0)

        def contrast(t):
            if t.shape[1] == 3:
                m = (t * self.luma).sum(1, keepdim=True)
            else:
                m = t
            m = m.mean(dim=(-3, -2, -1), keepdim=True)
            return (c * t + (1.0 - c) * m).clamp(0.0, 1.0)

        # torchvision draws the order per call; both ops are affine in the
        # pixel value, so one draw per batch loses nothing that matters.
        if bool(torch.rand(()) < 0.5):
            return contrast(bright(x))
        return bright(contrast(x))

    # ------------------------------------------------------------------
    def _blur(self, x):
        """GaussianBlur(5, sigma=(0.1, 2.0)) applied to a p fraction.

        Sessions differ in focus as well as exposure, so neither can be
        allowed to stand in for a class.  Unselected images are given
        sigma 1e-6, whose normalised kernel underflows to an exact
        [0, 0, 1, 0, 0] delta, so they pass through untouched and the
        batch stays one kernel launch instead of two plus a gather.
        """
        n, C, H, W = x.shape
        dev = x.device
        sigma = torch.where(torch.rand(n, device=dev) < self.blur_p,
                            _u(n, 0.1, 2.0, dev),
                            torch.full((n,), 1e-6, device=dev))

        k = torch.exp(-(self._off.view(1, 5) ** 2)
                      / (2.0 * sigma.view(n, 1) ** 2))
        k = k / k.sum(1, keepdim=True)

        # One depthwise group per (image, channel) is what makes the sigma
        # per-sample rather than per-batch.
        xr = x.reshape(1, n * C, H, W)
        wh = k.view(n, 1, 1, 1, 5).expand(n, C, 1, 1, 5).reshape(n * C, 1, 1, 5)
        xr = F.conv2d(F.pad(xr, (2, 2, 0, 0), mode="reflect"), wh,
                      groups=n * C)
        wv = k.view(n, 1, 1, 5, 1).expand(n, C, 1, 5, 1).reshape(n * C, 1, 5, 1)
        xr = F.conv2d(F.pad(xr, (0, 0, 2, 2), mode="reflect"), wv,
                      groups=n * C)
        return xr.reshape(n, C, H, W)

    # ------------------------------------------------------------------
    def _sharpen(self, x):
        """RandomAdjustSharpness(2.0, p=p).

        F.adjust_sharpness convolves the interior only and keeps the
        original one-pixel border, then blends; with factor 2 the blend is
        2*img - degenerate.
        """
        n, C = x.shape[0], x.shape[1]
        w = self.sharp_k.expand(C, 1, 3, 3)
        deg = x.clone()
        deg[..., 1:-1, 1:-1] = F.conv2d(x, w, groups=C)
        out = (2.0 * x - deg).clamp(0.0, 1.0)
        sel = (torch.rand(n, 1, 1, 1, device=x.device) < self.sharp_p)
        return torch.where(sel, out, x)
