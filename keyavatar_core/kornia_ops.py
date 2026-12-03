import torch
import torch.nn.functional as F

try:
    from kornia.morphology import dilation, erosion
    from kornia.filters import gaussian_blur2d
except Exception:
    def _kernel_hw(kernel):
        if isinstance(kernel, torch.Tensor):
            if kernel.ndim == 2:
                return int(kernel.shape[0]), int(kernel.shape[1])
            if kernel.ndim >= 4:
                return int(kernel.shape[-2]), int(kernel.shape[-1])
        if isinstance(kernel, (tuple, list)):
            return int(kernel[0]), int(kernel[1])
        k = int(kernel)
        return k, k

    def _safe_odd(k):
        k = max(1, int(k))
        return k if (k % 2 == 1) else (k + 1)

    def dilation(x, kernel):
        kh, kw = _kernel_hw(kernel)
        kh, kw = _safe_odd(kh), _safe_odd(kw)
        return F.max_pool2d(x, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2))

    def erosion(x, kernel):
        kh, kw = _kernel_hw(kernel)
        kh, kw = _safe_odd(kh), _safe_odd(kw)
        return -F.max_pool2d(-x, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2))

    def gaussian_blur2d(x, kernel_size, sigma):
        kh, kw = _kernel_hw(kernel_size)
        kh, kw = _safe_odd(kh), _safe_odd(kw)
        return F.avg_pool2d(x, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2))
