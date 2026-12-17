"""Grad-CAM + a 'focus' score that checks whether the explanation is anatomically sensible."""
import numpy as np, torch, torch.nn.functional as F


def gradcam(model, layer, x, cls=None):
    """x: (1,3,H,W) tensor on model device. Returns (H,W) map in [0,1], predicted class."""
    acts, grads = [], []
    def fwd(m, i, o):
        acts.append(o)
        if o.requires_grad: o.register_hook(lambda g: grads.append(g))   # tensor hook: safe with in-place ReLU (DenseNet)
    for m in model.modules():
        if hasattr(m, "inplace"): m.inplace = False
    h1 = layer.register_forward_hook(fwd)
    model.zero_grad()
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)
        out = model(x); c = int(out.argmax(1)) if cls is None else cls
        out[0, c].backward()
    h1.remove()
    w = grads[0].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts[0]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min(); cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), c


def focus_features(cam, fov):
    """in_fov: fraction of heat inside the retina disc. conc: heat held by the hottest 10% pixels."""
    tot = cam.sum() + 1e-8
    in_fov = float((cam * fov).sum() / tot)
    k = max(1, int(0.1 * cam.size)); top = np.sort(cam.ravel())[-k:].sum()
    return in_fov, float(top / tot)


def overlay(rgb, cam, alpha=0.45):
    import cv2
    heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (rgb * (1 - alpha) + heat * alpha).astype(np.uint8)
