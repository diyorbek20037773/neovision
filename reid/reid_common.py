"""OSNet yuklash, xususiyat (embedding) chiqarish va ReID metrikalari (Market-1501 protokoli)."""
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from osnet_model import osnet_x0_25, osnet_x1_0

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_osnet(arch, weights, device="cuda"):
    fn = {"osnet_x1_0": osnet_x1_0, "osnet_x0_25": osnet_x0_25}[arch]
    model = fn(num_classes=751, pretrained=False)  # ImageNet yuklovchi (torch.load weights_only'siz) chaqirilmaydi
    ck = torch.load(weights, map_location="cpu", weights_only=True)  # xavfsiz yuklash
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd.items())
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval().to(device)
    return model, {"missing": list(missing), "unexpected": list(unexpected)}


@torch.inference_mode()
def extract(model, imgs_bgr, device="cuda", bs=128, fp16=True):
    """imgs_bgr: BGR uint8 numpy rasmlar ro'yxati -> (N, 512) float32 numpy (normallashtirilmagan)."""
    feats = []
    for i in range(0, len(imgs_bgr), bs):
        batch = []
        for im in imgs_bgr[i:i + bs]:
            t = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1])).permute(2, 0, 1).float() / 255.0
            batch.append(F.interpolate(t[None], size=(256, 128), mode="bilinear", align_corners=False)[0])
        x = ((torch.stack(batch) - MEAN) / STD).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            f = model(x)
        feats.append(f.float().cpu())
    return torch.cat(feats).numpy()


def euclid(q, g):
    q = torch.from_numpy(q)
    g = torch.from_numpy(g)
    return torch.cdist(q, g).numpy()


def cosine_sim(q, g):
    q = F.normalize(torch.from_numpy(q), dim=1)
    g = F.normalize(torch.from_numpy(g), dim=1)
    return (q @ g.T).numpy()


def eval_market(dist, q_pids, g_pids, q_cams, g_cams, max_rank=50):
    """torchreid eval_market1501 bilan bir xil mantiq: bir xil pid VA bir xil kamera galereyadan chiqariladi."""
    num_q, num_g = dist.shape
    idx = np.argsort(dist, axis=1)
    matches = (g_pids[idx] == q_pids[:, None]).astype(np.int32)
    all_cmc, all_ap = [], []
    for i in range(num_q):
        order = idx[i]
        remove = (g_pids[order] == q_pids[i]) & (g_cams[order] == q_cams[i])
        keep = ~remove
        raw = matches[i][keep]
        if not raw.any():
            continue
        cmc = raw.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])
        n_rel = raw.sum()
        tmp = raw.cumsum() / (np.arange(len(raw)) + 1.0)
        all_ap.append((tmp * raw).sum() / n_rel)
    cmc = np.asarray(all_cmc).astype(np.float32).sum(0) / len(all_cmc)
    return {"rank1": float(cmc[0]), "rank5": float(cmc[4]), "rank10": float(cmc[9]), "mAP": float(np.mean(all_ap)),
            "num_valid_queries": len(all_cmc)}
