"""OSNet ReID tezligi (GPU, FP16, 256x128): batch bo'yicha kesma/s va VRAM. Kirish tensori GPU'da tayyor."""
import json
import sys
import time
from pathlib import Path

import torch

from reid_common import load_osnet

W = {"osnet_x1_0": "../downloads/gdrive_osnet_zoo/osnet_x1_0_market_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip.pth",
     "osnet_x0_25": "../downloads/gdrive_osnet_zoo/osnet_x0_25_market_256x128_amsgrad_ep180_stp80_lr0.003_b128_fb10_softmax_labelsmooth_flip.pth"}
out = []
for arch, w in W.items():
    m, _ = load_osnet(arch, w)
    for bs in (1, 16, 64):
        x = torch.rand(bs, 3, 256, 128, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(20):
                m(x)
            torch.cuda.synchronize()
            t = time.perf_counter()
            n = 200 if bs == 1 else 50
            for _ in range(n):
                m(x)
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / n
        r = {"arch": arch, "batch": bs, "ms_per_batch": dt * 1e3, "crops_per_s": bs / dt,
             "max_mem_alloc_MB": torch.cuda.max_memory_allocated() / 2**20}
        print(r)
        out.append(r)
    del m
    torch.cuda.empty_cache()
Path(sys.argv[1]).write_text(json.dumps(out, indent=2))
