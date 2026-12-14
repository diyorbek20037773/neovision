"""Ochiq to'plam (open-set) chegara tahlili: haqiqiy do'konda query odam galereyada (boshqa kamerada) bo'lmasligi mumkin.

Market-1501 (yoki boshqa) saqlangan xususiyatlari (.npz) ustida: identifikatsiyalarning `--absent` ulushi uchun
galereyadagi barcha mos rasmlar olib tashlanadi. Shu querylar uchun har qanday qabul = noto'g'ri bog'lash.
Natija: chegara -> coverage (to'g'ri bog'langan / bog'lanishi mumkin bo'lgan querylar), noto'g'ri bog'lash
ulushi (noto'g'ri qabullar / barcha qabullar). 5 xil tasodifiy bo'linish o'rtachasi.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--absent", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.npz)
    qf, gf = F.normalize(torch.from_numpy(d["qf"]), dim=1), F.normalize(torch.from_numpy(d["gf"]), dim=1)
    sim = (qf @ gf.T).numpy()
    qp, gp, qc, gc = d["qp"], d["gp"], d["qc"], d["gc"]
    base_mask = (gc[None, :] == qc[:, None]) | (gp[None, :] <= 0)
    th = np.round(np.arange(0.5, 0.96, 0.025), 3)
    runs = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        ids = np.unique(qp)
        absent = set(rng.choice(ids, int(len(ids) * a.absent), replace=False).tolist())
        mask = base_mask | np.isin(gp, list(absent))[None, :]
        s = np.where(mask, -np.inf, sim)
        top = s.argmax(1)
        ts = s[np.arange(len(top)), top]
        present = ~np.isin(qp, list(absent))
        correct = present & (gp[top] == qp)
        rows = []
        for t in th:
            acc = ts >= t
            k = int(acc.sum())
            rows.append({"threshold": float(t),
                         "coverage_of_present": float((acc & correct).sum() / present.sum()),
                         "wrong_link_rate": float((acc & ~correct).sum() / k) if k else None,
                         "absent_query_false_accept_rate": float((acc & ~present).sum() / (~present).sum())})
        runs.append(rows)
    avg = []
    for i, t in enumerate(th):
        vals = [r[i] for r in runs]
        avg.append({"threshold": float(t),
                    "coverage_of_present": float(np.mean([v["coverage_of_present"] for v in vals])),
                    "wrong_link_rate": float(np.mean([v["wrong_link_rate"] for v in vals if v["wrong_link_rate"] is not None])) if any(v["wrong_link_rate"] is not None for v in vals) else None,
                    "absent_query_false_accept_rate": float(np.mean([v["absent_query_false_accept_rate"] for v in vals]))})
    for r in avg:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    Path(a.out).write_text(json.dumps({"npz": a.npz, "absent_fraction": a.absent, "seeds": 5, "table": avg}, indent=2))


if __name__ == "__main__":
    main()
