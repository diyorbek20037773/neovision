"""Zonani mos yozuv kadridan boshqa videoga ko'chirish: ORB/SIFT nuqtalar + RANSAC gomografiya (kamera biroz siljigan/zoom bo'lsa).

Odamlar to'sib qo'ymasligi uchun mos yozuv kadrida va nishon kadrda odam qutilari maskalanadi (ixtiyoriy).
"""
import cv2, numpy as np


def first_frame(path, idx=0):
    cap = cv2.VideoCapture(path)
    if idx:
        cap.set(1, idx)
    ok, f = cap.read(); cap.release()
    return f


def align_poly(ref_img, tgt_img, poly_norm, min_inliers=25, method="orb"):
    """poly_norm (ref kadrga nisbatan, 0..1) -> tgt kadrga nisbatan 0..1. Muvaffaqiyatsiz bo'lsa (None, inliers)."""
    hr, wr = ref_img.shape[:2]; ht, wt = tgt_img.shape[:2]
    s = 640 / max(wt, ht)
    tg = cv2.cvtColor(cv2.resize(tgt_img, (round(wt * s), round(ht * s))), cv2.COLOR_BGR2GRAY)
    rs = 640 / max(wr, hr)
    rg = cv2.cvtColor(cv2.resize(ref_img, (round(wr * rs), round(hr * rs))), cv2.COLOR_BGR2GRAY)
    det = cv2.SIFT_create(4000) if method == "sift" else cv2.ORB_create(3000)
    k1, d1 = det.detectAndCompute(rg, None); k2, d2 = det.detectAndCompute(tg, None)
    if d1 is None or d2 is None:
        return None, 0
    m = cv2.BFMatcher(cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < max(min_inliers, 4):
        return None, len(good)
    p1 = np.float32([k1[g.queryIdx].pt for g in good]); p2 = np.float32([k2[g.trainIdx].pt for g in good])
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
    inl = int(mask.sum()) if mask is not None else 0
    if H is None or inl < min_inliers:
        return None, inl
    pts = np.float32([[x * rg.shape[1], y * rg.shape[0]] for x, y in poly_norm]).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    q[:, 0] /= tg.shape[1]; q[:, 1] /= tg.shape[0]
    return np.clip(q, 0, 1).tolist(), inl


D = "downloads/hf_tcc_shoplifting/Shoplifting - MNNIT"
REFS = [  # (mos yozuv video, kadr ichidagi tovar stoli zonasi — qo'lda chizilgan, normallashtirilgan)
    (f"{D}/Shoplifting/Shoplifting (13).mp4", [[0.49, 0.46], [0.80, 0.46], [0.82, 0.84], [0.49, 0.84]]),  # A asosiy
    (f"{D}/Shoplifting/Shoplifting (44).mp4", [[0.40, 0.50], [0.62, 0.50], [0.68, 0.93], [0.37, 0.93]]),  # B uzoq
    (f"{D}/Shoplifting/Shoplifting (89).mp4", [[0.42, 0.50], [0.60, 0.50], [0.66, 0.82], [0.40, 0.82]]),  # C oq stol
]


def best_zone(video, method="orb", min_inliers=20, _cache={}):
    """Eng ko'p inlier bergan mos yozuv bo'yicha zona: (poly, ref_index, inliers) yoki (None, -1, best)."""
    if not _cache:
        _cache.update({i: first_frame(p) for i, (p, _) in enumerate(REFS)})
    tgt = first_frame(video)
    best = (None, -1, 0)
    for i, (_, poly) in enumerate(REFS):
        q, n = align_poly(_cache[i], tgt, poly, min_inliers=1, method=method)
        if q is not None and n > best[2]:
            best = (q, i, n)
    return best if best[2] >= min_inliers else (None, -1, best[2])
