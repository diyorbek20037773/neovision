"""Havas PoC pipeline (1-bosqich prototipi, v2).

video -> YOLO-pose (17 nuqta, GPU FP16) -> BoT-SORT tracking -> zona qoidalari -> hodisalar -> track risk balli
Chiqish: annotatsiyali MP4, hodisalar jurnali (events.json + events.csv), track xulosasi (tracks_summary.json).

Bu PROTOTIP: qoidalar oddiy geometrik evristika, aniqlik da'vosi yo'q.

Hodisalar:
  SHELF_REACH               bilak javon poligonida >= reach_min_frames kadr, "cho'zilgan qo'l" pozasida
                            (bilak bel chizig'idan yuqori va yelkadan yetarli uzoq). Histerezis bilan.
  HAND_TO_BODY_AFTER_REACH  AYNAN o'sha bilak javondan chiqqach hand_to_body_window_s ichida ko'krak/bel/son
                            nuqtalariga yaqinlashdi (reach pozasi talabi tufayli javonda bilak tanadan uzoq bo'ladi).
  LONG_DWELL                oyoq nuqtasi browse/shelf zonasida >= dwell_threshold_s
  CHECKOUT_VISIT            oyoq nuqtasi kassa (xaridor tomoni) zonasida >= checkout_min_frames
  ENTERED_VIA_DOOR          track birinchi marta eshik zonasida paydo bo'ldi
  NEAR_EXIT_[WITHOUT|AFTER]_CHECKOUT  track (yoshi >= min_track_age) eshik zonasiga keldi
  LEFT_VIA_DOOR / TRACK_END track yo'qoldi (oxirgi joyi eshikda / boshqa joyda)
  STAFF_TAGGED              track vaqtining >50% xodim zonasida (kassir) -> risk hisoblanmaydi

Issiq zona rejimi (3-bosqich, 2026-12-12; Daniyor: Nutella/shokolad kirish yonidagi vitrinada, sariyog' xolodilnikda):
  Zona JSON'ida "hot": true bo'lgan shelf zonalari qimmat tovar joylari (vitrina, xolodilnik).
  HOT_ZONE_TAKE             SHELF_REACH issiq zonada (qo'shimcha vazn hot_shelf_reach)
  HAND_TO_BAG_AFTER_REACH   (--bag-model berilsa) bilak javondan chiqqach window ichida odamning sumkasi/ryukzagi
                            qutisiga kirdi (COCO 24 backpack, 26 handbag, 28 suitcase)
  HOT_CONCEAL_PREALERT      issiq zonadan olindi + yashirish belgisi (tanaga yoki sumkaga), hali eshikka yetmagan.
                            Bu "yumshoq" ogohlantirish: kassirga e'tibor, vitrina displeyi. Odamni to'xtatish uchun emas.
  HOT_TAKE_EXIT_NO_CHECKOUT issiq zonadan olib, kassaga kirmay eshikka keldi (B yo'lning bitta kameradagi shakli)
  params.alert_requires_hot_exit = true bo'lsa, RISK_ALERT faqat HOT_TAKE_EXIT_NO_CHECKOUT bo'lgan trackka chiqadi
  (A yo'l — yashirish — yolg'iz alert bermaydi, faqat ball qo'shadi).

Foydalanish:
  python havas_pipeline.py --video in.mp4 --config zones.json --out-dir ../outputs/run1
  python havas_pipeline.py --video in.mp4 --config zones_hot.json --bag-model yolo26n.pt --out-dir ../outputs/run2
"""
import argparse
import csv
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from common import is_bag, is_retail_item  # noqa: E402  (YOLOE lug'atidan sinf tanlash)

# COCO-17 keypoint indekslari
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 5, 6, 7, 8, 9, 10, 11, 12
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
ZONE_COLORS = {"shelf": (0, 200, 255), "checkout": (0, 255, 0), "exit": (0, 0, 255), "browse": (200, 200, 200),
               "staff": (255, 120, 0)}
HOT_COLOR = (255, 0, 255)
BAG_CLASSES = [24, 26, 28]  # COCO: backpack, handbag, suitcase


def point_in_poly(pt, poly):
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0


class TrackState:
    def __init__(self, tid, t):
        self.tid = tid
        self.first_t = t
        self.last_t = t
        self.frames = 0
        self.zone_frames = defaultdict(int)
        self.zone_enter_t = {}
        self.dwell_flagged = set()
        # bilak bo'yicha holat
        self.in_cnt = {L_WR: 0, R_WR: 0}      # ketma-ket javonda kadrlar
        self.out_cnt = {L_WR: 99, R_WR: 99}   # ketma-ket javondan tashqarida kadrlar
        self.reaching = {L_WR: None, R_WR: None}  # faol "reach" epizodi: javon nomi
        self.reach_end_t = {L_WR: None, R_WR: None}  # bilak javondan chiqqan vaqt
        self.body_frames = {L_WR: 0, R_WR: 0}
        self.bag_frames = {L_WR: 0, R_WR: 0}
        self.reach_begin_t = {L_WR: None, R_WR: None}  # bilak javonga kirgan vaqt
        self.bag_seen_t = []  # o'z sumkasi bilaksiz (qo'lda emas) ko'ringan vaqtlar — --bag-prior-frames uchun
        self.reach_count = 0
        self.last_h2b_t = -1e9
        self.h2b_count = 0
        self.visited_checkout = False
        self.checkout_frames = 0
        self.staff_frames = 0
        self.is_staff = False
        self.exit_flagged = False
        self.entered_at_door = False
        self.left_door_zone = False
        self.last_foot = None
        self.finalized = False
        self.r_reach = 0.0
        self.r_h2b = 0.0
        self.r_other = 0.0
        self.risk_reasons = []
        # issiq zona holati
        self.last_reach_zone = {L_WR: None, R_WR: None}  # bilak oxirgi marta qaysi javonga uzatilgan
        self.hot_reach_count = 0
        self.first_hot_take_t = None
        self.hot_zones = set()
        self.bag_count = 0
        self.hot_conceal = False
        self.hot_exit = False
        self.exit_t = None
        self.alerted = False
        self.alert_t = None
        self.prealert_t = None
        self.r_hot = 0.0
        self.r_bag = 0.0
        # qo'ldagi tovar (--item-class): oxirgi ko'rilgan vaqt, ketma-ket kadrlar, yashirilgandan keyingi tekshiruv
        self.item_seen_t = {L_WR: None, R_WR: None}
        self.item_frames = {L_WR: 0, R_WR: 0}
        self.item_pending_gone = {L_WR: None, R_WR: None}
        self.item_in_hand_count = 0
        self.item_concealed_count = 0
        self.item_gone_count = 0

    @property
    def risk(self):
        return 0.0 if self.is_staff else self.r_reach + self.r_h2b + self.r_bag + self.r_hot + self.r_other


def load_config(path, w, h):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    zones = []
    for z in cfg["zones"]:
        pts = np.array(z["polygon"], dtype=np.float32)
        if cfg.get("normalized", True):
            pts[:, 0] *= w
            pts[:, 1] *= h
        zones.append({"name": z["name"], "type": z["type"], "poly": pts.astype(np.int32),
                      "hot": bool(z.get("hot", False)), "group": z.get("group", "")})
    return cfg, zones


def wrist_in_own_bag(wrist, person_box, bags, pad=0.1):
    """Bilak shu odamga tegishli sumka qutisida bo'lsa True. Sumka 'tegishli' = markazi odam qutisi ichida."""
    px1, py1, px2, py2 = person_box
    for bx1, by1, bx2, by2 in bags:
        cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
        if not (px1 <= cx <= px2 and py1 <= cy <= py2):
            continue
        dx, dy = (bx2 - bx1) * pad, (by2 - by1) * pad
        if bx1 - dx <= wrist[0] <= bx2 + dx and by1 - dy <= wrist[1] <= by2 + dy:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="yolo26s-pose.pt")
    ap.add_argument("--tracker", default=str(Path(__file__).with_name("botsort_static.yaml")))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--target-fps", type=float, default=10.0, help="kamera substream'ni imitatsiya qilish")
    ap.add_argument("--max-seconds", type=float, default=0, help="0 = butun video")
    ap.add_argument("--no-video", action="store_true", help="annotatsiyali video yozmaslik (tezlik o'lchash)")
    ap.add_argument("--bag-model", default="", help="sumka/ryukzak detektori (masalan yolo26n.pt); bo'sh = o'chiq")
    ap.add_argument("--bag-conf", type=float, default=0.3)
    ap.add_argument("--bag-classes", default="24,26,28",
                    help="sumka sinflari id'lari: COCO uchun 24,26,28; o'z modelimiz (train/) uchun 0; "
                         "'auto' = model nomlaridan (YOLOE prompt-free lug'ati uchun)")
    ap.add_argument("--item-class", type=int, default=-1,
                    help="bag-model ichidagi 'qo'ldagi tovar' sinfi (train/ modeli: 1); -1 = o'chiq")
    ap.add_argument("--item-classes", default="",
                    help="qo'ldagi tovar sinflari: vergul bilan id'lar yoki 'auto' (YOLOE: shokolad, banka, shisha ...)")
    ap.add_argument("--item-conf", type=float, default=0.3)
    ap.add_argument("--bag-trigger", action="store_true",
                    help="bag-model faqat kerak bo'lganda: bilak javonda / javondan chiqqanidan keyingi oynada / "
                         "tovar yo'qolishi tekshirilayotganda (+ har --bag-every-s da bir marta). GPU tejaydi.")
    ap.add_argument("--bag-every-s", type=float, default=1.0)
    ap.add_argument("--bag-prior-frames", type=int, default=0,
                    help="HAND_TO_BAG uchun: qo'l javondan chiqishidan oldingi --bag-prior-s ichida sumka odamda kamida "
                         "(bilak javonga KIRISHIDAN oldin) shuncha kadr qo'lda emas holda ko'ringan bo'lsin (qo'ldagi paketli tovar 'sumka' bo'lmasin). 0 = o'chiq")
    ap.add_argument("--bag-prior-s", type=float, default=4.0)
    ap.add_argument("--dump-frames", default="",
                    help="har kadr: odam (id, quti, skelet), sumka va tovar qutilari -> jsonl (o'qitish uchun)")
    ap.add_argument("--h2b-zone-margin", type=float, default=0.0,
                    help="HAND_TO_BAG: bilak javon zonasidan kamida shu masofada bo'lsin (odam bo'yi ulushi). 0 = o'chiq")
    ap.add_argument("--item-max-frac", type=float, default=0.15,
                    help="tovar qutisi odam qutisining shu ulushidan katta bo'lsa — tovar emas")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(src_fps / a.target_fps))
    eff_fps = src_fps / step
    cfg, zones = load_config(a.config, W, H)
    P = cfg["params"]
    kp_conf = P.get("kp_conf", 0.4)
    reach_min_frames = P.get("reach_min_frames", 2)
    reach_reset_frames = P.get("reach_reset_frames", 4)
    reach_above_hip = P.get("reach_wrist_above_hip_ratio", 0.15)  # bilak bel chizig'idan torso*k yuqori
    reach_min_ext = P.get("reach_min_arm_extension", 0.5)  # bilak-yelka masofasi / torso
    h2b_window = P.get("hand_to_body_window_s", 3.0)
    h2b_ratio = P.get("hand_to_body_dist_ratio", 0.35)
    h2b_min_frames = P.get("hand_to_body_min_frames", 2)
    h2b_cooldown = P.get("hand_to_body_cooldown_s", 5.0)
    dwell_thr = P.get("dwell_threshold_s", 20.0)
    checkout_min_frames = P.get("checkout_min_frames", 5)
    min_age_exit = P.get("min_track_age_for_exit_s", 5.0)
    lost_timeout = P.get("track_lost_timeout_s", 3.0)
    staff_min_frames = P.get("staff_min_frames", 20)
    RW = P.get("risk_weights", {})
    w_reach, cap_reach = RW.get("shelf_reach", 0.25), RW.get("shelf_reach_cap", 1.0)
    w_h2b, cap_h2b = RW.get("hand_to_body_after_reach", 2.5), RW.get("hand_to_body_cap", 5.0)
    w_dwell = RW.get("long_dwell", 1.0)
    w_exit = RW.get("near_exit_without_checkout", 1.5)
    w_exit_conceal = RW.get("near_exit_without_checkout_after_conceal", 2.5)
    w_checkout = RW.get("checkout_visit", -2.0)
    w_hot, cap_hot = RW.get("hot_shelf_reach", 0.0), RW.get("hot_shelf_reach_cap", 1.0)
    w_bag, cap_bag = RW.get("hand_to_bag_after_reach", 0.0), RW.get("hand_to_bag_cap", 0.0)
    w_hot_exit = RW.get("hot_take_exit_without_checkout", 0.0)
    risk_alert = P.get("risk_alert_threshold", 5.0)
    alert_requires_hot_exit = P.get("alert_requires_hot_exit", False)
    item_conceal_window = P.get("item_conceal_window_s", 3.0)
    item_gone_after = P.get("item_gone_check_s", 1.0)

    def level_of(st):
        if st.is_staff:
            return "STAFF"
        if alert_requires_hot_exit:
            return "HIGH" if st.alerted else ("MED" if st.risk >= risk_alert / 2 else "LOW")
        return "HIGH" if st.risk >= risk_alert else ("MED" if st.risk >= risk_alert / 2 else "LOW")

    model = YOLO(a.model, task="pose")
    bag_model = YOLO(a.bag_model, task="detect") if a.bag_model else None
    bag_cls, item_cls = [], []
    if bag_model is not None:
        names = bag_model.names
        bag_cls = ([i for i, n in names.items() if is_bag(n)] if a.bag_classes == "auto"
                   else [int(c) for c in a.bag_classes.split(",") if c != ""])
        if a.item_classes == "auto":
            item_cls = [i for i, n in names.items() if is_retail_item(n)]
        elif a.item_classes:
            item_cls = [int(c) for c in a.item_classes.split(",")]
        elif a.item_class >= 0:
            item_cls = [a.item_class]
        print(f"bag-model: {len(bag_cls)} sumka sinfi, {len(item_cls)} tovar sinfi", flush=True)
    bag_set, item_set = set(bag_cls), set(item_cls)
    bag_ms = []
    prealerts = []
    tmp_mp4 = out_dir / "annotated_raw.mp4"
    writer = None if a.no_video else cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), eff_fps, (W, H))

    tracks = {}
    last_bag_t, bag_runs = -1e9, 0
    events = []
    event_banner = []
    fidx = -1
    proc = 0
    t_start = time.perf_counter()
    infer_ms = []
    alerts = []

    def emit(t, st, etype, detail=""):
        ev = {"t_sec": round(t, 2), "frame": fidx, "track_id": st.tid, "event": etype, "detail": detail,
              "risk_after": round(st.risk, 2)}
        events.append(ev)
        event_banner.append((t + 3.0, f"{t:6.1f}s  ID{st.tid} {etype} {detail}"))

    def maybe_alert(t, st):
        if alert_requires_hot_exit and not st.hot_exit:
            return
        if not st.is_staff and st.risk >= risk_alert and not st.alerted:
            st.alerted = True
            st.alert_t = t
            alerts.append({"t_sec": round(t, 2), "track_id": st.tid, "risk": round(st.risk, 2),
                           "reasons": list(st.risk_reasons),
                           "hot_take_to_alert_s": round(t - st.first_hot_take_t, 2)
                           if st.first_hot_take_t is not None else None})
            emit(t, st, "RISK_ALERT", f"risk={st.risk:.1f}")

    def on_conceal(t, st, wr):
        """Yashirish belgisi (tanaga yoki sumkaga). Issiq zonadan olingan bo'lsa -> yumshoq pre-alert."""
        it = st.item_seen_t[wr]
        if not st.is_staff and it is not None and t - it <= item_conceal_window:
            # tovar shu qo'lda ko'rilgan edi -> qo'l tanaga/sumkaga bordi: "tovar yashirildi" (soya rejim, risk qo'shmaydi)
            st.item_concealed_count += 1
            st.item_pending_gone[wr] = t
            emit(t, st, "ITEM_CONCEALED", f'{"L" if wr == L_WR else "R"} tovar {t - it:.1f}s oldin qo\'lda edi')
        if st.is_staff or st.hot_conceal or st.exit_flagged:
            return
        rz = st.last_reach_zone[wr]
        if rz is not None and rz in hot_names:
            st.hot_conceal = True
            st.prealert_t = t
            prealerts.append({"t_sec": round(t, 2), "track_id": st.tid, "zone": rz,
                              "hot_take_to_prealert_s": round(t - st.first_hot_take_t, 2)
                              if st.first_hot_take_t is not None else None})
            emit(t, st, "HOT_CONCEAL_PREALERT", rz)

    hot_names = {z["name"] for z in zones if z["hot"]}

    def finalize(st, t_last, why):
        st.finalized = True
        in_exit = st.last_foot is not None and any(
            z["type"] == "exit" and point_in_poly(st.last_foot, z["poly"]) for z in zones)
        if in_exit and not (st.entered_at_door and not st.left_door_zone):
            emit(t_last, st, "LEFT_VIA_DOOR", "checkout_visited" if st.visited_checkout else "NO_checkout_visit")
        else:
            emit(t_last, st, "TRACK_END", why)

    dump_f = None
    if a.dump_frames:
        dump_f = open(a.dump_frames, "w", encoding="utf-8")
        dump_f.write(json.dumps({"header": True, "W": W, "H": H, "fps": src_fps,
                                 "zones": [{"name": z["name"], "type": z["type"], "poly": z["poly"].tolist()} for z in zones],
                                 "bag_cls": sorted(int(c) for c in bag_set), "item_cls": sorted(int(c) for c in item_set)}) + "\n")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fidx += 1
        if fidx % step:
            continue
        t = fidx / src_fps
        if a.max_seconds and t > a.max_seconds:
            break
        proc += 1
        r = model.track(frame, persist=True, tracker=a.tracker, imgsz=a.imgsz, quantize=16, device=0,
                        verbose=False, classes=[0])[0]
        infer_ms.append(sum(r.speed.values()))
        bags, items = [], []
        dump_bi = []
        run_bag = bag_model is not None
        if run_bag and a.bag_trigger:
            busy = any(not st.is_staff and (st.in_cnt[w] > 0 or st.reaching[w] is not None
                                            or (st.reach_end_t[w] is not None and t - st.reach_end_t[w] <= h2b_window)
                                            or st.item_pending_gone[w] is not None)
                       for st in tracks.values() if not st.finalized and t - st.last_t <= 1.0 for w in (L_WR, R_WR))
            run_bag = busy or (t - last_bag_t >= a.bag_every_s)
        if run_bag:
            last_bag_t = t
            bag_runs += 1
            rb = bag_model.predict(frame, imgsz=a.imgsz, quantize=16, device=0, verbose=False,
                                   classes=bag_cls + item_cls,
                                   conf=min(a.bag_conf, a.item_conf) if item_cls else a.bag_conf)[0]
            bag_ms.append(sum(rb.speed.values()))
            if rb.boxes is not None:
                for bb, cc, ss in zip(rb.boxes.xyxy.cpu().numpy().tolist(), rb.boxes.cls.cpu().numpy().astype(int),
                                      rb.boxes.conf.cpu().numpy()):
                    if dump_f is not None and ss >= min(a.bag_conf, a.item_conf):
                        dump_bi.append([round(x, 1) for x in bb] + [int(cc), round(float(ss), 3)])
                    if cc in bag_set and ss >= a.bag_conf:
                        bags.append(bb)
                    elif cc in item_set and ss >= a.item_conf:
                        items.append(bb)
        draw = writer is not None
        if draw:
            vis = frame.copy()
            overlay = vis.copy()
            for z in zones:
                zc = HOT_COLOR if z["hot"] else ZONE_COLORS.get(z["type"], (200, 200, 200))
                cv2.fillPoly(overlay, [z["poly"]], zc)
            vis = cv2.addWeighted(overlay, 0.15, vis, 0.85, 0)
            for z in zones:
                c = HOT_COLOR if z["hot"] else ZONE_COLORS.get(z["type"], (200, 200, 200))
                cv2.polylines(vis, [z["poly"]], True, c, 3 if z["hot"] else 2)
                x0, y0 = z["poly"][0]
                tag = f'HOT:{z["name"]}' if z["hot"] else f'{z["type"]}:{z["name"]}'
                cv2.putText(vis, tag, (int(x0) + 4, int(y0) + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
            for bx1, by1, bx2, by2 in bags:
                cv2.rectangle(vis, (int(bx1), int(by1)), (int(bx2), int(by2)), (0, 255, 255), 1)
                cv2.putText(vis, "bag", (int(bx1), int(by1) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            for bx1, by1, bx2, by2 in items:
                cv2.rectangle(vis, (int(bx1), int(by1)), (int(bx2), int(by2)), (212, 230, 42), 1)
                cv2.putText(vis, "item", (int(bx1), int(by1) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (212, 230, 42), 1)

        if dump_f is not None:
            dp = []
            if r.boxes.id is not None and r.keypoints is not None:
                _kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
                for _i, (_tid, _b, _k) in enumerate(zip(r.boxes.id.int().cpu().tolist(), r.boxes.xyxy.cpu().numpy(),
                                                        r.keypoints.xy.cpu().numpy())):
                    dp.append({"id": _tid, "box": [round(float(x), 1) for x in _b],
                               "kp": [[round(float(x), 1), round(float(y), 1),
                                       round(float(_kc[_i][j]) if _kc is not None else 1.0, 3)]
                                      for j, (x, y) in enumerate(_k)]})
            dump_f.write(json.dumps({"t": round(t, 3), "bag_run": bool(run_bag), "p": dp, "o": dump_bi}) + "\n")
        if r.boxes.id is not None and r.keypoints is not None:
            ids = r.boxes.id.int().cpu().tolist()
            boxes = r.boxes.xyxy.cpu().numpy()
            kxy = r.keypoints.xy.cpu().numpy()
            kcf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kxy.shape[:2])
            for tid, box, kp, kc in zip(ids, boxes, kxy, kcf):
                st = tracks.get(tid)
                if st is None:
                    st = tracks[tid] = TrackState(tid, t)
                st.last_t = t
                st.frames += 1
                foot = ((box[0] + box[2]) / 2, box[3])

                # ---------- oyoq nuqtasi bo'yicha zonalar
                in_exit_now = False
                for z in zones:
                    if not point_in_poly(foot, z["poly"]):
                        st.zone_enter_t.pop(z["name"], None)
                        continue
                    st.zone_frames[z["name"]] += 1
                    st.zone_enter_t.setdefault(z["name"], t)
                    zt = z["type"]
                    if zt == "staff":
                        st.staff_frames += 1
                        if not st.is_staff and st.frames >= staff_min_frames and st.staff_frames / st.frames > 0.5:
                            st.is_staff = True
                            emit(t, st, "STAFF_TAGGED", z["name"])
                    elif zt == "checkout":
                        st.checkout_frames += 1
                        if not st.visited_checkout and st.checkout_frames >= checkout_min_frames:
                            st.visited_checkout = True
                            st.r_other += w_checkout
                            st.risk_reasons.append(f"checkout_visit({w_checkout:+})")
                            emit(t, st, "CHECKOUT_VISIT", z["name"])
                    elif zt == "exit":
                        in_exit_now = True
                        if st.frames == 1:
                            st.entered_at_door = True
                            emit(t, st, "ENTERED_VIA_DOOR", z["name"])
                        elif not st.exit_flagged and (t - st.first_t) >= min_age_exit and \
                                (not st.entered_at_door or st.left_door_zone):
                            st.exit_flagged = True
                            st.exit_t = t
                            if st.visited_checkout:
                                emit(t, st, "NEAR_EXIT_AFTER_CHECKOUT", z["name"])
                            else:
                                concealed = (st.h2b_count + st.bag_count) > 0
                                add = w_exit + (w_exit_conceal if concealed else 0.0)
                                st.r_other += add
                                st.risk_reasons.append(f"near_exit_without_checkout(+{add})")
                                emit(t, st, "NEAR_EXIT_WITHOUT_CHECKOUT", z["name"])
                                if st.hot_reach_count > 0 and not st.is_staff:
                                    st.hot_exit = True
                                    st.r_other += w_hot_exit
                                    st.risk_reasons.append(f"hot_take_exit_without_checkout(+{w_hot_exit})")
                                    emit(t, st, "HOT_TAKE_EXIT_NO_CHECKOUT",
                                         f"{','.join(sorted(st.hot_zones))} take->exit "
                                         f"{t - st.first_hot_take_t:.1f}s")
                                maybe_alert(t, st)
                    if zt in ("browse", "shelf") and z["name"] not in st.dwell_flagged:
                        dwell = t - st.zone_enter_t[z["name"]]
                        if dwell >= dwell_thr:
                            st.dwell_flagged.add(z["name"])
                            st.r_other += w_dwell
                            st.risk_reasons.append(f"long_dwell(+{w_dwell})")
                            emit(t, st, "LONG_DWELL", f'{z["name"]} {dwell:.0f}s')
                if st.entered_at_door and not in_exit_now:
                    st.left_door_zone = True
                st.last_foot = foot

                # ---------- tana geometriyasi
                torso_ok = all(kc[i] >= kp_conf for i in (L_SH, R_SH, L_HIP, R_HIP))
                if torso_ok:
                    sh_mid = (kp[L_SH] + kp[R_SH]) / 2
                    hip_mid = (kp[L_HIP] + kp[R_HIP]) / 2
                    torso_len = float(np.linalg.norm(sh_mid - hip_mid)) + 1e-6
                else:
                    sh_mid = hip_mid = None
                    torso_len = float(box[3] - box[1]) * 0.3 + 1e-6

                # ---------- javonga qo'l (histerezis + "cho'zilgan qo'l" pozasi)
                for wr in (L_WR, R_WR):
                    shelf_now = None
                    if kc[wr] >= kp_conf:
                        pose_ok = True
                        if torso_ok:
                            sh = kp[L_SH] if wr == L_WR else kp[R_SH]
                            above_hip = kp[wr][1] < hip_mid[1] - reach_above_hip * torso_len
                            ext = float(np.linalg.norm(kp[wr] - sh)) / torso_len
                            pose_ok = above_hip and ext >= reach_min_ext
                        if pose_ok or st.reaching[wr]:
                            for z in zones:
                                if z["type"] == "shelf" and point_in_poly(kp[wr], z["poly"]):
                                    shelf_now = z["name"]
                                    break
                    if shelf_now:
                        st.in_cnt[wr] += 1
                        st.out_cnt[wr] = 0
                        if st.reaching[wr] is None and st.in_cnt[wr] >= reach_min_frames:
                            st.reaching[wr] = shelf_now
                            st.reach_begin_t[wr] = t
                            st.last_reach_zone[wr] = shelf_now
                            st.reach_count += 1
                            if not st.is_staff and st.r_reach < cap_reach:
                                st.r_reach = min(cap_reach, st.r_reach + w_reach)
                                st.risk_reasons.append(f"shelf_reach(+{w_reach})")
                            emit(t, st, "SHELF_REACH", f'{shelf_now} {"L" if wr == L_WR else "R"}')
                            if shelf_now in hot_names and not st.is_staff:
                                st.hot_reach_count += 1
                                st.hot_zones.add(shelf_now)
                                if st.first_hot_take_t is None:
                                    st.first_hot_take_t = t
                                if st.r_hot < cap_hot:
                                    st.r_hot = min(cap_hot, st.r_hot + w_hot)
                                    st.risk_reasons.append(f"hot_shelf_reach(+{w_hot})")
                                emit(t, st, "HOT_ZONE_TAKE", f'{shelf_now} {"L" if wr == L_WR else "R"}')
                            maybe_alert(t, st)
                    else:
                        st.in_cnt[wr] = 0
                        st.out_cnt[wr] += 1
                        if st.reaching[wr] is not None and st.out_cnt[wr] == 1:
                            st.reach_end_t[wr] = t  # bilak javondan chiqdi: "qo'l tanaga" oynasi boshlanadi
                        if st.out_cnt[wr] >= reach_reset_frames:
                            st.reaching[wr] = None

                # ---------- qo'ldagi tovar: bilak yonida "held_item" bormi
                if item_cls and not st.is_staff:
                    rr = 0.08 * (box[3] - box[1])
                    pa = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
                    my_items = [ib for ib in items if (ib[2] - ib[0]) * (ib[3] - ib[1]) < a.item_max_frac * pa]
                    for wr in (L_WR, R_WR):
                        if kc[wr] < kp_conf:
                            continue
                        wx, wy = kp[wr]
                        near = any(ib[0] - rr <= wx <= ib[2] + rr and ib[1] - rr <= wy <= ib[3] + rr for ib in my_items)
                        if near:
                            st.item_frames[wr] += 1
                            if st.item_frames[wr] >= 2:
                                st.item_seen_t[wr] = t
                                if st.item_frames[wr] == 2:
                                    st.item_in_hand_count += 1
                                    emit(t, st, "ITEM_IN_HAND", "L" if wr == L_WR else "R")
                        else:
                            st.item_frames[wr] = 0
                        pg = st.item_pending_gone[wr]
                        if pg is not None and t - pg >= item_gone_after:
                            st.item_pending_gone[wr] = None
                            if st.item_seen_t[wr] is None or st.item_seen_t[wr] <= pg:
                                st.item_gone_count += 1
                                emit(t, st, "ITEM_GONE_AFTER_CONCEAL", "L" if wr == L_WR else "R")

                # ---------- sumka odamda (qo'lda emas) ko'rinyaptimi: --bag-prior-frames uchun tarix
                if a.bag_prior_frames and bags and not st.is_staff:
                    wl = [kp[w] for w in (L_WR, R_WR) if kc[w] >= kp_conf]
                    for bx1, by1, bx2, by2 in bags:
                        cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
                        if not (box[0] <= cx <= box[2] and box[1] <= cy <= box[3]):
                            continue
                        px, py = 0.25 * (bx2 - bx1), 0.25 * (by2 - by1)  # qo'ldagi narsa sumka emas
                        if any(bx1 - px <= wx <= bx2 + px and by1 - py <= wy <= by2 + py for wx, wy in wl):
                            continue
                        if any(z["type"] == "shelf" and point_in_poly((cx, cy), z["poly"]) for z in zones):
                            continue
                        st.bag_seen_t.append(t)
                        break
                    st.bag_seen_t = [x for x in st.bag_seen_t if t - x <= a.bag_prior_s + h2b_window + 10.0]

                # ---------- qo'l sumkaga: o'sha bilak, javondan chiqqanidan keyin window ichida, o'z sumkasi qutisida
                if bags and not st.is_staff:
                    for wr in (L_WR, R_WR):
                        rt = st.reach_end_t[wr]
                        if rt is None or (t - rt) > h2b_window or kc[wr] < kp_conf or st.in_cnt[wr] > 0:
                            st.bag_frames[wr] = 0
                            continue
                        rb0 = st.reach_begin_t[wr] if st.reach_begin_t[wr] is not None else rt
                        n_prior = sum(rb0 - a.bag_prior_s <= x <= rb0 for x in st.bag_seen_t)
                        if a.bag_prior_frames and n_prior < a.bag_prior_frames:
                            st.bag_frames[wr] = 0
                            continue
                        far = True
                        if a.h2b_zone_margin > 0:
                            mpx = a.h2b_zone_margin * (box[3] - box[1])
                            wpt = (float(kp[wr][0]), float(kp[wr][1]))
                            far = all(cv2.pointPolygonTest(z["poly"], wpt, True) < -mpx
                                      for z in zones if z["type"] == "shelf")
                        if far and wrist_in_own_bag(kp[wr], box, bags):
                            st.bag_frames[wr] += 1
                            if st.bag_frames[wr] >= h2b_min_frames and t - st.last_h2b_t >= h2b_cooldown:
                                st.last_h2b_t = t
                                st.bag_count += 1
                                st.reach_end_t[wr] = None
                                if st.r_bag < cap_bag:
                                    st.r_bag = min(cap_bag, st.r_bag + w_bag)
                                    st.risk_reasons.append(f"hand_to_bag_after_reach(+{w_bag})")
                                emit(t, st, "HAND_TO_BAG_AFTER_REACH",
                                     f'{"L" if wr == L_WR else "R"} {t - rt:.1f}s ({st.last_reach_zone[wr]})'
                                     + (f' prior={n_prior} reach_begin={rb0:.1f}' if a.bag_prior_frames else ''))
                                on_conceal(t, st, wr)
                                maybe_alert(t, st)
                        else:
                            st.bag_frames[wr] = 0

                # ---------- qo'l tanaga: o'sha bilak, javondan chiqqanidan keyin window ichida
                if torso_ok and not st.is_staff:
                    chest = sh_mid * 0.6 + hip_mid * 0.4
                    targets = {"chest": chest, "waist": (sh_mid + hip_mid) / 2,
                               "L_hip": kp[L_HIP], "R_hip": kp[R_HIP]}
                    for wr in (L_WR, R_WR):
                        rt = st.reach_end_t[wr]
                        if rt is None or (t - rt) > h2b_window or kc[wr] < kp_conf or st.in_cnt[wr] > 0:
                            st.body_frames[wr] = 0
                            continue
                        dists = {k: float(np.linalg.norm(kp[wr] - v)) / torso_len for k, v in targets.items()}
                        tgt, d = min(dists.items(), key=lambda kv: kv[1])
                        if d <= h2b_ratio:
                            st.body_frames[wr] += 1
                            if st.body_frames[wr] >= h2b_min_frames and t - st.last_h2b_t >= h2b_cooldown:
                                st.last_h2b_t = t
                                st.h2b_count += 1
                                st.reach_end_t[wr] = None  # bitta reach -> ko'pi bilan bitta h2b
                                if st.r_h2b < cap_h2b:
                                    st.r_h2b = min(cap_h2b, st.r_h2b + w_h2b)
                                    st.risk_reasons.append(f"hand_to_body_after_reach(+{w_h2b})")
                                emit(t, st, "HAND_TO_BODY_AFTER_REACH",
                                     f'{"L" if wr == L_WR else "R"}->{tgt} d={d:.2f}xtorso {t - rt:.1f}s')
                                on_conceal(t, st, wr)
                                maybe_alert(t, st)
                        else:
                            st.body_frames[wr] = 0
                maybe_alert(t, st)

                if draw:
                    level = level_of(st)
                    col = {"HIGH": (0, 0, 255), "MED": (0, 165, 255), "LOW": (0, 220, 0),
                           "STAFF": (255, 120, 0)}[level]
                    x1, y1, x2, y2 = box.astype(int)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                    label = f"ID{tid} {level} r={st.risk:.1f}"
                    cv2.rectangle(vis, (x1, y1 - 18), (x1 + 8 * len(label), y1), col, -1)
                    cv2.putText(vis, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                                cv2.LINE_AA)
                    for i, j in SKELETON:
                        if kc[i] >= kp_conf and kc[j] >= kp_conf:
                            cv2.line(vis, tuple(kp[i].astype(int)), tuple(kp[j].astype(int)), (255, 255, 0), 2)
                    for i in range(17):
                        if kc[i] >= kp_conf:
                            hot = i in (L_WR, R_WR)
                            cc = (0, 0, 255) if (hot and st.reaching[i]) else ((255, 0, 255) if hot else (255, 255, 255))
                            cv2.circle(vis, tuple(kp[i].astype(int)), 6 if hot else 3, cc, -1)
                    cv2.circle(vis, (int(foot[0]), int(foot[1])), 4, (0, 255, 255), -1)

        for st in tracks.values():
            if not st.finalized and t - st.last_t > lost_timeout:
                finalize(st, st.last_t, "lost")

        if draw:
            event_banner[:] = [(e, s) for e, s in event_banner if e > t]
            y = H - 10
            for _, s in reversed(event_banner[-6:]):
                cv2.putText(vis, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                y -= 22
            cv2.putText(vis, f"t={t:6.1f}s frame={fidx} IDs={len(tracks)}  HAVAS PoC prototip (aniqlik da'vosi yo'q)",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, f"t={t:6.1f}s frame={fidx} IDs={len(tracks)}  HAVAS PoC prototip (aniqlik da'vosi yo'q)",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(vis)

    for st in tracks.values():
        if not st.finalized:
            finalize(st, st.last_t, "video_end")
    cap.release()
    if dump_f is not None:
        dump_f.close()
    wall = time.perf_counter() - t_start

    final_mp4 = None
    if writer is not None:
        writer.release()
        final_mp4 = out_dir / "annotated.mp4"
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
            subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(tmp_mp4), "-c:v", "libx264", "-pix_fmt",
                            "yuv420p", "-crf", "23", str(final_mp4)], check=True)
            tmp_mp4.unlink()
        except Exception as e:  # noqa
            print(f"H.264 konvertatsiya bo'lmadi ({e!r}); mp4v fayl qoldi: {tmp_mp4}")
            final_mp4 = tmp_mp4

    (out_dir / "events.json").write_text(json.dumps(events, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / "events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t_sec", "frame", "track_id", "event", "detail", "risk_after"])
        w.writeheader()
        w.writerows(events)
    summary = []
    for st in sorted(tracks.values(), key=lambda s: -s.risk):
        summary.append({
            "track_id": st.tid, "first_t": round(st.first_t, 2), "last_t": round(st.last_t, 2),
            "duration_s": round(st.last_t - st.first_t, 2), "frames": st.frames, "is_staff": st.is_staff,
            "shelf_reaches": st.reach_count, "hand_to_body_after_reach": st.h2b_count,
            "visited_checkout": st.visited_checkout, "near_exit": st.exit_flagged,
            "zone_seconds": {k: round(v / eff_fps, 1) for k, v in st.zone_frames.items()},
            "risk": round(st.risk, 2), "level": level_of(st), "reasons": st.risk_reasons,
            "hot_takes": st.hot_reach_count, "hot_zones": sorted(st.hot_zones),
            "hand_to_bag_after_reach": st.bag_count,
            "item_in_hand": st.item_in_hand_count, "item_concealed": st.item_concealed_count,
            "item_gone_after_conceal": st.item_gone_count,
            "first_hot_take_t": round(st.first_hot_take_t, 2) if st.first_hot_take_t is not None else None,
            "prealert_t": round(st.prealert_t, 2) if st.prealert_t is not None else None,
            "exit_t": round(st.exit_t, 2) if st.exit_t is not None else None,
            "hot_take_to_exit_s": round(st.exit_t - st.first_hot_take_t, 2)
            if (st.exit_t is not None and st.first_hot_take_t is not None and st.exit_t >= st.first_hot_take_t)
            else None,
            "hot_take_exit_no_checkout": st.hot_exit,
            "alert_t": round(st.alert_t, 2) if st.alert_t is not None else None,
        })
    durs = [s["duration_s"] for s in summary]
    run = {
        "video": a.video, "model": a.model, "tracker": a.tracker, "imgsz": a.imgsz,
        "src_fps": src_fps, "processed_fps": eff_fps, "resolution": [W, H],
        "frames_processed": proc, "wall_s": round(wall, 2),
        "pipeline_fps_end_to_end": round(proc / wall, 2),
        "annotated_video_written": writer is not None,
        "median_ultralytics_ms_per_frame": round(float(np.median(infer_ms)), 2) if infer_ms else None,
        "track_ids_total": len(tracks), "track_ids_longer_than_5s": sum(d > 5 for d in durs),
        "track_ids_longer_than_20s": sum(d > 20 for d in durs),
        "events": len(events),
        "event_counts": {k: sum(1 for e in events if e["event"] == k) for k in sorted({e["event"] for e in events})},
        "risk_levels": {lv: sum(1 for s in summary if s["level"] == lv) for lv in ("HIGH", "MED", "LOW", "STAFF")},
        "alerts": alerts,
        "prealerts": prealerts,
        "hot_zones": sorted(hot_names),
        "alert_requires_hot_exit": alert_requires_hot_exit,
        "bag_model": a.bag_model or None,
        "item_classes": len(item_cls),
        "median_bag_ms_per_frame": round(float(np.median(bag_ms)), 2) if bag_ms else None,
        "bag_model_runs": bag_runs, "bag_model_run_frac": round(bag_runs / max(1, proc), 3),
        "mean_bag_ms_per_processed_frame": round(float(np.sum(bag_ms)) / max(1, proc), 2) if bag_ms else None,
        "annotated_video": str(final_mp4) if final_mp4 else None,
    }
    (out_dir / "tracks_summary.json").write_text(json.dumps({"run": run, "tracks": summary}, indent=2,
                                                            ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in run.items() if k not in ("alerts", "prealerts")}, indent=2))
    print(f"alerts: {len(alerts)}  prealerts: {len(prealerts)}")


if __name__ == "__main__":
    main()
