"""14 ta 720p kamera oqimini dekodlash narxi: CPU (libavcodec) va NVDEC (h264_cuvid / hevc_cuvid).

1) Test kliplari: retail CCTV videodan 1280x720, 10 fps, 60 s, H.264 va H.265 (~1 Mbit/s, GOP 20) yasaladi.
2) "max" rejim: 14 ta ffmpeg jarayoni parallel, iloji boricha tez dekodlaydi -> umumiy kadr/s (sig'im).
3) "realtime" rejim (-re): 14 oqim x 10 fps real vaqtda -> CPU % (psutil) va NVDEC yuklamasi (nvidia-smi).
Dekodlangan kadrlar -f null ga ketadi (Python'ga BGR nusxalash narxi bu yerga kirmaydi; u alohida cv2 testida).
4) cv2 (pip opencv, faqat CPU) bilan 14 ta thread parallel o'qish -> umumiy kadr/s (pipeline'dagi real yo'l).
"""
import argparse
import json
import re
import subprocess
import threading
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import psutil

FF = imageio_ffmpeg.get_ffmpeg_exe()


def make_clip(src, dst, codec):
    if dst.exists():
        return
    enc = ["-c:v", "libx264", "-preset", "medium"] if codec == "h264" else ["-c:v", "libx265", "-preset", "medium",
                                                                           "-x265-params", "log-level=error"]
    subprocess.run([FF, "-y", "-loglevel", "error", "-stream_loop", "-1", "-i", str(src), "-t", "60",
                    "-vf", "scale=1280:720,fps=10", *enc, "-b:v", "1M", "-g", "20", "-an", str(dst)], check=True)


def gpu_dec_sampler(stop, out):
    while not stop.is_set():
        try:
            s = subprocess.run(["nvidia-smi", "--query-gpu=utilization.decoder,utilization.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            d, g = [float(x) for x in s.strip().split(",")]
            out.append((d, g))
        except Exception:  # noqa
            pass
        time.sleep(0.5)


def run_ffmpeg_group(clip, n, hw, realtime, seconds):
    cmd = [FF, "-hide_banner", "-nostats", "-benchmark"]
    if realtime:
        cmd += ["-re"]
    if hw:
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    else:
        cmd += ["-threads", "1"]  # har oqimga 1 yadro: 14 oqim parallel bo'lgani uchun adolatli
    cmd += ["-stream_loop", "-1", "-i", str(clip), "-t", str(seconds), "-f", "null", "-"]
    psutil.cpu_percent(None)
    dec = []
    stop = threading.Event()
    th = threading.Thread(target=gpu_dec_sampler, args=(stop, dec), daemon=True)
    th.start()
    t0 = time.perf_counter()
    procs = [subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True) for _ in range(n)]
    cpu = []
    while any(p.poll() is None for p in procs):
        cpu.append(psutil.cpu_percent(0.5))
    wall = time.perf_counter() - t0
    stop.set()
    th.join()
    frames, errs = 0, []
    for p in procs:
        err = p.stderr.read()
        m = re.findall(r"frame=\s*(\d+)", err)
        if m:
            frames += int(m[-1])
        if p.returncode != 0:
            errs.append(err[-300:])
    return {"streams": n, "nvdec": hw, "realtime": realtime, "seconds_per_stream": seconds, "wall_s": round(wall, 2),
            "frames_total": frames, "aggregate_fps": round(frames / wall, 1),
            "cpu_percent_mean": round(sum(cpu) / len(cpu), 1) if cpu else None,
            "cpu_percent_max": max(cpu) if cpu else None,
            "nvdec_util_mean": round(sum(d for d, _ in dec) / len(dec), 1) if dec else None,
            "nvdec_util_max": max((d for d, _ in dec), default=None),
            "errors": errs[:2]}


def cv2_threads(clip, n, seconds):
    cnt = [0] * n
    stop = time.perf_counter() + seconds

    def work(i):
        cap = cv2.VideoCapture(str(clip))
        while time.perf_counter() < stop:
            ok, _ = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            cnt[i] += 1

    psutil.cpu_percent(None)
    ths = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    t0 = time.perf_counter()
    [t.start() for t in ths]
    cpu = []
    while any(t.is_alive() for t in ths):
        cpu.append(psutil.cpu_percent(0.5))
    wall = time.perf_counter() - t0
    return {"streams": n, "backend": "cv2 (pip opencv, CPU, BGR numpy chiqish)", "aggregate_fps": round(sum(cnt) / wall, 1),
            "cpu_percent_mean": round(sum(cpu) / len(cpu), 1) if cpu else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    wd = Path(a.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    clips = {"h264": wd / "cam720p10_h264.mp4", "hevc": wd / "cam720p10_hevc.mp4"}
    for c, p in clips.items():
        make_clip(a.src, p, c)
    res = {"ffmpeg": FF, "cpu_logical": psutil.cpu_count(), "clips": {k: str(v) for k, v in clips.items()}, "runs": []}
    for c, p in clips.items():
        for hw in (False, True):
            r = run_ffmpeg_group(p, 14, hw, realtime=False, seconds=60)
            r["codec"] = c
            res["runs"].append(r)
            print(json.dumps(r))
            r = run_ffmpeg_group(p, 14, hw, realtime=True, seconds=20)
            r["codec"] = c
            res["runs"].append(r)
            print(json.dumps(r))
        r = cv2_threads(p, 14, 15)
        r["codec"] = c
        res["runs"].append(r)
        print(json.dumps(r))
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
