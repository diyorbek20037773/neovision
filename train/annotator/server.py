"""Neo Vision annotator — avtomatik belgilarni ko'rib tuzatish uchun lokal veb-vosita (faqat stdlib).

Ishga tushirish:
  python train/annotator/server.py --data data/neo_v1 --port 8765
  brauzer: http://127.0.0.1:8765

Fayllar: <data>/images/<src>/*.jpg, <data>/labels/<src>/*.txt (YOLO), <data>/meta/<src>/*.json,
holat: <data>/review.json  {"<src>/<name>": "ok" | "skip"}
Faqat 127.0.0.1 da tinglaydi (filial videosi tashqariga chiqmaydi).
"""
import argparse, json, mimetypes, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse, parse_qs

HERE = Path(__file__).parent
LOCK = threading.Lock()


def make_handler(data: Path):
    review_path = data / "review.json"

    def load_review():
        return json.loads(review_path.read_text()) if review_path.exists() else {}

    def safe(rel: str) -> Path:
        p = (data / rel).resolve()
        if data.resolve() not in p.parents:
            raise ValueError("bad path")
        return p

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html"):
                    return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
                if u.path == "/api/list":
                    rev = load_review()
                    items = []
                    for img in sorted((data / "images").glob("*/*.jpg")):
                        key = f"{img.parent.name}/{img.stem}"
                        lab = data / "labels" / img.parent.name / f"{img.stem}.txt"
                        n = len(lab.read_text().split("\n")) - 1 if lab.exists() else 0
                        items.append(dict(key=key, status=rev.get(key, "pseudo"), n=n))
                    src = q.get("src", [""])[0]
                    if src:
                        items = [i for i in items if i["key"].startswith(src + "/")]
                    return self._send(200, items)
                if u.path.startswith("/img/"):
                    p = safe("images/" + unquote(u.path[5:]) + ".jpg")
                    return self._send(200, p.read_bytes(), "image/jpeg")
                if u.path.startswith("/api/item/"):
                    key = unquote(u.path[10:])
                    src, name = key.split("/", 1)
                    lab = safe(f"labels/{src}/{name}.txt")
                    meta = safe(f"meta/{src}/{name}.json")
                    boxes = []
                    if lab.exists():
                        for line in lab.read_text().splitlines():
                            if line.strip():
                                c, x, y, w, h = line.split()
                                boxes.append(dict(cls=int(c), x=float(x), y=float(y), w=float(w), h=float(h)))
                    m = json.loads(meta.read_text()) if meta.exists() else {}
                    return self._send(200, dict(key=key, boxes=boxes, meta=m, status=load_review().get(key, "pseudo")))
                return self._send(404, {"error": "not found"})
            except Exception as e:  # noqa
                return self._send(400, {"error": str(e)})

        def do_POST(self):
            u = urlparse(self.path)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if u.path.startswith("/api/item/"):
                    key = unquote(u.path[10:])
                    src, name = key.split("/", 1)
                    lab = safe(f"labels/{src}/{name}.txt")
                    lines = [f"{int(b['cls'])} {b['x']:.6f} {b['y']:.6f} {b['w']:.6f} {b['h']:.6f}"
                             for b in body.get("boxes", []) if b["w"] > 0.002 and b["h"] > 0.002]
                    with LOCK:
                        lab.write_text("\n".join(lines) + ("\n" if lines else ""))
                        rev = load_review()
                        rev[key] = body.get("status", "ok")
                        review_path.write_text(json.dumps(rev, indent=0))
                    return self._send(200, {"ok": True, "n": len(lines)})
                return self._send(404, {"error": "not found"})
            except Exception as e:  # noqa
                return self._send(400, {"error": str(e)})

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[2] / "data" / "neo_v1"))
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    data = Path(a.data)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(data))
    print(f"Annotator: http://127.0.0.1:{a.port}  (data: {data})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
