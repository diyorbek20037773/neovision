"""HTTP Range so'rovlari orqali katta ZIP arxivdan faqat kerakli fayllarni chiqarish (butun arxivni yuklamasdan).

python http_zip_extract.py <zip_url> <out_dir> [--list] [nomlar...]
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url):
        import requests  # keep-alive ulanish: har so'rovda yangi TCP/TLS ochilmaydi
        self.s = requests.Session()
        r = self.s.head(url, allow_redirects=True, timeout=60)
        self.url = r.url  # redirectdan keyingi yakuniy URL
        self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
        if r.status_code != 206:
            raise IOError(f"Range qo'llanmadi: HTTP {r.status_code}")
        data = r.content
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def fix_offset(f, info):
    """Ba'zi (macOS'da yaratilgan) zip64 arxivlarda header_offset 2^32 ga siljigan bo'ladi.
    Local header sehrli baytlari (PK\\x03\\x04) va fayl nomi mos keladigan offsetni qidiradi."""
    name = info.filename.encode("utf-8")
    for k in (0, -1, 1, -2, 2):
        off = info.header_offset + k * 2**32
        if off < 0 or off >= f.raw.size:
            continue
        f.seek(off)
        h = f.read(30 + len(name))
        if h[:4] == b"PK\x03\x04" and h[30:30 + len(name)] == name:
            info.header_offset = off
            return
    raise RuntimeError(f"local header topilmadi: {info.filename}")


def main():
    url, out = sys.argv[1], Path(sys.argv[2])
    names = [a for a in sys.argv[3:] if not a.startswith("--")]
    f = io.BufferedReader(HttpRangeFile(url), buffer_size=256 * 2**10)
    z = zipfile.ZipFile(f)
    if "--list" in sys.argv:
        for i in z.infolist()[:400]:
            print(i.filename, i.file_size)
        return
    out.mkdir(parents=True, exist_ok=True)
    if "--prefix" in sys.argv:  # nomlar = arxiv ichidagi papka prefikslari; nisbiy yo'l saqlanadi
        for i in z.infolist():
            if i.is_dir() or not any(i.filename.startswith(p) for p in names):
                continue
            parts = [p for p in i.filename.split("/") if p not in ("", ".", "..")]
            dest = out.joinpath(*parts)
            if out.resolve() not in dest.resolve().parents:
                continue  # path traversal himoyasi
            dest.parent.mkdir(parents=True, exist_ok=True)
            fix_offset(f, i)
            with z.open(i) as src, open(dest, "wb") as dst:
                while chunk := src.read(2**20):
                    dst.write(chunk)
        print("extracted prefixes", names)
        return
    for i in z.infolist():
        base = i.filename.split("/")[-1]
        if base in names:
            dest = out / base  # faqat fayl nomi: arxivdagi yo'llar ishlatilmaydi (path traversal yo'q)
            with z.open(i) as src, open(dest, "wb") as dst:
                while chunk := src.read(2**20):
                    dst.write(chunk)
            print("extracted", base, dest.stat().st_size)


if __name__ == "__main__":
    main()

