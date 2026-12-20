import gc
import io
import os
import urllib.request
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter

VERSION = "tiled-2"
HF = "https://huggingface.co/Ningenomega/Remove.bg/resolve/main/"
MODELS = {
    "anime": "isnet-anime.onnx",
    "general": "isnet-general-use.onnx",
}
TMP = os.environ.get("MODEL_DIR", "/tmp")
S = 1024
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)

# Hanya satu sesi disimpan sekaligus supaya memori tidak jebol.
_cache = {"key": None, "sess": None}


def model_path(key):
    path = os.path.join(TMP, MODELS[key])
    if not os.path.exists(path) or os.path.getsize(path) < 1_000_000:
        tmp = path + ".part"
        with urllib.request.urlopen(HF + MODELS[key], timeout=120) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp, path)
    return path


def get_session(key):
    if _cache["key"] == key:
        return _cache["sess"]
    _cache["key"], _cache["sess"] = None, None
    gc.collect()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess = ort.InferenceSession(model_path(key), so, providers=["CPUExecutionProvider"])
    _cache["key"], _cache["sess"] = key, sess
    return sess


def predict(key, arr):
    sess = get_session(key)
    out = sess.run(None, {sess.get_inputs()[0].name: arr})[0][0, 0]
    mi, ma = float(out.min()), float(out.max())
    return (out - mi) / ((ma - mi) or 1.0)


def run_square(im, key):
    """Satu kali proses model pada gambar (diregangkan jadi 1024x1024), hasilnya dikembalikan ke ukuran im."""
    w, h = im.size
    a = np.asarray(im.resize((S, S), Image.LANCZOS), dtype=np.float32)
    a = a / max(float(a.max()), 1e-6)
    arr = ((a - MEAN).transpose(2, 0, 1))[None].astype(np.float32)
    m = predict(key, arr)
    return np.asarray(Image.fromarray((np.clip(m, 0, 1) * 255).astype("uint8")).resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0


def run_tiled(im, key, max_tiles=5):
    """Proses per potongan persegi yang diperbesar, lalu digabung. Jauh lebih tajam di sela rambut dan tepi tipis."""
    w, h = im.size
    side = min(w, h)
    if side >= 0.9 * max(w, h):               # hampir persegi: satu kali proses sudah cukup
        return run_square(im, key)
    long_ = max(w, h)
    stride = max(1, int(side * 0.7))
    pos = list(range(0, long_ - side + 1, stride))
    if pos[-1] != long_ - side:
        pos.append(long_ - side)
    if len(pos) > max_tiles:
        pos = [int(round(v)) for v in np.linspace(0, long_ - side, max_tiles)]
    r = np.linspace(-1, 1, side)
    wy, wx = np.meshgrid(1 - np.abs(r) * 0.9, 1 - np.abs(r) * 0.9, indexing="ij")
    wt = (wy * wx).astype(np.float32)            # bobot kecil di tepi potongan supaya sambungan halus
    acc = np.zeros((h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    for p0 in pos:
        x, y = (p0, 0) if w > h else (0, p0)
        m = run_square(im.crop((x, y, x + side, y + side)), key)
        acc[y:y + side, x:x + side] += m * wt
        wsum[y:y + side, x:x + side] += wt
    return acc / np.maximum(wsum, 1e-6)


def _ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _box_sum(m, k):
    p = np.pad(m.astype(np.int32), ((k // 2 + 1, k // 2), (k // 2 + 1, k // 2)))
    c = p.cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def _opening(m, k):
    """Buang bagian yang lebih tipis dari k piksel (erosi lalu pelebaran persegi)."""
    e = _box_sum(m, k) == k * k
    return _box_sum(e, k) > 0


def _drop_small(mask, min_area):
    """Hapus gumpalan (4 arah) yang luasnya di bawah min_area."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = np.zeros_like(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        comp = [(y0, x0)]
        seen[y0, x0] = True
        i = 0
        while i < len(comp):
            y, x = comp[i]
            i += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    comp.append((ny, nx))
        if len(comp) >= min_area:
            for y, x in comp:
                out[y, x] = True
    return out


def veto_map(r, g, im):
    """Sela background yang terjebak di antara rambut/lengan: model umum (per potongan) bilang background,
    model anime tidak terlalu yakin. Hanya area TEBAL yang dibuang; helai tipis dikembalikan.
    Mengembalikan faktor 0..1 (1 = pertahankan)."""
    h, w = r.shape
    base = _ss(r, 0.5, 0.85)
    keep = np.maximum(_ss(g, 0.1, 0.4), _ss(r, 0.92, 0.96))
    removed = (base > 0.5) & (keep < 0.5)
    # hanya area yang hampir putih (jenuh warna rendah); helai rambut berwarna lavender/biru dilindungi
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    sat = (rgb.max(2) - rgb.min(2)) / np.maximum(rgb.max(2), 1e-6)
    sat_s = np.asarray(Image.fromarray((sat * 255).astype("uint8"), "L").filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255.0
    removed &= sat_s < 0.13
    k = max(7, int(round(13 * max(w, h) / 1308.0)) | 1)
    core = _opening(removed, k)
    core = _drop_small(core, int(300 * (w * h) / (736.0 * 1308.0)))   # bercak kecil (mis. persegi di tengah helai) tidak dibuang
    thick = core.astype(np.uint8) * 255
    soft = np.asarray(Image.fromarray(thick, "L").filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float32) / 255.0
    return 1.0 - soft


def make_mask(img_bytes, mode, hr=True, veto=False):
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w, h = im.size
    if max(w, h) > 1600:                          # jaga waktu dan memori
        k = 1600.0 / max(w, h)
        im = im.resize((int(w * k), int(h * k)), Image.LANCZOS)
    b = None
    if mode == "combo":
        r = run_tiled(im, "anime") if hr else run_square(im, "anime")
        if hr and veto:
            g_tile = run_tiled(im, "general")     # umum per potongan: untuk membuang sela background di antara rambut
            b = veto_map(r, g_tile, im)
            g = run_square(im, "general")         # umum global: untuk helai tipis yang tidak terbaca model anime
            near = _box_sum(r > 0.5, 17) > 0      # hanya yang menempel pada karakter (jarak 8 px)
            r = np.where((g > 0.85) & near, 1.0, r).astype(np.float32)
        else:
            g = run_square(im, "general")
    elif mode == "anime":
        r = run_tiled(im, "anime") if hr else run_square(im, "anime")
        g = r
    else:
        r = g = run_square(im, "general")
    if b is None:
        b = np.ones_like(r)
    rgb = np.dstack([r, g, b])
    buf = io.BytesIO()
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype("uint8"), "RGB").save(buf, "PNG")
    return buf.getvalue()


class handler(BaseHTTPRequestHandler):
    def _send(self, code, body=b"", ctype="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, ('{"ok":true,"version":"%s"}' % VERSION).encode(), "application/json")

    def do_POST(self):
        try:
            q = parse_qs(urlparse(self.path).query)
            mode = (q.get("mode") or ["combo"])[0]
            if mode not in ("combo", "anime", "general"):
                return self._send(400, b"mode tidak dikenal")
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 4_000_000:
                return self._send(413, b"gambar kosong atau terlalu besar")
            data = self.rfile.read(n)
            hr = (q.get("hr") or ["1"])[0] == "1"
            veto = (q.get("veto") or ["0"])[0] == "1"
            self._send(200, make_mask(data, mode, hr, veto), "image/png")
        except Exception as e:  # noqa: BLE001
            self._send(500, ("gagal memproses: " + str(e)).encode())
