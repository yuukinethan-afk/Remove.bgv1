import gc
import io
import os
import urllib.request
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import numpy as np
import onnxruntime as ort
from PIL import Image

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


def make_mask(img_bytes, mode):
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((S, S), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    a = a / max(float(a.max()), 1e-6)
    arr = ((a - MEAN).transpose(2, 0, 1))[None].astype(np.float32)

    keys = ["anime", "general"] if mode == "combo" else [mode]
    mask = None
    for k in keys:
        m = predict(k, arr)
        mask = m if mask is None else np.maximum(mask, m)
    buf = io.BytesIO()
    Image.fromarray((np.clip(mask, 0, 1) * 255).astype("uint8"), "L").save(buf, "PNG")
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
        self._send(200, b"ok")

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
            self._send(200, make_mask(data, mode), "image/png")
        except Exception as e:  # noqa: BLE001
            self._send(500, ("gagal memproses: " + str(e)).encode())
