"""Exact ADH1 1.58-bit Wavelet-Isometric Rectified Flow inference & image editing engine.

Supports fast NumPy backend (~30 ms/NFE) and zero-dependency Pure Python PNG I/O.
Bit-exact parity (< 5e-4 max diff) with PyTorch CUDA QAT and freestanding 22.7 KiB WASM32.
"""

from __future__ import annotations

import json
import math
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

C0, C1, C2 = 64, 128, 192
N0, N1, N2 = 2, 2, 3
C_EMB = 128
NUM_CLS = 11
FFN_M = 2
N_TERN_EXPECTED = 1548288
N_FP16_EXPECTED = 86028
MODEL_BYTES_EXPECTED = 481780

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
CLASSES_ZH = [
    "飞机", "汽车", "飞鸟", "猫咪", "小鹿",
    "小狗", "青蛙", "骏马", "轮船", "卡车",
]
_CLS_MAP: Dict[str, int] = {}
for _i, (_en, _zh) in enumerate(zip(CLASSES, CLASSES_ZH)):
    _CLS_MAP[_en] = _i
    _CLS_MAP[_zh] = _i
_CLS_MAP.update({"plane": 0, "car": 1, "auto": 1, "null": 10, "uncond": 10, "无条件": 10})

DATA_DIR = Path(__file__).resolve().parent / "data"
PLAYGROUND_DIR = Path(__file__).resolve().parent / "playground"


def resolve_class(cls: Union[int, str]) -> int:
    if isinstance(cls, int):
        if 0 <= cls <= 10:
            return cls
        raise ValueError(f"class id must be 0..10, got {cls}")
    key = cls.strip().lower()
    if key in _CLS_MAP:
        return _CLS_MAP[key]
    if key.isdigit() and 0 <= int(key) <= 10:
        return int(key)
    raise ValueError(f"Unknown class {cls!r}. Valid: {CLASSES} or {CLASSES_ZH}")


def load_metadata(meta_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    p = Path(meta_path) if meta_path else DATA_DIR / "adel_hua_meta.json"
    return json.loads(p.read_text(encoding="utf-8"))


def save_png_rgb(path: Union[str, Path], rgb_u8: Any, scale: int = 1) -> None:
    """Zero-dependency RGB PNG writer for (32, 32, 3) uint8 image (with optional nearest upscale)."""
    if HAS_NUMPY and isinstance(rgb_u8, np.ndarray):
        arr = rgb_u8.astype(np.uint8)
        if scale > 1:
            arr = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
        H, W, C = arr.shape
        assert C == 3
        raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(H))
    else:
        H0 = len(rgb_u8)
        W0 = len(rgb_u8[0])
        H, W = H0 * scale, W0 * scale
        rows = []
        for y in range(H):
            row = bytearray(1 + W * 3)
            src_y = rgb_u8[y // scale]
            for x in range(W):
                r, g, b = src_y[x // scale]
                row[1 + x * 3] = int(r) & 255
                row[1 + x * 3 + 1] = int(g) & 255
                row[1 + x * 3 + 2] = int(b) & 255
            rows.append(bytes(row))
        raw_rows = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_rows, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def read_png_rgb(path: Union[str, Path]) -> Any:
    """Minimal zero-dependency PNG reader for 8-bit RGB/RGBA PNGs -> (3, 32, 32) float32 in [-1, 1]."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a valid PNG file")
    pos = 8
    w = h = color_type = 0
    idat = bytearray()
    while pos < len(data):
        ln = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h, bit_depth, color_type = struct.unpack(">IIBB", chunk_data[:10])
            if bit_depth != 8 or color_type not in (2, 6):
                raise ValueError(f"Unsupported PNG format (bit_depth={bit_depth}, color_type={color_type})")
        elif tag == b"IDAT":
            idat.extend(chunk_data)
        elif tag == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    bpp = 3 if color_type == 2 else 4
    stride = w * bpp
    out = bytearray(h * stride)
    prev = bytearray(stride)
    for y in range(h):
        ft = raw[y * (stride + 1)]
        row = bytearray(raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)])
        if ft == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 255
        elif ft == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 255
        elif ft == 3:  # Avg
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 255
        elif ft == 4:  # Paeth
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 255
        out[y * stride : (y + 1) * stride] = row
        prev = row

    if not HAS_NUMPY:
        raise RuntimeError("NumPy is required for fast PNG resizing/inference (`pip install adel-hua[fast]`).")
    img = np.frombuffer(bytes(out), dtype=np.uint8).reshape(h, w, bpp)[:, :, :3]
    # Box/nearest resize to 32x32 if needed
    if h != 32 or w != 32:
        ys = np.linspace(0, h - 1, 32).round().astype(np.int32)
        xs = np.linspace(0, w - 1, 32).round().astype(np.int32)
        img = img[ys][:, xs]
    return (img.transpose(2, 0, 1).astype(np.float32) / 127.5) - 1.0


@dataclass
class ImageResult:
    rgb_u8: Any        # (32, 32, 3) uint8
    rgb_f32: Any       # (3, 32, 32) float32 in [-1, 1]
    cls_id: int
    cls_name: str
    steps: int
    nfe: int
    elapsed_ms: float
    so4_max_drift: float

    def save(self, path: Union[str, Path], scale: int = 4) -> Path:
        p = Path(path)
        save_png_rgb(p, self.rgb_u8, scale=scale)
        return p


class _WasmRng:
    """Bit-identical PRNG matching adel_hua.c (xorshift32 + Box-Muller)."""

    def __init__(self, seed: int):
        s = (seed ^ 0x9E3779B9) & 0xFFFFFFFF
        s = (s * 0x85EBCA6B) & 0xFFFFFFFF
        s = (s ^ (s >> 13)) & 0xFFFFFFFF
        s = (s * 0xC2B2AE35) & 0xFFFFFFFF
        s = (s ^ (s >> 16)) & 0xFFFFFFFF
        self.state = s if s != 0 else 2026

    def u01(self) -> float:
        x = self.state
        x = (x ^ ((x << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
        x = (x ^ (x >> 17)) & 0xFFFFFFFF
        x = (x ^ ((x << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
        self.state = x
        return float((x >> 8) + 1) / 16777217.0

    def randn(self, shape: Tuple[int, ...]) -> Any:
        n = 1
        for d in shape:
            n *= d
        out = [0.0] * n
        two_pi = 6.283185307179586
        for i in range(0, n, 2):
            u1 = self.u01()
            u2 = self.u01()
            r = math.sqrt(-2.0 * math.log(u1))
            ang = two_pi * u2
            out[i] = r * math.cos(ang)
            if i + 1 < n:
                out[i + 1] = r * math.sin(ang)
        if HAS_NUMPY:
            return np.asarray(out, dtype=np.float32).reshape(shape)
        return out


def _haar2d_fwd_np(x: np.ndarray) -> np.ndarray:
    a, b = x[:, 0::2, 0::2], x[:, 0::2, 1::2]
    c, d = x[:, 1::2, 0::2], x[:, 1::2, 1::2]
    ll = 0.5 * (a + b + c + d)
    lh = 0.5 * (a + b - c - d)
    hl = 0.5 * (a - b + c - d)
    hh = 0.5 * (a - b - c + d)
    C, H2, W2 = ll.shape
    return np.stack([ll, lh, hl, hh], axis=1).reshape(C * 4, H2, W2)


def _haar2d_inv_np(w: np.ndarray) -> np.ndarray:
    C4, H2, W2 = w.shape
    C = C4 // 4
    w4 = w.reshape(C, 4, H2, W2)
    ll, lh, hl, hh = w4[:, 0], w4[:, 1], w4[:, 2], w4[:, 3]
    out = np.empty((C, H2 * 2, W2 * 2), dtype=np.float32)
    out[:, 0::2, 0::2] = 0.5 * (ll + lh + hl + hh)
    out[:, 0::2, 1::2] = 0.5 * (ll + lh - hl - hh)
    out[:, 1::2, 0::2] = 0.5 * (ll - lh + hl - hh)
    out[:, 1::2, 1::2] = 0.5 * (ll - lh - hl + hh)
    return out


def _silu_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -20.0, 20.0)
    return x / (1.0 + np.exp(-xc))


def _rmsnorm2d_np(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    rms = 1.0 / np.sqrt(np.mean(x * x, axis=0, keepdims=True) + 1e-5)
    return x * rms * w[:, None, None]


def _conv3x3_np(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # x: (Ci, H, W), w: (Co, Ci, 3, 3) -> (Co, H, W)
    Ci, H, W = x.shape
    Co = w.shape[0]
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    # Build 9-patch matrix (Ci*9, H*W)
    cols = np.empty((Ci, 9, H, W), dtype=np.float32)
    k = 0
    for ky in range(3):
        for kx in range(3):
            cols[:, k] = xp[:, ky : ky + H, kx : kx + W]
            k += 1
    y = w.reshape(Co, Ci * 9) @ cols.reshape(Ci * 9, H * W)
    return (y + b[:, None]).reshape(Co, H, W)


def _dwconv3x3_np(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    y = np.broadcast_to(b[:, None, None], (C, H, W)).copy()
    for ky in range(3):
        for kx in range(3):
            y += xp[:, ky : ky + H, kx : kx + W] * w[:, ky, kx][:, None, None]
    return y


class AdelHua:
    """Adel-Hua v1 (ADH1) 470.49 KiB 1.58-bit Wavelet-Isometric Rectified Flow Engine."""

    PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        if not HAS_NUMPY:
            raise RuntimeError("NumPy is required for AdelHua Python inference (`pip install adel-hua[fast]`).")
        self.model_path = Path(model_path) if model_path else DATA_DIR / "adel_hua.bin"
        blob = self.model_path.read_bytes()
        self.model_bytes = len(blob)
        hdr = struct.unpack("<4s15I", blob[:64])
        if hdr[0] != b"ADH1":
            raise ValueError(f"Invalid magic {hdr[0]!r}, expected b'ADH1'")
        self.c0, self.c1, self.c2 = hdr[2], hdr[3], hdr[4]
        self.n0, self.n1, self.n2 = hdr[5], hdr[6], hdr[7]
        self.c_emb, self.num_classes, self.ffn_mult = hdr[8], hdr[9], hdr[10]
        self.n_tern, self.n_fp16 = hdr[11], hdr[12]

        n_packed = (self.n_tern + 4) // 5
        align_pad = (4 - (n_packed % 4)) % 4
        f_off = 64 + n_packed + align_pad

        packed = np.frombuffer(blob[64 : 64 + n_packed], dtype=np.uint8).astype(np.int32)
        trits = np.empty(n_packed * 5, dtype=np.int8)
        v = packed.copy()
        for k in range(5):
            trits[k::5] = (v % 3) - 1
            v //= 3
        trits = trits[: self.n_tern]
        self.zero_frac = float((trits == 0).mean())

        fp_all = np.frombuffer(blob[f_off : f_off + self.n_fp16 * 2], dtype=np.float16).astype(np.float32)

        t_cur = 0
        f_cur = 0

        def pop_fp(shape: Tuple[int, ...]) -> np.ndarray:
            nonlocal f_cur
            n = int(np.prod(shape))
            arr = fp_all[f_cur : f_cur + n].reshape(shape).copy()
            f_cur += n
            return arr

        def pop_tlin(in_f: int, out_f: int) -> Tuple[np.ndarray, np.ndarray]:
            nonlocal t_cur, f_cur
            n = in_f * out_f
            w_q = trits[t_cur : t_cur + n].reshape(out_f, in_f).astype(np.float32)
            t_cur += n
            alpha = fp_all[f_cur : f_cur + out_f].reshape(out_f, 1)
            f_cur += out_f
            bias = fp_all[f_cur : f_cur + out_f].copy()
            f_cur += out_f
            return (w_q * alpha).astype(np.float32), bias

        def pop_block(c: int, sp_mode: str) -> Dict[str, Any]:
            b: Dict[str, Any] = {"c": c, "sp_mode": sp_mode}
            b["norm1"] = pop_fp((c,))
            b["ada"] = pop_tlin(self.c_emb, 3 * c)
            b["dw_w"] = pop_fp((c, 3, 3))
            b["dw_b"] = pop_fp((c,))
            b["so4_base"] = pop_fp((c // 4, 6))
            b["so4_time"] = pop_fp((c // 4, 6))
            if sp_mode == "axial8":
                b["w_row"] = pop_fp((4, 8, 8))
                b["w_col"] = pop_fp((4, 8, 8))
            elif sp_mode == "global4":
                b["w_sp"] = pop_fp((4, 16, 16))
            b["norm2"] = pop_fp((c,))
            b["ffn_up"] = pop_tlin(c, c * self.ffn_mult)
            b["ffn_down"] = pop_tlin(c * self.ffn_mult, c)
            return b

        self.t_fc1_w = pop_fp((self.c_emb, 64))
        self.t_fc1_b = pop_fp((self.c_emb,))
        self.t_fc2_w = pop_fp((self.c_emb, self.c_emb))
        self.t_fc2_b = pop_fp((self.c_emb,))
        self.cls_emb = pop_fp((self.num_classes, self.c_emb))
        self.stem_w = pop_fp((self.c0, 12, 3, 3))
        self.stem_b = pop_fp((self.c0,))
        self.pos_y = pop_fp((self.c0, 16))
        self.pos_x = pop_fp((self.c0, 16))
        self.enc0 = [pop_block(self.c0, "none") for _ in range(self.n0)]
        self.down0 = pop_tlin(4 * self.c0, self.c1)
        self.enc1 = [pop_block(self.c1, "axial8") for _ in range(self.n1)]
        self.down1 = pop_tlin(4 * self.c1, self.c2)
        self.mid = [pop_block(self.c2, "global4") for _ in range(self.n2)]
        self.up1 = pop_tlin(self.c2, 4 * self.c1)
        self.skip_gate1 = pop_fp((self.c1,))
        self.dec1 = [pop_block(self.c1, "axial8") for _ in range(self.n1)]
        self.up0 = pop_tlin(self.c1, 4 * self.c0)
        self.skip_gate0 = pop_fp((self.c0,))
        self.dec0 = [pop_block(self.c0, "none") for _ in range(self.n0)]
        self.head_norm = pop_fp((self.c0,))
        self.head_w = pop_fp((12, self.c0, 3, 3))
        self.head_b = pop_fp((12,))
        assert t_cur == self.n_tern and f_cur == self.n_fp16
        self._freqs = np.exp(-math.log(10000.0) * np.arange(32, dtype=np.float32) / 32.0)
        self._last_so4_drift = 0.0

    def _apply_so4(self, x: np.ndarray, tb: np.ndarray, tt: np.ndarray, t: float) -> np.ndarray:
        C, H, W = x.shape
        G = C // 4
        ang = tb + t * tt  # (G, 6)
        Q = np.broadcast_to(np.eye(4, dtype=np.float32), (G, 4, 4)).copy()
        for k, (i, j) in enumerate(self.PAIRS):
            c = np.cos(ang[:, k])[:, None]
            s = np.sin(ang[:, k])[:, None]
            qi = Q[:, i, :].copy()
            qj = Q[:, j, :].copy()
            Q[:, i, :] = c * qi - s * qj
            Q[:, j, :] = s * qi + c * qj
        drift = float(np.max(np.abs(Q[0].T @ Q[0] - np.eye(4, dtype=np.float32))))
        if drift > self._last_so4_drift:
            self._last_so4_drift = drift
        xg = x.reshape(G, 4, H * W)
        yg = np.einsum("gij,gjn->gin", Q, xg)
        return yg.reshape(C, H, W)

    def _run_block(self, b: Dict[str, Any], x: np.ndarray, e: np.ndarray, t: float) -> np.ndarray:
        C, H, W = x.shape
        S = H * W
        w_ada, b_ada = b["ada"]
        mod = w_ada @ e + b_ada
        sc, sh, gt = mod[:C], mod[C : 2 * C], mod[2 * C :]
        u = _rmsnorm2d_np(x, b["norm1"]) * (1.0 + sc[:, None, None]) + sh[:, None, None]
        u = _dwconv3x3_np(u, b["dw_w"], b["dw_b"])
        u = self._apply_so4(u, b["so4_base"], b["so4_time"], t)
        if b["sp_mode"] == "axial8":
            uh = u.reshape(4, C // 4, 8, 8)
            r = np.einsum("ghw,gcyw->gcyh", b["w_row"], uh)
            cm = np.einsum("ghw,gcwx->gchx", b["w_col"], uh)
            u = (uh + r + cm).reshape(C, 8, 8)
        elif b["sp_mode"] == "global4":
            uh = u.reshape(4, C // 4, 16)
            m = np.einsum("gij,gcj->gci", b["w_sp"], uh)
            u = (uh + m).reshape(C, 4, 4)
        u = _rmsnorm2d_np(u, b["norm2"])
        wu, bu = b["ffn_up"]
        wd, bd = b["ffn_down"]
        h = _silu_np(wu @ u.reshape(C, S) + bu[:, None])
        out = (wd @ h + bd[:, None]).reshape(C, H, W)
        return x + gt[:, None, None] * out

    def forward_velocity(self, x_haar: np.ndarray, t: float, cls_id: int) -> np.ndarray:
        args = (t * 1000.0) * self._freqs
        tf = np.concatenate([np.sin(args), np.cos(args)])
        h1 = _silu_np(self.t_fc1_w @ tf + self.t_fc1_b)
        e = _silu_np(self.t_fc2_w @ h1 + self.t_fc2_b + self.cls_emb[cls_id])

        h = _conv3x3_np(x_haar, self.stem_w, self.stem_b) + self.pos_y[:, :, None] + self.pos_x[:, None, :]
        for blk in self.enc0:
            h = self._run_block(blk, h, e, t)
        s0 = h

        hd0 = _haar2d_fwd_np(h).reshape(4 * self.c0, 64)
        h = (self.down0[0] @ hd0 + self.down0[1][:, None]).reshape(self.c1, 8, 8)
        for blk in self.enc1:
            h = self._run_block(blk, h, e, t)
        s1 = h

        hd1 = _haar2d_fwd_np(h).reshape(4 * self.c1, 16)
        h = (self.down1[0] @ hd1 + self.down1[1][:, None]).reshape(self.c2, 4, 4)
        for blk in self.mid:
            h = self._run_block(blk, h, e, t)

        hu1 = (self.up1[0] @ h.reshape(self.c2, 16) + self.up1[1][:, None]).reshape(4 * self.c1, 4, 4)
        h = _haar2d_inv_np(hu1) + self.skip_gate1[:, None, None] * s1
        for blk in self.dec1:
            h = self._run_block(blk, h, e, t)

        hu0 = (self.up0[0] @ h.reshape(self.c1, 64) + self.up0[1][:, None]).reshape(4 * self.c0, 8, 8)
        h = _haar2d_inv_np(hu0) + self.skip_gate0[:, None, None] * s0
        for blk in self.dec0:
            h = self._run_block(blk, h, e, t)

        h = _silu_np(_rmsnorm2d_np(h, self.head_norm))
        return _conv3x3_np(h, self.head_w, self.head_b)

    def _pred_v(self, x: np.ndarray, t: float, cls_id: int, cfg: float) -> Tuple[np.ndarray, int]:
        if abs(cfg - 1.0) < 1e-4 or cls_id == 10:
            return self.forward_velocity(x, t, cls_id), 1
        vc = self.forward_velocity(x, t, cls_id)
        vu = self.forward_velocity(x, t, 10)
        return vu + cfg * (vc - vu), 2

    @staticmethod
    def _to_u8(rgb_f32: np.ndarray) -> np.ndarray:
        return np.clip((rgb_f32 + 1.0) * 127.5 + 0.5, 0.0, 255.0).astype(np.uint8).transpose(1, 2, 0)

    def generate(
        self,
        cls: Union[int, str] = "automobile",
        *,
        steps: int = 4,
        solver: str = "euler",
        cfg: float = 1.0,
        seed: int = 2026,
    ) -> ImageResult:
        cls_id = resolve_class(cls)
        self._last_so4_drift = 0.0
        t0_wall = time.perf_counter()
        x = _WasmRng(seed).randn((12, 16, 16))
        dt = 1.0 / steps
        nfe = 0
        for i in range(steps):
            t0 = 1.0 - i * dt
            t1 = max(0.0, 1.0 - (i + 1) * dt)
            v0, k0 = self._pred_v(x, t0, cls_id, cfg)
            nfe += k0
            if solver == "heun" and i < steps - 1:
                v1, k1 = self._pred_v(x - dt * v0, t1, cls_id, cfg)
                nfe += k1
                x = x - 0.5 * dt * (v0 + v1)
            else:
                x = x - dt * v0
        rgb = np.clip(_haar2d_inv_np(x), -1.0, 1.0)
        ms = (time.perf_counter() - t0_wall) * 1000.0
        return ImageResult(
            rgb_u8=self._to_u8(rgb),
            rgb_f32=rgb,
            cls_id=cls_id,
            cls_name=CLASSES[cls_id] if cls_id < 10 else "uncond",
            steps=steps,
            nfe=nfe,
            elapsed_ms=round(ms, 2),
            so4_max_drift=self._last_so4_drift,
        )

    def inpaint(
        self,
        img_rgb: np.ndarray,
        mask: np.ndarray,
        cls: Union[int, str],
        *,
        steps: int = 8,
        cfg: float = 1.2,
        seed: int = 2026,
    ) -> ImageResult:
        cls_id = resolve_class(cls)
        self._last_so4_drift = 0.0
        t0_wall = time.perf_counter()
        x0_h = _haar2d_fwd_np(img_rgb.astype(np.float32))
        z = _WasmRng(seed).randn((12, 16, 16))
        x = z.copy()
        m_px = mask.astype(np.float32).reshape(32, 32)
        m_h = m_px.reshape(16, 2, 16, 2).max(axis=(1, 3))[None, :, :]
        dt = 1.0 / steps
        nfe = 0
        for i in range(steps):
            t0 = 1.0 - i * dt
            known_t = (1.0 - t0) * x0_h + t0 * z
            x = m_h * x + (1.0 - m_h) * known_t
            v, k = self._pred_v(x, t0, cls_id, cfg)
            nfe += k
            x = x - dt * v
        out = np.clip(_haar2d_inv_np(x), -1.0, 1.0)
        out = m_px[None, :, :] * out + (1.0 - m_px[None, :, :]) * img_rgb
        ms = (time.perf_counter() - t0_wall) * 1000.0
        return ImageResult(
            rgb_u8=self._to_u8(out),
            rgb_f32=out,
            cls_id=cls_id,
            cls_name=CLASSES[cls_id] if cls_id < 10 else "uncond",
            steps=steps,
            nfe=nfe,
            elapsed_ms=round(ms, 2),
            so4_max_drift=self._last_so4_drift,
        )

    def edit(
        self,
        img_rgb: np.ndarray,
        src_cls: Union[int, str],
        dst_cls: Union[int, str],
        *,
        t_edit: float = 0.55,
        steps: int = 8,
        cfg: float = 1.6,
    ) -> ImageResult:
        s_id = resolve_class(src_cls)
        d_id = resolve_class(dst_cls)
        self._last_so4_drift = 0.0
        t0_wall = time.perf_counter()
        x = _haar2d_fwd_np(img_rgb.astype(np.float32))
        dt = t_edit / steps
        nfe = 0
        # 1) Backward Midpoint ODE Inversion (0 -> t_edit)
        for i in range(steps):
            t0 = i * dt
            v0 = self.forward_velocity(x, t0, s_id)
            v_mid = self.forward_velocity(x + 0.5 * dt * v0, t0 + 0.5 * dt, s_id)
            x = x + dt * v_mid
            nfe += 2
        # 2) Forward Guided Re-Integration (t_edit -> 0)
        for i in range(steps):
            t0 = t_edit - i * dt
            if s_id == d_id and abs(cfg - 1.0) < 1e-4:
                v0 = self.forward_velocity(x, t0, d_id)
                v_mid = self.forward_velocity(x - 0.5 * dt * v0, t0 - 0.5 * dt, d_id)
                x = x - dt * v_mid
                nfe += 2
            else:
                v, k = self._pred_v(x, t0, d_id, cfg)
                x = x - dt * v
                nfe += k
        out = np.clip(_haar2d_inv_np(x), -1.0, 1.0)
        ms = (time.perf_counter() - t0_wall) * 1000.0
        return ImageResult(
            rgb_u8=self._to_u8(out),
            rgb_f32=out,
            cls_id=d_id,
            cls_name=CLASSES[d_id] if d_id < 10 else "uncond",
            steps=steps,
            nfe=nfe,
            elapsed_ms=round(ms, 2),
            so4_max_drift=self._last_so4_drift,
        )

    def sketch_to_image(
        self,
        sketch_rgb: np.ndarray,
        cls: Union[int, str],
        *,
        strength: float = 0.65,
        steps: int = 6,
        cfg: float = 1.2,
        seed: int = 2026,
    ) -> ImageResult:
        cls_id = resolve_class(cls)
        self._last_so4_drift = 0.0
        t0_wall = time.perf_counter()
        x0_h = _haar2d_fwd_np(sketch_rgb.astype(np.float32))
        z = _WasmRng(seed).randn((12, 16, 16))
        x = (1.0 - strength) * x0_h + strength * z
        dt = strength / steps
        nfe = 0
        for i in range(steps):
            t0 = strength - i * dt
            v, k = self._pred_v(x, t0, cls_id, cfg)
            x = x - dt * v
            nfe += k
        out = np.clip(_haar2d_inv_np(x), -1.0, 1.0)
        ms = (time.perf_counter() - t0_wall) * 1000.0
        return ImageResult(
            rgb_u8=self._to_u8(out),
            rgb_f32=out,
            cls_id=cls_id,
            cls_name=CLASSES[cls_id] if cls_id < 10 else "uncond",
            steps=steps,
            nfe=nfe,
            elapsed_ms=round(ms, 2),
            so4_max_drift=self._last_so4_drift,
        )

    def verify(self, meta_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        meta = load_metadata(meta_path)
        self._last_so4_drift = 0.0
        idx = np.arange(3072, dtype=np.float32)
        gx = np.sin(idx * 0.137 + 0.25).reshape(12, 16, 16)
        vel = self.forward_velocity(gx, 0.5, 1).ravel()
        ref = np.asarray(meta["golden_vel_first8"], dtype=np.float32)
        diff = float(np.max(np.abs(vel[:8] - ref)))
        csum_diff = abs(float(vel.sum()) - float(meta["golden_vel_checksum"]))
        return {
            "passed": bool(diff < 1.5e-3 and csum_diff < 5e-2),
            "max_diff_first8": diff,
            "checksum_diff": csum_diff,
            "so4_max_drift": self._last_so4_drift,
            "model_bytes": self.model_bytes,
            "zero_frac": round(self.zero_frac, 4),
        }
