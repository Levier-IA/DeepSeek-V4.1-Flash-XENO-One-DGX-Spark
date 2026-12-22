"""dsgx10 vision encoder: DeepSeek-V4.1 1017's ViT + aligner as a small side process.

It turns images into the LLM's embedding rows for an image span, using the checkpoint's own
reference code (inference/vision.py, inference/image_processor.py, mounted read-only), so the
preprocessing, the 2D RoPE, the 3x3 aligner and the span layout are the publisher's:

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every row of the span is returned (bf16, 5120 wide): the delimiters are the learned image_start /
image_newline / image_end vectors, the IMAGE slots the aligner rows in reading order. The engine puts
them in place of the token embeddings at the span's positions (prefill only).

Streaming mode (VISION_STREAM=1, default):
  - Keeps only ONE reusable ViT Block (~24.5 MiB) + one 18 MiB Aligner tile buffer on GPU.
  - Streams blocks 0..N-1 and output-tiled Aligner rows directly from safetensors into preallocated
    staging buffers and calls POSIX_FADV_DONTNEED so Linux page cache does not accumulate.
  - Peak GPU weights drop from ~980 MiB -> ~44 MiB with exact BF16 numerical equivalence.

Protocol (TCP, 127.0.0.1 only): request  = u32 len, JSON {"images": [record, ...], "max_rows": N}
                                reply    = u32 len, JSON {"ok", "error", "images": [{rows, hash, ...}]},
                                           u64 len, the rows of every image, bf16, in order.
"""

import argparse
import ctypes
import gc
import hashlib
import json
import os
import queue
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as _F
from collections import OrderedDict
from PIL import Image

from jpeg_recovery import recover_truncated_jpeg

Image.MAX_IMAGE_PIXELS = 40_000_000  # PIL refuses images over twice this (decompression bombs)

p = argparse.ArgumentParser()
p.add_argument("--model", default="/model")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=18950)
p.add_argument("--max-images", type=int, default=50)
p.add_argument("--max-rows", type=int, default=40000)
p.add_argument("--max-bytes", type=int, default=32 << 20)  # per fetched image
p.add_argument("--max-video-bytes", type=int, default=128 << 20)
p.add_argument("--video-timeout-s", type=float, default=60)
p.add_argument("--idle-unload-s", type=float, default=0)   # 0: keep the weights/scratch resident
a = p.parse_args()

_inf_dir = os.path.join(a.model, "inference")
if not os.path.isdir(_inf_dir):
    _inf_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference")
sys.path.insert(0, _inf_dir)
import image_processor as ip  # noqa: E402  (the checkpoint's own code)
import vision as _vision  # noqa: E402
from vision import Aligner, Block, PatchEmbed, RMSNorm, ViT  # noqa: E402

try:
    _libc = ctypes.CDLL("libc.so.6")
except Exception:
    _libc = None

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _HAS_SDPA_KERNEL = True
except Exception:
    _HAS_SDPA_KERNEL = False


def _malloc_trim():
    if _libc is not None:
        try:
            _libc.malloc_trim(0)
        except Exception:
            pass


def _fadvise_dontneed(fd):
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _striped_sdpa(q, k, v, chunk_q=128):
    """Exact full bidirectional attention bounded to O(chunk_q * N) scratch."""
    # q, k, v: [1, H, N, D]
    _, _, n, d = q.shape
    scale = d ** -0.5
    out = torch.empty_like(q)
    kt = k.transpose(-2, -1)
    for s in range(0, n, chunk_q):
        e = min(s + chunk_q, n)
        scores = torch.matmul(q[:, :, s:e, :].float(), kt.float()) * scale
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        out[:, :, s:e, :] = torch.matmul(probs, v)
        del scores, probs
    return out


class _FShim:
    """Force memory-efficient Flash/MemEfficient SDPA on CUDA; never fall back to O(N^2) math."""

    def __getattr__(self, n):
        return getattr(_F, n)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, *args_, **kw):
        was_3d = q.dim() == 3
        if was_3d:
            q = q.unsqueeze(0).contiguous()
            k = k.unsqueeze(0).contiguous()
            v = v.unsqueeze(0).contiguous()
        if q.is_cuda and _HAS_SDPA_KERNEL and not args_ and not kw:
            try:
                with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    out = _F.scaled_dot_product_attention(q, k, v)
            except RuntimeError:
                out = _striped_sdpa(q, k, v)
        else:
            out = _F.scaled_dot_product_attention(q, k, v, *args_, **kw)
        return out[0] if was_3d else out


if os.environ.get("VISION_SDPA_REF", "0") != "1":
    _vision.F = _FShim()

cfg = json.load(open(os.path.join(_inf_dir, "config.json")))
args = SimpleNamespace(**cfg)
assert args.vision_n_layers > 0

_STREAM_MODE = os.environ.get("VISION_STREAM", "1").strip().lower() not in ("0", "false", "no")
_ALIGNER_TILE = int(os.environ.get("VISION_ALIGNER_TILE", "1024"))

_ST_DTYPE = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
}

_model = None
_streamer = None
_dev = None
_video_lock = threading.Lock()
_last = time.time()

# Single permanent CUDA worker thread: guarantees only one OS thread ever touches CUDA / cuBLAS.
_cuda_q: "queue.Queue" = queue.Queue()


def _cuda_worker_loop():
    while True:
        fn, fargs, fut = _cuda_q.get()
        try:
            res = fn(*fargs)
            fut.set_result(res)
        except BaseException as e:
            fut.set_exception(e)


_cuda_thread = threading.Thread(target=_cuda_worker_loop, name="vision-cuda", daemon=True)
_cuda_thread.start()


def _run_on_cuda(fn, *fargs):
    fut = Future()
    _cuda_q.put((fn, fargs, fut))
    return fut.result()


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def _pick_device_in_worker():
    global _dev
    if _dev is not None:
        return _dev
    want = os.environ.get("VISION_DEVICE", "cuda").strip().lower()
    if want == "cpu":
        _dev = "cpu"
        return _dev
    try:
        _ = torch.empty(1, device="cuda")
        torch.cuda.synchronize()
        _dev = "cuda"
    except Exception as e:
        if want == "cuda":
            raise
        log(f"cuda unavailable ({type(e).__name__}: {str(e).splitlines()[0]}); falling back to cpu bf16")
        _dev = "cpu"
    return _dev


class StreamingVision:
    """Streams ViT blocks (24.5 MiB each) and tiled Aligner weights (18 MiB tiles) from safetensors."""

    def __init__(self, model_dir: str, dev: str):
        self.model_dir = model_dir
        self.dev = dev
        self.n_layers = int(args.vision_n_layers)
        self.rope_dim = args.vision_dim // args.vision_n_heads // 2
        self.rope_theta = args.vision_rope_theta
        self.downsample_ratio = args.vision_downsample_ratio

        # Parse safetensors headers once (pure metadata, ~30 KiB RAM).
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        want = [k for k in idx if k.startswith(("vision.", "aligner.", "image_"))]
        self.shards = sorted({idx[k] for k in want})
        self.meta = {}  # key -> (shard_path, abs_offset, nbytes, torch_dtype, shape)
        for rel in self.shards:
            sp = os.path.join(model_dir, rel)
            with open(sp, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
                data_base = 8 + hlen
            for k in want:
                if idx[k] == rel:
                    info = hdr[k]
                    off0, off1 = info["data_offsets"]
                    self.meta[k] = (sp, data_base + off0, off1 - off0, _ST_DTYPE[info["dtype"]], tuple(info["shape"]))

        # Size reusable host staging buffer to the largest single streamed piece (<= 18 MiB for tile=1024).
        w1_shape = self.meta["aligner.w1.weight"][4]
        w2_shape = self.meta["aligner.w2.weight"][4]
        w1_tile_bytes = min(_ALIGNER_TILE, w1_shape[0]) * w1_shape[1] * 2
        w2_tile_bytes = min(_ALIGNER_TILE, w2_shape[0]) * w2_shape[1] * 2
        max_block_tensor = max(
            v[2] for k, v in self.meta.items() if not k.startswith(("aligner.w1.weight", "aligner.w2.weight"))
        )
        self.cpu_buf = bytearray(max(w1_tile_bytes, w2_tile_bytes, max_block_tensor))

        # Keep one reusable GPU staging buffer for tiled aligner weights (~18 MiB).
        self.tile_elems = max(min(_ALIGNER_TILE, w1_shape[0]) * w1_shape[1], min(_ALIGNER_TILE, w2_shape[0]) * w2_shape[1])

        # Allocate tiny permanent modules (~1.2 MiB) + ONE reusable Block (~24.5 MiB) via meta-device.
        self.patch_embed = None
        self.final_norm = None
        self.block = None
        self.block_params = None
        self.delim = None
        self.w1_bias = None
        self.w2_bias = None
        self.tile_gpu = None
        self._resident = False

    def _open_files(self):
        return {os.path.join(self.model_dir, rel): open(os.path.join(self.model_dir, rel), "rb", buffering=0) for rel in self.shards}

    def _close_files(self, files):
        for f in files.values():
            _fadvise_dontneed(f.fileno())
            f.close()

    def _read_slice_cpu(self, files, key: str, byte_off: int, nbytes: int, dtype: torch.dtype, shape):
        sp, base_off, total_bytes, _, _ = self.meta[key]
        assert byte_off + nbytes <= total_bytes, (key, byte_off, nbytes, total_bytes)
        f = files[sp]
        f.seek(base_off + byte_off)
        mv = memoryview(self.cpu_buf)[:nbytes]
        got = 0
        while got < nbytes:
            n = f.readinto(mv[got:])
            if not n:
                raise EOFError(f"short read on {key}")
            got += n
        return torch.frombuffer(mv, dtype=dtype).view(shape)

    def _copy_tensor(self, files, key: str, dst: torch.Tensor):
        _, _, nbytes, dt, shape = self.meta[key]
        cpu_t = self._read_slice_cpu(files, key, 0, nbytes, dt, shape)
        dst.copy_(cpu_t, non_blocking=False)

    def _ensure_resident(self, files):
        if self._resident:
            return
        t0 = time.time()
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            patch_embed = PatchEmbed(args)
            final_norm = RMSNorm(args.vision_dim)
            block = Block(args)
        self.patch_embed = patch_embed.to_empty(device=self.dev).eval()
        self.final_norm = final_norm.to_empty(device=self.dev).eval()
        self.block = block.to_empty(device=self.dev).eval()
        self.block_params = list(self.block.named_parameters())

        for pname, param in self.patch_embed.named_parameters():
            self._copy_tensor(files, f"vision.patch_embed.{pname}", param)
        for pname, param in self.final_norm.named_parameters():
            self._copy_tensor(files, f"vision.norm.{pname}", param)

        self.delim = {}
        for k in ("image_start", "image_newline", "image_end"):
            _, _, _, _, sh = self.meta[k]
            t = torch.empty(sh, dtype=torch.bfloat16, device=self.dev)
            self._copy_tensor(files, k, t)
            self.delim[k] = t

        self.w1_bias = torch.empty(self.meta["aligner.w1.bias"][4], dtype=torch.bfloat16, device=self.dev)
        self._copy_tensor(files, "aligner.w1.bias", self.w1_bias)
        self.w2_bias = torch.empty(self.meta["aligner.w2.bias"][4], dtype=torch.bfloat16, device=self.dev)
        self._copy_tensor(files, "aligner.w2.bias", self.w2_bias)

        self.tile_gpu = torch.empty(self.tile_elems, dtype=torch.bfloat16, device=self.dev)
        self._resident = True
        if self.dev == "cuda":
            log(f"streaming vision ready in {time.time() - t0:.2f} s; cuda allocated {torch.cuda.memory_allocated() / 2**20:.1f} MiB (1 block + 1 tile)")

    def unload(self):
        if not self._resident:
            return
        self.patch_embed = None
        self.final_norm = None
        self.block = None
        self.block_params = None
        self.delim = None
        self.w1_bias = None
        self.w2_bias = None
        self.tile_gpu = None
        self._resident = False

    def _tiled_linear(self, files, x: torch.Tensor, w_key: str, bias: torch.Tensor, apply_gelu: bool):
        _, _, _, dt, shape = self.meta[w_key]
        out_dim, in_dim = shape
        row_bytes = in_dim * 2
        y = torch.empty((x.shape[0], out_dim), dtype=torch.bfloat16, device=self.dev)
        for c in range(0, out_dim, _ALIGNER_TILE):
            tc = min(_ALIGNER_TILE, out_dim - c)
            cpu_w = self._read_slice_cpu(files, w_key, c * row_bytes, tc * row_bytes, dt, (tc, in_dim))
            w_tile = self.tile_gpu[: tc * in_dim].view(tc, in_dim)
            w_tile.copy_(cpu_w, non_blocking=False)
            out_tile = _F.linear(x, w_tile, bias[c : c + tc])
            if apply_gelu:
                out_tile = _F.gelu(out_tile)
            y[:, c : c + tc] = out_tile
            del out_tile
        return y

    def encode(self, patches: torch.Tensor, types: torch.Tensor, grid):
        n_vit_h, n_vit_w, n_llm_h, n_llm_w = grid
        files = self._open_files()
        try:
            self._ensure_resident(files)
            with torch.device(self.dev):
                x = self.patch_embed(patches.to(self.dev, dtype=torch.bfloat16))
                cos, sin = _vision.get_vision_cos_sin(n_vit_h, n_vit_w, self.rope_dim, self.rope_theta)
                for layer_idx in range(self.n_layers):
                    prefix = f"vision.blocks.{layer_idx}."
                    for pname, param in self.block_params:
                        self._copy_tensor(files, prefix + pname, param)
                    x = x + self.block.attn(self.block.norm1(x), cos, sin)
                    # Chunk MLP over patch rows to cap peak activation memory on large images (~8-9K patches)
                    n_tok = x.size(0)
                    if n_tok <= 2048:
                        x = x + self.block.mlp(self.block.norm2(x))
                    else:
                        for s in range(0, n_tok, 2048):
                            e = min(s + 2048, n_tok)
                            x[s:e] = x[s:e] + self.block.mlp(self.block.norm2(x[s:e]))
                x = self.final_norm(x)

                # Aligner 3x3 unfold + output-tiled w1 (18 MiB) -> GELU -> output-tiled w2 (10 MiB)
                r = self.downsample_ratio
                x = x.view(n_vit_h, n_vit_w, -1).permute(2, 0, 1)
                x = _F.pad(x, (0, -n_vit_w % r, 0, -n_vit_h % r))
                x = _F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1).contiguous()
                y = self._tiled_linear(files, x, "aligner.w1.weight", self.w1_bias, apply_gelu=True)
                del x
                feats = self._tiled_linear(files, y, "aligner.w2.weight", self.w2_bias, apply_gelu=False)
                del y

                assert feats.shape[0] == n_llm_h * n_llm_w, (feats.shape, n_llm_h, n_llm_w)
                t = types.to(self.dev)
                span = torch.empty((t.numel(), feats.shape[1]), dtype=torch.bfloat16, device=self.dev)
                span[t == ip.IMAGE_START] = self.delim["image_start"]
                span[t == ip.IMAGE_END] = self.delim["image_end"]
                span[t == ip.IMAGE_NEW_LINE] = self.delim["image_newline"]
                span[t == ip.IMAGE] = feats.to(torch.bfloat16)
                del feats, t
                return span, grid
        finally:
            self._close_files(files)


def _load_full_in_worker():
    """Fallback non-streaming full-resident loader (VISION_STREAM=0)."""
    global _model
    if _model is not None:
        return _model
    from safetensors import safe_open

    t0 = time.time()
    dev = _pick_device_in_worker()
    idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    want = [k for k in idx if k.startswith(("vision.", "aligner.", "image_"))]
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        vit, aligner = ViT(args), Aligner(args)
    vit = vit.to_empty(device=dev).eval()
    aligner = aligner.to_empty(device=dev).eval()
    v_params = dict(vit.named_parameters())
    a_params = dict(aligner.named_parameters())
    delim = {}
    for rel in sorted({idx[k] for k in want}):
        sp = os.path.join(a.model, rel)
        with safe_open(sp, framework="pt", device="cpu") as h:
            for k in want:
                if idx[k] != rel:
                    continue
                t = h.get_tensor(k)
                if k.startswith("vision."):
                    v_params[k[len("vision."):]].copy_(t)
                elif k.startswith("aligner."):
                    a_params[k[len("aligner."):]].copy_(t)
                elif k in ("image_start", "image_newline", "image_end"):
                    delim[k] = t.to(dev, torch.bfloat16)
                del t
        with open(sp, "rb") as f:
            _fadvise_dontneed(f.fileno())
    _model = (vit, aligner, delim)
    if dev == "cuda":
        log(f"loaded {len(want)} tensors in {time.time() - t0:.1f} s; cuda allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    else:
        log(f"loaded {len(want)} tensors on cpu (bf16) in {time.time() - t0:.1f} s")
    return _model


def _get_streamer_in_worker():
    global _streamer
    if _streamer is None:
        dev = _pick_device_in_worker()
        _streamer = StreamingVision(a.model, dev)
    return _streamer


@torch.inference_mode()
def _encode_in_worker(patches: torch.Tensor, types: torch.Tensor, grid):
    dev = _pick_device_in_worker()
    if _STREAM_MODE:
        span, g = _get_streamer_in_worker().encode(patches, types, grid)
    else:
        vit, aligner, delim = _load_full_in_worker()
        with torch.device(dev):
            n_vit_h, n_vit_w, n_llm_h, n_llm_w = grid
            feats = aligner(vit(patches.to(dev), n_vit_h, n_vit_w), n_vit_h, n_vit_w)
            assert feats.shape[0] == n_llm_h * n_llm_w, (feats.shape, n_llm_h, n_llm_w)
            t = types.to(dev)
            span = torch.empty((t.numel(), feats.shape[1]), dtype=torch.bfloat16, device=dev)
            span[t == ip.IMAGE_START] = delim["image_start"]
            span[t == ip.IMAGE_END] = delim["image_end"]
            span[t == ip.IMAGE_NEW_LINE] = delim["image_newline"]
            span[t == ip.IMAGE] = feats.to(torch.bfloat16)
            g = grid
    if dev == "cuda":
        torch.cuda.synchronize()
    rows = span.shape[0]
    raw_bytes = span.view(torch.int16).cpu().numpy().tobytes()
    del span
    return raw_bytes, rows, g


def _cleanup_in_worker(unload_weights: bool):
    global _model
    if unload_weights:
        if _streamer is not None:
            _streamer.unload()
        _model = None
    _vision.get_vision_cos_sin.cache_clear()
    gc.collect()
    if _dev == "cuda":
        torch.cuda.empty_cache()
    _malloc_trim()


class MediaError(ValueError):
    """A request's image or video cannot be taken; the message is ours and goes to the client as it is."""


def _public(host, kind="image"):
    import ipaddress

    if os.environ.get("VISION_ALLOW_PRIVATE", "0") == "1":
        return
    for fam, _, _, _, sa in socket.getaddrinfo(host, None):
        ip_addr = ipaddress.ip_address(sa[0])
        if not ip_addr.is_global or ip_addr.is_multicast:
            raise MediaError("%s URL host %s is not a public address" % (kind, host))


def fetch(record, max_bytes=None, kind="image"):
    limit = a.max_bytes if max_bytes is None else max_bytes
    url = record.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        from urllib.parse import urlsplit
        from urllib.request import HTTPRedirectHandler, Request, build_opener

        class Redir(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, hdrs, newurl):
                _public(urlsplit(newurl).hostname or "", kind)
                return super().redirect_request(req, fp, code, msg, hdrs, newurl)

        _public(urlsplit(url).hostname or "", kind)
        with build_opener(Redir).open(Request(url, headers={"User-Agent": "dsgx10-vision/1"}), timeout=20) as r:
            b = r.read(limit + 1)
        if len(b) > limit:
            raise MediaError("%s larger than %d bytes" % (kind, limit))
        return b
    if isinstance(url, str) and url and not url.startswith("data:"):
        raise MediaError("%s url must be a data: URL or http(s)" % kind)
    src = record.get("source")
    if isinstance(src, dict) and src.get("url") and not src.get("data"):
        return fetch({"url": src["url"]}, limit, kind)
    raw = ip.load_image_bytes(record)
    if len(raw) > limit:
        raise MediaError("%s larger than %d bytes" % (kind, limit))
    return raw


def fetch_video(record):
    from urllib.error import HTTPError

    try:
        return fetch(record, a.max_video_bytes, "video")
    except MediaError:
        raise
    except HTTPError as e:
        raise MediaError("could not fetch the video: the server answered HTTP %d" % e.code) from e
    except Exception as e:  # noqa: BLE001
        log("video fetch failed:", repr(e))
        url = record.get("url") or (record.get("source") or {}).get("url") if isinstance(record, dict) else None
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            raise MediaError("could not fetch the video from its URL") from e
        raise MediaError("the video data is not valid base64") from e


def decode_videos(req):
    videos = req.get("videos")
    budget = req.get("frame_budget", a.max_images)
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise MediaError("invalid video frame budget")
    budget = min(budget, a.max_images)
    if not isinstance(videos, list) or not 1 <= len(videos) <= budget:
        raise MediaError("not enough frame budget for the videos")
    results = []
    with _video_lock:
        for record in videos:
            count = record.get("max_frames", 32)
            if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= a.max_images:
                raise MediaError("max_frames must be an integer between 1 and %d" % a.max_images)
            count = min(count, budget // len(videos))
            raw = fetch_video(record)
            with tempfile.TemporaryDirectory(prefix="vision-video-") as tmp:
                clip = Path(tmp) / "clip"
                clip.write_bytes(raw)
                try:
                    result = subprocess.run(
                        [sys.executable, str(Path(__file__).with_name("video_frames.py")), str(clip), "--max-frames", str(count)],
                        capture_output=True, timeout=a.video_timeout_s, check=False,
                    )
                except subprocess.TimeoutExpired as e:
                    raise MediaError("video decoding timed out") from e
            if result.stderr.strip():
                log("video decoder stderr:", result.stderr[-400:].decode(errors="replace").strip())
            try:
                decoded = json.loads(result.stdout)
            except (ValueError, UnicodeError):
                decoded = None
            if not isinstance(decoded, dict) or result.returncode or not decoded.get("ok"):
                said = decoded.get("error") if isinstance(decoded, dict) else None
                if not isinstance(said, str) or not said or result.returncode not in (0, 1):
                    log("video decoder failed: exit %s, %d B of output" % (result.returncode, len(result.stdout)))
                    said = "not a readable video"
                raise MediaError(said)
            if not isinstance(decoded.get("duration"), (int, float)) or not isinstance(decoded.get("frames"), list):
                raise MediaError("not a readable video")
            results.append({"duration": decoded["duration"], "frames": decoded["frames"]})
            log(f"video {len(raw)} B, {decoded['duration']:.3f} s -> {len(decoded['frames'])} timestamped frames")
    return results


@torch.inference_mode()
def measure_cpu(raw: bytes):
    """Pure-CPU image decode and patchification (never touches CUDA from request threads)."""
    with torch.device("cpu"):
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = ip.load_image({"data": raw}, args)
        types = ip.image_token_types(n_llm_h, n_llm_w)
    return patches, types, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


class TooManyRows(ValueError):
    """The images of one request take more rows than the cap (the reply's code: too_many_rows)."""


def row_limit(req):
    limit = a.max_rows
    asked = req.get("max_rows")
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    return limit


_CACHE_CAP_BYTES = int(os.environ.get("VISION_CACHE_MIB", "128")) * (1 << 20)
_CACHE_MAX_ENTRY = int(os.environ.get("VISION_CACHE_MAX_ENTRY_MIB", "16")) * (1 << 20)
_CACHE_MIN_AVAIL_MIB = int(os.environ.get("VISION_CACHE_MIN_AVAIL_MIB", "3072"))
_embed_cache: "OrderedDict[bytes, tuple[int, tuple, bytes]]" = OrderedDict()
_embed_cache_bytes = 0


def _mem_avail_mib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 999999


def _cache_put(digest: bytes, rows: int, grid: tuple, blob: bytes):
    global _embed_cache_bytes
    if _CACHE_CAP_BYTES <= 0 or len(blob) > _CACHE_MAX_ENTRY:
        return
    if _mem_avail_mib() < _CACHE_MIN_AVAIL_MIB:
        _embed_cache.clear()
        _embed_cache_bytes = 0
        return
    if digest in _embed_cache:
        _embed_cache.move_to_end(digest)
        return
    while _embed_cache and _embed_cache_bytes + len(blob) > _CACHE_CAP_BYTES:
        _, (_, _, old) = _embed_cache.popitem(last=False)
        _embed_cache_bytes -= len(old)
    _embed_cache[digest] = (rows, grid, blob)
    _embed_cache_bytes += len(blob)


def measure_cpu_with_recovery(raw: bytes):
    """Keep the original bytes as the cache key and retry only a truncated JPEG."""
    try:
        return measure_cpu(raw)
    except OSError as exc:
        if not str(exc).startswith("image file is truncated"):
            raise
        if os.getenv("VISION_RECOVER_TRUNCATED_JPEG", "1") != "1":
            raise
        png = recover_truncated_jpeg(raw)
        if png is None:
            raise
        log("recovered truncated JPEG via isolated Pillow subprocess (%d -> %d B PNG)" % (len(raw), len(png)))
        return measure_cpu(png)


def handle(req):
    recs = req.get("images") or []
    if not recs or len(recs) > a.max_images:
        raise ValueError("between 1 and %d images per request" % a.max_images)
    limit, total = row_limit(req), 0
    out, blobs = [], []
    ran_gpu = False
    try:
        for k, r in enumerate(recs, 1):
            t0 = time.time()
            raw = fetch(r)
            h = hashlib.sha256(raw).digest()
            hit = _embed_cache.get(h) if _CACHE_CAP_BYTES > 0 else None
            if hit is not None:
                _embed_cache.move_to_end(h)
                rows, g, blob = hit
                total += rows
                if total > limit:
                    raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                      % (limit, k, len(recs), total))
                ms = 1e3 * (time.time() - t0)
                blobs.append(blob)
                out.append({"rows": rows, "hash": int.from_bytes(h[:8], "little"), "grid": g, "ms": round(ms, 1),
                            "bytes": len(raw), "cached": True})
                log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows) CACHED in {ms:.1f} ms")
                continue
            ran_gpu = True
            patches, types, grid = measure_cpu_with_recovery(raw)
            total += types.numel()
            if total > limit:
                raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                  % (limit, k, len(recs), total))
            blob, rows, g = _run_on_cuda(_encode_in_worker, patches, types, grid)
            assert rows == types.numel(), (rows, types.numel())
            ms = 1e3 * (time.time() - t0)
            _cache_put(h, rows, g, blob)
            blobs.append(blob)
            del patches, types
            out.append({"rows": rows, "hash": int.from_bytes(h[:8], "little"), "grid": g, "ms": round(ms, 1),
                        "bytes": len(raw)})
            log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows) in {ms:.0f} ms")
    finally:
        if ran_gpu:
            _run_on_cuda(_cleanup_in_worker, False)
    return out, blobs


def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(min(1 << 20, n - len(b)))
        if not c:
            raise ConnectionError("closed")
        b += c
    return bytes(b)


class H(socketserver.BaseRequestHandler):
    def handle(self):
        global _last
        s = self.request
        while True:
            try:
                (n,) = struct.unpack("<I", recv_exact(s, 4))
            except ConnectionError:
                return
            if n > (256 << 20):
                return
            blobs = []
            try:
                req = json.loads(recv_exact(s, n))
                if "videos" in req:
                    try:
                        hdr = {"ok": True, "videos": decode_videos(req)}
                    except MediaError:
                        raise
                    except Exception as e:  # noqa: BLE001
                        log("video error:", repr(e))
                        raise MediaError("the video could not be processed") from e
                else:
                    imgs, blobs = handle(req)
                    hdr = {"ok": True, "images": imgs}
            except Exception as e:  # noqa: BLE001
                log("error:", repr(e))
                hdr, blobs = {"ok": False, "error": str(e)[:500]}, []
                if isinstance(e, TooManyRows):
                    hdr["code"] = "too_many_rows"
            _last = time.time()
            j = json.dumps(hdr).encode()
            total_len = sum(len(b) for b in blobs)
            s.sendall(struct.pack("<I", len(j)) + j + struct.pack("<Q", total_len))
            for b in blobs:
                s.sendall(memoryview(b))
            del blobs, j


class S(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def unloader():
    while a.idle_unload_s > 0:
        time.sleep(30)
        if time.time() - _last > a.idle_unload_s:
            def _maybe_unload():
                has_any = (_model is not None) or (_streamer is not None and _streamer._resident)
                if has_any and time.time() - _last > a.idle_unload_s:
                    _cleanup_in_worker(True)
                    log("idle: weights unloaded")
            _run_on_cuda(_maybe_unload)


if __name__ == "__main__":
    # Initialize CUDA primary context ONCE on the permanent worker thread before the main LLM allocates 109 GiB.
    dev = _run_on_cuda(_pick_device_in_worker)
    mode = "streaming" if _STREAM_MODE else "resident"
    log(f"initialized device={dev} mode={mode} tile={_ALIGNER_TILE}")
    if os.environ.get("VISION_PRELOAD", "0") == "1":
        if _STREAM_MODE:
            _run_on_cuda(lambda: _get_streamer_in_worker())
        else:
            _run_on_cuda(_load_full_in_worker)
    threading.Thread(target=unloader, daemon=True).start()
    srv = S((a.host, a.port), H)
    log(f"listening on {a.host}:{a.port}")
    srv.serve_forever()
