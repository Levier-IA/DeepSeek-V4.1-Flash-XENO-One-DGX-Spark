#!/usr/bin/env python3
"""Lightweight pure-stdlib TCP proxy for DeepSeek-V4.1 vision_encoder.py.

Keeps idle memory at ~15 MiB (0 MiB GPU) by spawning vision_encoder.py on
first image/video request and terminating the worker after --idle-unload-s
seconds of inactivity (reclaiming PyTorch heap + CUDA context completely).

Wire protocol (identical to vision_encoder.py):
  request:  <u32 len><json bytes>
  response: <u32 hdr_len><json bytes><u64 data_len><raw bytes>
"""
import argparse
import os
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time

p = argparse.ArgumentParser()
p.add_argument("--model", default="/model")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=18950)
p.add_argument("--worker-port", type=int, default=0)
p.add_argument("--max-images", type=int, default=50)
p.add_argument("--max-rows", type=int, default=40000)
p.add_argument("--max-bytes", type=int, default=32 << 20)
p.add_argument("--max-video-bytes", type=int, default=128 << 20)
p.add_argument("--video-timeout-s", type=float, default=60)
p.add_argument("--idle-unload-s", type=float, default=60)
a = p.parse_args()

WORKER_PORT = a.worker_port or (a.port + 1)
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision_encoder.py")

_lock = threading.Lock()
_worker = None
_inflight = 0
_last_used = 0.0
_stopping = False


def log(*args):
    print(time.strftime("%H:%M:%S"), "[vision-proxy]", *args, flush=True)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


def send_all_stream(src, dst, n):
    rem = n
    while rem > 0:
        chunk = src.recv(min(1 << 20, rem))
        if not chunk:
            raise ConnectionError("worker closed mid-payload")
        dst.sendall(chunk)
        rem -= len(chunk)


def stop_worker_locked(reason="idle"):
    global _worker
    proc = _worker
    if proc is None:
        return
    _worker = None
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    log(f"{reason}: vision worker exited (pid={proc.pid})")


def ensure_worker():
    global _worker
    with _lock:
        if _worker is not None and _worker.poll() is None:
            proc = _worker
        else:
            cmd = [
                sys.executable,
                WORKER_SCRIPT,
                "--model", a.model,
                "--host", "127.0.0.1",
                "--port", str(WORKER_PORT),
                "--max-images", str(a.max_images),
                "--max-rows", str(a.max_rows),
                "--max-bytes", str(a.max_bytes),
                "--max-video-bytes", str(a.max_video_bytes),
                "--video-timeout-s", str(a.video_timeout_s),
                "--idle-unload-s", "0",
            ]
            env = os.environ.copy()
            env["VISION_PRELOAD"] = "0"
            log(f"spawning vision worker on 127.0.0.1:{WORKER_PORT}")
            proc = subprocess.Popen(cmd, env=env)
            _worker = proc

    deadline = time.time() + 120.0
    while time.time() < deadline:
        if proc.poll() is not None:
            with _lock:
                if _worker is proc:
                    _worker = None
            raise RuntimeError(f"vision worker exited prematurely (code {proc.returncode})")
        try:
            with socket.create_connection(("127.0.0.1", WORKER_PORT), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    with _lock:
        if _worker is proc:
            stop_worker_locked("startup-timeout")
    raise RuntimeError("vision worker failed to listen within 120s")


def reaper():
    while not _stopping:
        time.sleep(5)
        if a.idle_unload_s <= 0:
            continue
        with _lock:
            if _worker is not None and _inflight == 0 and (time.time() - _last_used) > a.idle_unload_s:
                stop_worker_locked(f"idle>{int(a.idle_unload_s)}s")


class ProxyHandler(socketserver.BaseRequestHandler):
    def handle(self):
        global _inflight, _last_used
        cli = self.request
        while True:
            try:
                raw_len = recv_exact(cli, 4)
            except ConnectionError:
                return
            (n,) = struct.unpack("<I", raw_len)
            if n > (256 << 20):
                return
            try:
                req_body = recv_exact(cli, n)
            except ConnectionError:
                return

            with _lock:
                _inflight += 1
                _last_used = time.time()
            try:
                ensure_worker()
                with socket.create_connection(("127.0.0.1", WORKER_PORT), timeout=300) as wk:
                    wk.sendall(raw_len + req_body)
                    hdr_len_b = recv_exact(wk, 4)
                    (hdr_len,) = struct.unpack("<I", hdr_len_b)
                    hdr_b = recv_exact(wk, hdr_len)
                    data_len_b = recv_exact(wk, 8)
                    (data_len,) = struct.unpack("<Q", data_len_b)
                    cli.sendall(hdr_len_b + hdr_b + data_len_b)
                    if data_len > 0:
                        send_all_stream(wk, cli, data_len)
            except Exception as e:
                import json
                log("proxy error:", repr(e))
                err = json.dumps({"ok": False, "error": f"vision proxy: {str(e)[:400]}"}).encode()
                try:
                    cli.sendall(struct.pack("<I", len(err)) + err + struct.pack("<Q", 0))
                except OSError:
                    return
            finally:
                with _lock:
                    _inflight -= 1
                    _last_used = time.time()


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _sig_handler(signum, _frame):
    global _stopping
    _stopping = True
    with _lock:
        stop_worker_locked(f"signal-{signum}")
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)
    threading.Thread(target=reaper, daemon=True).start()
    srv = Server((a.host, a.port), ProxyHandler)
    log(f"listening on {a.host}:{a.port} (on-demand worker on :{WORKER_PORT}, idle exit {int(a.idle_unload_s)}s)")
    srv.serve_forever()
