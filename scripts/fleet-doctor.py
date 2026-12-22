#!/usr/bin/env python3
"""Read-only 2-Spark fleet health & consistency doctor for DeepSeek-V4.1-Flash-1214 (TensorFold TP=2).

Checks both ranks (local + WORKER from scripts/local.sh) for:
  - Container running state, image ID, and normalized TF_DSV41_* numerical env consistency
  - Kernel release & runtime page size consistency
  - Unified-memory headroom (MemAvailable, PSI)
  - GPU thermal / clock / power / throttle state (nvidia-smi)
  - InfiniBand/RoCE link state, rate, and hw error counters
  - Clock skew across both Sparks
  - Weight/Engram file extent fragmentation (read-only filefrag)
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

NODE_PROBE = r"""
import glob, hashlib, json, os, platform, shutil, subprocess, sys, time

container = sys.argv[1]
out = {
    "host": platform.node(),
    "ts": time.time(),
    "kernel": platform.release(),
    "page_size": os.sysconf("SC_PAGE_SIZE"),
}

# Memory
mem = {}
try:
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"):
                mem[k] = int(v.strip().split()[0]) * 1024
except Exception as e:
    mem["error"] = str(e)
out["memory"] = mem

# PSI memory
try:
    with open("/proc/pressure/memory") as f:
        out["psi_memory"] = f.read().strip()
except Exception:
    out["psi_memory"] = None

# Live TensorFold container & normalized numerical env
eng = {"running": False, "container": container}
try:
    r = subprocess.run(["docker", "inspect", container], capture_output=True, text=True, timeout=10)
    if r.returncode == 0 and r.stdout.strip():
        info = json.loads(r.stdout)[0]
        running = bool(info.get("State", {}).get("Running"))
        env_map = {}
        for item in info.get("Config", {}).get("Env") or []:
            if "=" not in item:
                continue
            k, v = item.split("=", 1)
            if (k.startswith("TF_DSV41_") and "ADDR" not in k and "DIR" not in k
                    and "CACHE" not in k and "ASSETS" not in k and "PREPARED" not in k
                    and "SESSION_DISK" not in k):
                env_map[k] = v
        env_canon = json.dumps(env_map, sort_keys=True)
        bin_sha = ""
        if running:
            rb = subprocess.run(
                ["docker", "exec", container, "sh", "-c", "sha256sum $(command -v tensorfold-dsv41 || command -v tf-dsv41)"],
                capture_output=True, text=True, timeout=10,
            )
            if rb.returncode == 0 and rb.stdout.strip():
                bin_sha = rb.stdout.strip().split()[0][:16]
        eng = {
            "running": running,
            "container": container,
            "image": info.get("Config", {}).get("Image", ""),
            "bin_sha256": bin_sha,
            "num_env_sha256": hashlib.sha256(env_canon.encode()).hexdigest()[:16],
            "num_env": env_map,
        }
except Exception as e:
    eng["error"] = str(e)
out["engine"] = eng

# GPU telemetry
gpu = {}
try:
    q = "name,temperature.gpu,power.draw,clocks.current.graphics,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown"
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=5)
    if r.returncode == 0 and r.stdout.strip():
        parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
        gpu = {
            "name": parts[0] if len(parts) > 0 else "",
            "temp_c": parts[1] if len(parts) > 1 else "",
            "power_w": parts[2] if len(parts) > 2 else "",
            "gfx_mhz": parts[3] if len(parts) > 3 else "",
            "hw_thermal_throttle": parts[4] if len(parts) > 4 else "",
            "sw_thermal_throttle": parts[5] if len(parts) > 5 else "",
        }
except Exception as e:
    gpu["error"] = str(e)
out["gpu"] = gpu

# InfiniBand / RoCE links & error counters
nics = []
for port_dir in sorted(glob.glob("/sys/class/infiniband/*/ports/*")):
    dev = port_dir.split("/")[4]
    port = port_dir.split("/")[6]
    def rd(p):
        try:
            return open(p).read().strip()
        except Exception:
            return ""
    state = rd(f"{port_dir}/state")
    rate = rd(f"{port_dir}/rate")
    active_mtu = rd(f"{port_dir}/active_mtu")
    errs = {}
    for cdir in ("counters", "hw_counters"):
        for cname in ("port_rcv_errors", "port_xmit_discards", "symbol_error",
                      "rx_crc_errors", "out_of_sequence", "packet_seq_err",
                      "rnr_nak_retry_err", "local_ack_timeout_err"):
            val = rd(f"{port_dir}/{cdir}/{cname}")
            if val and val.isdigit() and int(val) > 0:
                errs[cname] = int(val)
    nics.append({"dev": dev, "port": port, "state": state, "rate": rate, "active_mtu": active_mtu, "nonzero_errors": errs})
out["roce"] = nics

# Weight / Engram extent check (read-only filefrag)
extents = []
if shutil.which("filefrag"):
    home = os.path.expanduser("~")
    for pat in (f"{home}/.cache/dsv41-tensorfold/engram-*/*.bin", f"{home}/.cache/dsv41-tensorfold/engram-*/*.engram"):
        for fp in sorted(glob.glob(pat))[:4]:
            try:
                r = subprocess.run(["filefrag", fp], capture_output=True, text=True, timeout=5)
                if r.returncode == 0:
                    extents.append(r.stdout.strip())
            except Exception:
                pass
out["extents"] = extents
out["ts_end"] = time.time()
print(json.dumps(out))
"""


def parse_config():
    worker = ""
    container = "dsv41-1017-exl3-tf"
    for fname in ("scripts/config.sh", "scripts/local.sh"):
        p = ROOT / fname
        if not p.exists():
            continue
        text = p.read_text()
        m = re.search(r"^\s*WORKER=([^\s#]+)", text, re.M)
        if m:
            v = m.group(1).strip("'\"")
            if v and not v.startswith("$"):
                worker = v
        m2 = re.search(r'^\s*CONTAINER_NAME="\$\{CONTAINER_NAME:-([^}]+)\}"|^\s*CONTAINER_NAME=([^\s#]+)', text, re.M)
        if m2:
            v2 = (m2.group(1) or m2.group(2)).strip("'\"")
            if v2 and not v2.startswith("$"):
                container = v2
    worker = os.environ.get("WORKER", worker)
    container = os.environ.get("CONTAINER_NAME", container)
    return worker, container


def probe_node(host, container):
    t0 = time.time()
    try:
        if host == "local":
            r = subprocess.run([sys.executable, "-c", NODE_PROBE, container], capture_output=True, text=True, timeout=20)
        else:
            r = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, "python3", "-", container],
                input=NODE_PROBE, capture_output=True, text=True, timeout=25,
            )
    except subprocess.TimeoutExpired as exc:
        return {"target": host, "ok": False, "error": f"timed out after {exc.timeout}s"}
    t1 = time.time()
    if r.returncode != 0:
        return {"target": host, "ok": False, "error": r.stderr.strip() or f"rc={r.returncode}"}
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError as exc:
        return {"target": host, "ok": False, "error": f"invalid probe JSON: {exc}"}
    data["target"] = host
    data["ok"] = True
    data["rtt_ms"] = round((t1 - t0) * 1000, 1)
    ts_start = data["ts"]
    ts_end = data.pop("ts_end", ts_start)
    # Compare remote midpoint against host midpoint so asymmetric probe duration cancels out.
    data["clock_offset_s"] = round(0.5 * (ts_start + ts_end) - 0.5 * (t0 + t1), 3)
    return data


def main():
    ap = argparse.ArgumentParser(description="2-Spark read-only fleet health doctor")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--min-avail-gib", type=float, default=2.0)
    ap.add_argument("--max-skew-s", type=float, default=5.0, help="Maximum clock skew across ranks (s)")
    args = ap.parse_args()

    worker, container = parse_config()
    targets = ["local"] + ([worker] if worker else [])
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(lambda h: probe_node(h, container), targets))

    issues = []
    if len(results) < 2:
        issues.append("WORKER not configured in scripts/local.sh")
    for r in results:
        if not r.get("ok"):
            issues.append(f"{r['target']}: unreachable ({r.get('error')})")
            continue
        avail_gib = r["memory"].get("MemAvailable", 0) / (1024 ** 3)
        if avail_gib < args.min_avail_gib:
            issues.append(f"{r['host']}: MemAvailable {avail_gib:.2f} GiB < {args.min_avail_gib} GiB")
        if not r["engine"].get("running"):
            issues.append(f"{r['host']}: container {container} not running")
        if r["gpu"].get("hw_thermal_throttle") == "Active":
            issues.append(f"{r['host']}: GPU hw thermal throttling active")

    ok_nodes = [r for r in results if r.get("ok")]
    if len(ok_nodes) >= 2:
        if len({r["kernel"] for r in ok_nodes}) > 1:
            issues.append("kernel mismatch: " + ", ".join(f"{r['host']}={r['kernel']}" for r in ok_nodes))
        if len({r["page_size"] for r in ok_nodes}) > 1:
            issues.append("page_size mismatch across ranks")
        if all(r["engine"].get("running") for r in ok_nodes):
            if len({r["engine"].get("image") for r in ok_nodes}) > 1:
                issues.append("container image tag mismatch across ranks")
            if len({r["engine"].get("bin_sha256") for r in ok_nodes}) > 1:
                issues.append("tensorfold-dsv41 binary SHA-256 mismatch across ranks")
            if len({r["engine"].get("num_env_sha256") for r in ok_nodes}) > 1:
                issues.append("TF_DSV41_* numerical env mismatch across ranks")
        skew = abs(ok_nodes[0]["clock_offset_s"] - ok_nodes[1]["clock_offset_s"])
        if skew > args.max_skew_s:
            issues.append(f"clock skew {skew:.3f}s > {args.max_skew_s}s")
        mtus = [
            {n["active_mtu"] for n in r["roce"] if "ACTIVE" in n["state"] and n.get("active_mtu")}
            for r in ok_nodes
        ]
        if all(mtus) and mtus[0] != mtus[1]:
            issues.append(f"active RoCE MTU mismatch: {ok_nodes[0]['host']}={sorted(mtus[0])} vs {ok_nodes[1]['host']}={sorted(mtus[1])}")

    report = {"ok": len(issues) == 0, "issues": issues, "nodes": results}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=== 2x DGX SPARK FLEET DOCTOR ===")
        for r in results:
            if not r.get("ok"):
                print(f"  [FAIL] {r['target']}: {r.get('error')}")
                continue
            avail = r["memory"].get("MemAvailable", 0) / (1024 ** 3)
            tot = r["memory"].get("MemTotal", 0) / (1024 ** 3)
            eng = r["engine"]
            gpu = r["gpu"]
            up_roce = [f"{n['dev']}:{n['rate']}" for n in r["roce"] if "ACTIVE" in n["state"]]
            print(
                f"  [{'OK' if eng.get('running') else 'DOWN'}] {r['host']:10s} "
                f"mem={avail:5.2f}/{tot:5.1f}GiB  gpu={gpu.get('temp_c','?')}C/{gpu.get('gfx_mhz','?')}MHz  "
                f"env={eng.get('num_env_sha256','-')}  roce={','.join(up_roce) or 'none'}"
            )
        if issues:
            print("ISSUES:")
            for i in issues:
                print(f"  - {i}")
        else:
            print("PASS: both Sparks healthy and consistent.")
    sys.exit(0 if not issues else 1)


if __name__ == "__main__":
    main()
