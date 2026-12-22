"""Launch the isolated one-minute Kitbot test over SSH using only the standard library."""

import argparse
import io
import json
import os
import re
import shlex
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

# The board already has both models. Only the test driver travels over SSH.
REMOTE = """set -eu
umask 077
cd /opt/1086-world
tmp=$(mktemp -d)
trap 'rm -f "$tmp/driver.zip"; rmdir "$tmp"' EXIT
cat >"$tmp/driver.zip"
sha256sum --check --quiet SHA256SUMS
export NO_PROXY='*' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/vendor:$PWD/python:$tmp/driver.zip"
timeout -k 3 85 taskset -c 4,5 uclampset -m 896 -- /usr/bin/python3 -m tools.bench_nt_pair \\
    --package model --cuda-library libforecast.so --seconds 60 --traffic --preview-port 15837 --idle-only
"""


def check_idle(state):
    if not (
        state.get("connected") is False
        and state.get("simulation") is False
        and state.get("shadow_only") is True
        and state.get("influences_commands") is False
        and state.get("reason") == "waiting for NT4"
        and state.get("vision", {}).get("connected") is False
    ):
        raise RuntimeError(
            "Bench only. Disconnect from team NT before running this test."
        )


def driver():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("tools/__init__.py", "")
        for name in ("bench_pair.py", "bench_nt_pair.py", "bench_laptop.py"):
            bundle.write(Path(__file__).with_name(name), "tools/" + name)
    return buffer.getvalue()


def command(target, alias):
    if not re.fullmatch(r"[\w][\w.-]*@[a-zA-Z0-9][\w.-]*", target, re.ASCII):
        raise ValueError("Expected user@hostname or user@IPv4")
    cmd = [
        "ssh",
        "-T",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ControlMaster=no",
        "-o",
        "ControlPath=none",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        "-L",
        "127.0.0.1:16837:127.0.0.1:15837",
    ]
    if alias:
        if not re.fullmatch(r"[a-zA-Z0-9][\w.-]*", alias, re.ASCII):
            raise ValueError("Invalid host key alias")
        cmd += ["-o", "HostKeyAlias=" + alias]
    return cmd + [target, "bash -c " + shlex.quote(REMOTE)]


def preview(finished, show, ready):
    base = "http://127.0.0.1:16837/"
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while not finished.wait(0.5):
        try:
            with local.open(base + "api/status", timeout=1) as response:
                state = json.load(response)
        except (OSError, ValueError):
            continue
        if (
            state.get("simulation") is True
            and state.get("shadow_only") is True
            and state.get("influences_commands") is False
            and state.get("forecast")
        ):
            ready.set()
            print("Simulated motion preview   " + base, flush=True)
            if show:
                webbrowser.open(base)
            return


def report(data):
    if not (
        data.get("simulated_drive")
        and data.get("simulated_stereo")
        and data.get("expired_after_silence")
        and data.get("disconnected")
        and data.get("backend") == "cuda-graph"
    ):
        raise ValueError("Incomplete simulation or disconnect check")
    c = data["counters"]
    frame, step = data["vision"]["latency_ms"], data["wm"]["processing"]
    if not (frame["count"] > 0 and step["count"] == c["attempts"] > 0):
        raise ValueError("Missing camera frames or motion attempts")
    rows = [
        f"Live camera    {data['vision_fps']:.2f} FPS     {data['reader_skips']} skipped",
        f"Simulated drive    {c['received']} / {data['sent']} rows received",
        f"Two simulated opponents    {data['two_tracks']} / {c['attempts']} forecasts",
        "",
        "Processing time         median      p95       p99      peak    at least 15 ms",
    ]
    for name, series in (("Vision", frame), ("Motion with traffic", step)):
        times = "".join(f"{n:9.2f}" for n in series["p50_p95_p99_max"])
        rows.append(
            f"{name:21}{times}    {series['at_least_15ms']} / {series['count']}"
        )
    rows += [
        "",
        "Times in ms. Separate pipelines. No robot or radio timing in this test.",
    ]
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", default=os.getenv("KITBOT_SSH_TARGET"))
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--out", type=Path, default=Path.home() / "Downloads")
    args = parser.parse_args()
    cmd = command(
        args.target or input("Jetson user@address > ").strip(),
        os.getenv("KITBOT_HOST_KEY_ALIAS"),
    )
    print(
        "Bench only. One live camera and simulated motion for 60 seconds.", flush=True
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 16837))
    ready, finished = threading.Event(), threading.Event()
    browser = threading.Thread(
        target=preview, args=(finished, not args.no_browser, ready), daemon=True
    )
    browser.start()
    try:
        run = subprocess.run(
            cmd, check=False, input=driver(), stdout=subprocess.PIPE, timeout=180
        )
    finally:
        finished.set()
        browser.join(2)
    if run.returncode:
        raise SystemExit(
            "Bench run stopped. Check the connection, idle services and camera."
        )
    data = json.loads(run.stdout)
    data.pop("example", None)
    text = report(data)
    args.out.mkdir(parents=True, exist_ok=True)
    folder = Path(
        tempfile.mkdtemp(
            prefix=time.strftime("1086-bench-%Y%m%d-%H%M%S-"), dir=args.out
        )
    )
    (folder / "timings.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    (folder / "summary.txt").write_text(text + "\n")
    print("\n" + text + "\n\nSaved to " + str(folder))
    if not ready.is_set():
        raise SystemExit("Timing saved. The live preview could not be verified.")


if __name__ == "__main__":
    main()
