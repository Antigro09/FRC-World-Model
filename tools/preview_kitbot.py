"""Read the WPILib desktop DriveV1Demo over loopback. Never connects to team NT."""

import argparse
import json
import sys
import time
from pathlib import Path

from frc_world_model.jetson_runtime import connect, dashboard, prepare_process
from frc_world_model.jetson_shadow import WINDOW, Predictor
from tools.bench_pair import summary


def preview(package, cuda_library, timeout):
    model = Predictor(package, cuda_library=cuda_library)
    prepare_process()
    motion, sub = connect(model, loopback_port=15836)
    samples = []
    last = None
    gaps = []
    expired = False
    server = None
    try:
        server = dashboard(motion, 15837)
        print("Simulation at http://127.0.0.1:15837/", file=sys.stderr, flush=True)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            times = motion.poll()
            if times is not None:
                samples.append(times)
                result = motion.latest[1]["forecast"]
                if result is not None:
                    if not result["simulation"] or not result["shadow_only"]:
                        raise RuntimeError("Expected isolated test inputs")
                    if last is not None and result["sequence"] - last > 1:
                        gaps.append(result["sequence"] - last)
                    last = result["sequence"]
            elif motion.connection[0]:
                if (
                    last is not None
                    and motion.latest[1]["reason"] == "drive data expired"
                ):
                    expired = motion.status()["forecast"] is None
                time.sleep(0.001)
            elif last is not None:
                break
            else:
                time.sleep(0.01)
        else:
            raise TimeoutError("Check the Java demo and localhost forwarding")
        final = motion.status()
        if final["connected"] or final["forecast"] is not None:
            raise RuntimeError("Receiver did not invalidate on disconnect")
        if not samples or last is None:
            raise RuntimeError("No usable forecast")
        return {
            "simulation": True,
            "backend": model.backend,
            "counters": final["counters"],
            "expired_before_disconnect": expired,
            "cleared_on_disconnect": True,
            "gaps_after_accepted_forecasts": len(gaps),
            "observed_rebuild_sized_gap": WINDOW + 1 in gaps,
            "ms": {k: summary([r[k] for r in samples]) for k in samples[0]},
        }
    finally:
        if server:
            server.shutdown()
            server.server_close()
        sub.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=Path("build/cuda"))
    parser.add_argument("--cuda-library", type=Path)
    parser.add_argument("--timeout", type=int, default=120)
    print(json.dumps(preview(**vars(parser.parse_args())), indent=2))
