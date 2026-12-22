"""Stage a private, offline shadow runtime. Does not modify the host or start daemons."""

import argparse
import json
import re
import shutil
import zipfile
from hashlib import sha256
from pathlib import Path

from frc_world_model.jetson_shadow import ARTIFACTS, hashes

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy/jetson"
MODULES = (
    "__init__",
    "jetson_shadow",
    "drive_transfer",
    "forecast_cuda",
    "jetson_runtime",
    "bindings",
    "vision_inbox",
    "vision_nt4",
    "traffic",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage(out, package, library, wheels, network, user):
    if not re.fullmatch("[a-z_][a-z0-9_-]{0,30}", user) or user == "root":
        raise ValueError("Choose a non-root service account")
    if hashes(package) != json.loads((package / "checksums.json").read_text()):
        raise ValueError("Incomplete or changed model")
    header = library.read_bytes()[:20]
    if header[:6] != b"\x7fELF\x02\x01" or header[16:20] != b"\x03\0\xb7\0":
        raise ValueError("Expected a 64-bit AArch64 shared library")
    out.mkdir(exist_ok=False, parents=True)
    dst = out / "opt/1086-world"
    module = dst / "frc_world_model"
    module.mkdir(parents=True)
    for file in [*(m + ".py" for m in MODULES), "jetson.html"]:
        shutil.copyfile(ROOT / "frc_world_model" / file, module / file)
    contract = "_contracts/custom-vision-schema2"
    shutil.copytree(
        ROOT / "frc_world_model" / contract,
        module / contract,
        ignore=shutil.ignore_patterns(".*"),
    )
    (dst / "model").mkdir()
    for file in (*ARTIFACTS, "checksums.json"):
        shutil.copyfile(package / file, dst / "model" / file)
    shutil.copyfile(library, dst / "libforecast.so")
    shutil.copyfile(DEPLOY / "start", dst / "start")
    for source, manifest in [(wheels, "wheels.sha256"), (network, "nt-wheels.sha256")]:
        for row in (DEPLOY / manifest).read_text().splitlines():
            want, name = row.split()
            wheel = source / name
            if digest(wheel) != want:
                raise ValueError("Wheel changed: " + name)
            target = (
                "vendor" if name.startswith(("robotpy_", "pyntcore-")) else "python"
            )
            with zipfile.ZipFile(wheel) as z:
                z.extractall(dst / target)
    service = out / "etc/systemd/system/world-model.service"
    service.parent.mkdir(parents=True)
    service.write_text(
        (DEPLOY / "world-model.service.in").read_text().replace("@USER@", user)
    )
    files = sorted(p for p in dst.rglob("*") if p.is_file())
    (dst / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(dst)}\n" for p in files)
    )
    for p in out.rglob("*"):
        p.chmod(0o755 if p.is_dir() or p == dst / "start" else 0o644)
    return dst


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--package", type=Path, default=Path("build/cuda"))
    p.add_argument("--library", type=Path, default=Path("build/libforecast.so"))
    p.add_argument("--wheels", type=Path, default=Path("build/armwheels"))
    p.add_argument(
        "--network", type=Path, default=Path("../Custom-Vision/build/orin-sd/wheels")
    )
    p.add_argument("--user", default="cv1086")
    print(stage(**vars(p.parse_args())))
