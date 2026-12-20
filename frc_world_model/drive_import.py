"""Read-only DriveV1 WPILOG importer. One observation before each accepted body command."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import date, timedelta
import hashlib
import json
import math
from pathlib import Path

from .converter import COMMAND_LAYOUT, EGO_LAYOUT
from .data import LOCAL_SCHEMA_VERSION, canonical_hash

STEP_US = 20_000
TOPIC = "/RealOutputs/WorldModel/DriveV1"
METADATA = {"robot_id", "map_id", "frame_id", "calibration_id", "geometry_revision",
            "configuration_revision", "session_id", "day"}
LAYOUTS = {k: canonical_hash(asdict(v)) for k, v in
           (("state", EGO_LAYOUT), ("action", COMMAND_LAYOUT))}


def read_rows(path):
    from wpiutil.log import DataLogReader
    reader = DataLogReader(str(path))
    if not reader.isValid():
        raise ValueError(f"invalid WPILOG: {path}")
    active = None
    found = False
    for record in reader:
        if record.isStart():
            info = record.getStartData()
            if info.name == TOPIC:
                if active is not None or info.type != "double[]":
                    raise ValueError("ambiguous DriveV1 channel")
                active = info.entry
            elif info.entry == active:
                raise ValueError("unexpected DriveV1 channel replacement")
        elif record.isFinish() and record.getFinishEntry() == active:
            active = None
        elif not record.isControl() and record.getEntry() == active:
            found = True
            yield tuple(record.getDoubleArray())
    if not found:
        raise ValueError(f"no {TOPIC} in {path}")


def convert(rows, metadata, source_hash, *, simulated, jitter_us=0, age_us=0):
    """Model time indexes consecutive command intervals, never WPILOG arrival time.

    Jitter is bounded per step AND relative to segment origin. Elapsed FPGA times
    are preserved so the nominal fixed-step approximation is independently auditable.
    """
    if (set(metadata) != METADATA or any(not isinstance(v, str) or not v.strip()
                                         for v in metadata.values())
            or date.fromisoformat(metadata["day"]).isoformat() != metadata["day"]):
        raise ValueError("complete session, day and drivetrain identity required")
    if (type(simulated) is not bool or type(age_us) is not int or not 0 <= age_us < STEP_US
            or type(jitter_us) is not int or not 0 <= jitter_us < STEP_US // 2):
        raise ValueError("require age under one tick and jitter under half a tick")
    if simulated and (age_us or jitter_us):
        raise ValueError("simulation fixture uses exact timing")
    counts = Counter()
    result = []
    prior = None
    for row in rows:
        counts["read"] += 1
        if (len(row) != 17 or not all(type(v) in (int, float) and math.isfinite(v) for v in row)
                or not all(0 <= v < 2**53 and int(v) == v for v in row[:7])
                or row[5] not in (0, 1) or row[6] not in (0, 1) or not 0 < row[16] <= 1):
            raise ValueError(f"invalid DriveV1 row {counts['read']}")
        seq, accepted, capture, reset, correction, gyro, sim = map(int, row[:7])
        if bool(sim) != simulated:
            raise ValueError("DriveV1 simulation flag disagrees with source profile")
        if not 0 <= accepted - capture <= age_us or (not simulated and not gyro):
            counts["rejected_age_or_gyro"] += 1
            prior = None
            continue
        if prior is not None:
            if (seq != prior[0] + 1 or (reset, correction, gyro) != prior[3:6]
                    or capture <= prior[2]):
                counts["sequence_or_estimator_boundary"] += 1
                prior = None
            elif (abs(accepted - prior[1] - STEP_US) > jitter_us
                  or abs(accepted - first - (index + 1)*STEP_US) > jitter_us):
                counts["timing_boundary"] += 1
                prior = None
        if prior is None:
            counts["segments"] += 1
            first, index = accepted, 0
        else:
            index += 1
        tick = (index + 1) * STEP_US
        identity = {k: v for k, v in metadata.items() if k not in ("session_id", "day")}
        identity.update(source_id="DriveV1", source_epoch=source_hash,
                        reset_epoch=f"{reset}-{counts['segments']}", localization_revision=str(correction),
                        sync_mapping_revision=f"command-tick-v1-{jitter_us}-{age_us}",
                        clock_domain="nominal-command-tick-ns")
        prefix = f"{source_hash}-{counts['read']}"
        error = abs(accepted - first - index*STEP_US)
        counts["max_grid_error_us"] = max(counts["max_grid_error_us"], error)
        counts["max_state_age_us"] = max(counts["max_state_age_us"], accepted-capture)
        common = dict(schema_version=LOCAL_SCHEMA_VERSION, session_id=metadata["session_id"],
                      day=metadata["day"], identity=identity, time_sync_valid=True,
                      time_sync_error_ns=error*1000, time_sync_limit_ns=jitter_us*1000,
                      wire_provenance=dict(sequence=seq, odometry_fpga_us=capture,
                                           accepted_fpga_us=accepted, gyro=bool(gyro)))
        if prior is not None:
            # The previous accepted interval is closed only by the next consecutive row.
            result.append(dict(**pending, interval_end_ns=tick*1000))
            counts["commands"] += 1
        result.append(dict(**common, record_id=prefix+"-state", kind="state", layout_hash=LAYOUTS["state"],
                           state_time_ns=tick*1000, capture_time_ns=(tick-accepted+capture)*1000,
                           input_causal=True, values=list(row[7:13]), valid=[True]*6,
                           label_provenance="synthetic_fixture" if simulated else "fused_estimate"))
        pending = dict(**common, record_id=prefix+"-action", kind="action", layout_hash=LAYOUTS["action"],
                       accepted_time_ns=tick*1000, accepted=True, values=list(row[13:16]), valid=[True]*3,
                       execution={"wheel_desaturation": row[16], "applied_twist_measured": False})
        prior = (seq, accepted, capture, reset, correction, gyro)
    counts["terminal_commands_excluded"] = counts["segments"]
    if not counts["commands"]:
        raise ValueError("no consecutive usable drive intervals")
    return result, dict(counts)


def simulated_sources(root):
    kitbot = sorted(root.glob("kitbot-sim-*.wpilog"))
    rebuilt = sorted(root.glob("sim-*.wpilog"))
    stress = sorted(root.glob("kitbot-stress-*.wpilog"))
    if sum(map(bool, (kitbot, rebuilt, stress))) > 1:
        raise ValueError("use one simulator per import")
    paths = kitbot or rebuilt or stress
    # Keep unseen abrupt switching profiles separate from the smooth training series.
    base = date(2001 if stress else 2000, 1, 1)
    if set(paths) != set(root.glob("*.wpilog")):
        raise ValueError("unexpected log in simulation directory")
    for i, path in enumerate(paths):
        # Artificial day groups for partition testing only. Never used for physical logs.
        yield path, dict(robot_id="Kitbot-sim" if kitbot or stress else "Rebuilt-sim", map_id="home-sim", frame_id="LOCAL_NWU",
                         calibration_id="simulation", geometry_revision="TunerConstants-sim",
                         configuration_revision="ModuleIOSim-v1", session_id=path.stem,
                         day=(base + timedelta(days=i)).isoformat())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--simulation", type=Path, help="HomeDriveTest or HomeSwerveTest output directory")
    group.add_argument("--sessions", type=Path, help="JSON list of WPILOG paths and measured metadata")
    parser.add_argument("--jitter-us", type=int, default=0)
    parser.add_argument("--age-us", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    sim = args.simulation is not None
    if sim:
        sources = list(simulated_sources(args.simulation))
    else:
        sources = [(args.sessions.parent / item["path"], item["metadata"])
                   for item in json.loads(args.sessions.read_text())]
    if not sources:
        parser.error("no input logs")
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = {}
    with (args.output / "drive.jsonl.partial").open("x") as out:
        for path, meta in sources:
            with path.open("rb") as src:
                digest = hashlib.file_digest(src, "sha256").hexdigest()
            if digest in summaries:
                raise ValueError("duplicate WPILOG")
            records, counts = convert(read_rows(path), meta, digest, simulated=sim,
                                      jitter_us=args.jitter_us, age_us=args.age_us)
            summaries[digest] = dict(source=str(path.resolve()), metadata=meta, counts=counts)
            for record in records:
                out.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    report = dict(simulated=sim, jitter_us=args.jitter_us, age_us=args.age_us, logs=summaries)
    (args.output / "sources.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "drive.jsonl.partial").rename(args.output / "drive.jsonl")
    print(f"Imported {len(summaries)} logs. Simulated = {sim}. See {args.output}/sources.json")


if __name__ == "__main__":
    main()
