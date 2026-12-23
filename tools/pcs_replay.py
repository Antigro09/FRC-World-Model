"""Build local-only PCS replays. No connection to a robot or external service."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

LABELS = {
    "pcs": "FineTuned",
    "v1": "Previous",
    "base": "ConstantVelocity",
    "original": "FrozenGRU",
}


def examples(test, data):
    """Display field distances as millimetres in the robot frame at the cutoff."""
    frames = []
    for r in data:
        row = r["rows"][-1]
        c, s = np.cos(row[9]), np.sin(row[9])
        transform = np.array([[c, -s], [s, c]])
        paths = {
            k: ((r[k] - row[7:9]) @ transform * 1000).round(4).tolist()
            for k in ["target", *LABELS]
        }
        frames.append(
            {
                "t": round(float(row[1] - test.samples[0, 2]) * 1e-6, 5),
                "speed": round(float(np.linalg.norm(row[10:12])), 4),
                "moving": bool(r["moving"]),
                "paths": paths,
                "error": {
                    k: round(
                        float(np.linalg.norm(r[k][-1] - r["target"][-1])) * 1000, 4
                    )
                    for k in LABELS
                },
            }
        )
    return frames


def telemetry(test):
    s = test.samples[test.samples[:, 9] == 1]
    return np.column_stack(
        (
            s[:, 3] * 1e-6,
            np.linalg.norm(test.drive[:, 13:15], axis=1),
            np.linalg.norm(test.drive[:, 10:12], axis=1),
            s[:, 13],
        )
    )


def _write_series(log, test, data, timeline):
    sample = {int(r["rows"][-1, 0]): r for r in data}

    def entry(name, kind="double"):
        return log.start("/PCS/" + name, kind, "", 1)

    channels = [
        entry(n) for n in ("RunSeconds", "Requested_mps", "Measured_mps", "Battery_V")
    ]
    valid = entry("StrictWindow", "boolean")
    err = {k: entry("Error160ms_mm/" + label) for k, label in LABELS.items()}
    for i, (row, values) in enumerate(zip(test.drive, timeline, strict=True)):
        if i % 256 == 0:
            log.flush()
        ts = 1 + round(float(values[0]) * 1e6)
        for channel, value in zip(channels, values, strict=True):
            log.appendDouble(channel, float(value), ts)
        r = sample.get(int(row[0]))
        log.appendBoolean(valid, r is not None, ts)
        if r is not None:
            for k, channel in err.items():
                delta = r[k][-1] - r["target"][-1]
                log.appendDouble(channel, float(np.linalg.norm(delta) * 1000), ts)
    log.flush()
    return channels, valid, err


def write_scope(dest, test, data):
    """One enable on its original time scale. Sparse errors are samples, never commands."""
    from wpiutil.log import DataLog, DataLogReader

    timeline = telemetry(test)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        log = DataLog(tmp, dest.name, 0.001, "Offline PCS drive replay")

        channels, valid, err = _write_series(log, test, data, timeline)
        # Close the native writer and join its flush thread before reading.
        del log
        draft = Path(tmp) / dest.name
        reader = DataLogReader(str(draft))
        counts = {ch: 0 for ch in [*channels, valid, *err.values()]}
        if not reader.isValid():
            raise ValueError("Invalid derived WPILOG")
        for rec in reader:
            if not rec.isControl():
                counts[rec.getEntry()] += 1
        if any(
            n != (len(data) if k in err.values() else len(timeline))
            for k, n in counts.items()
        ):
            raise ValueError("Incomplete derived WPILOG")
        draft.replace(dest)


def render(out, test, groups, report):
    data = groups["all"]
    index = {int(row["end_tick"]): i for i, row in enumerate(data)}
    out.mkdir(exist_ok=True, parents=True)
    trace = telemetry(test)
    # Center on the largest speed disagreement, independently of model errors.
    center = trace[np.argmax(np.abs(trace[:, 1] - trace[:, 2])), 0]
    payload = {
        "run": test.number,
        "examples": examples(test, data),
        "groups": {
            key: [index[int(r["end_tick"])] for r in rows]
            for key, rows in groups.items()
            if rows
        },
        "start": test.start_unix_ms,
        "training": sum(v["training"] for v in report["development"]["counts"]),
        "n_dev": len(report["development"]["counts"]),
        "trace": trace[np.abs(trace[:, 0] - center) <= 1.2].round(4).tolist(),
        "stats": report["test"],
        "supplemental": report["supplemental"],
    }
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace(
        "__PCS_DATA__", json.dumps(payload, allow_nan=False, separators=(",", ":"))
    )
    (out / "PCS-Replay.html").write_text(page)
    write_scope(out / "PCS-AdvantageScope.wpilog", test, data)
