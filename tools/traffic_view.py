"""Generate a standalone local view of the shadow comparison."""

import json
from pathlib import Path

from tools.traffic_replay import replay


def render():
    runs = [replay(-1, sidestep=True), replay(-1), replay(1, sidestep=True)]
    template = Path(__file__).with_suffix(".html").read_text()
    dest = Path("artifacts/traffic.html")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(template.replace("__TRAFFIC__", json.dumps(runs, allow_nan=False)))
    print(dest.resolve())


if __name__ == "__main__":
    render()
