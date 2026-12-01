"""Build the symmetric TMS windows in Eq. 5 from parsed localization outputs."""

import argparse
import json
import math
from pathlib import Path


def centered_windows(record, half_width):
    duration = record["duration"]
    if not math.isfinite(half_width) or half_width <= 0:
        raise ValueError("half_width must be finite and positive")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    windows = []
    for proposal in record["windows"]:
        if proposal is None:
            windows.append(None)
            continue
        center = proposal[1]
        if not 0 <= center <= duration:
            raise ValueError("anchor outside video")
        windows.append(
            [max(0, center - half_width), center, min(duration, center + half_width)]
        )
    return dict(record, windows=windows, half_width_s=half_width)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--half-width", required=True, type=float)
    args = parser.parse_args()
    with args.input.open() as src, args.output.open("x") as dest:
        for line in src:
            dest.write(
                json.dumps(centered_windows(json.loads(line), args.half_width)) + "\n"
            )
