"""Trip logging (spec "Log every feature record (downsampled) plus every event"; 5 Hz by default).

``TripLogger`` writes ``features.csv`` (the replayable ``FrameInput`` rows, at most
``log.feature_rate_hz``), ``events.jsonl`` (every event with its tier and whether it sounded)
and ``summary.json`` (the trip summary, rewritten every minute and at the end, so a power cut
loses at most a minute of summary and nothing of the event log)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .config import DmsConfig
from .engine import DmsCore, EngineOutput
from .features import FIELDS, FrameInput, to_row


class TripLogger:
    def __init__(self, directory: str | Path, cfg: DmsConfig) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self._features = open(self.dir / "features.csv", "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._features)
        self._csv.writerow(FIELDS)
        self._events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self.last_feature_t = -math.inf
        self.last_summary_t = -math.inf

    def log(self, x: FrameInput, out: EngineOutput, core: DmsCore) -> None:
        if x.t - self.last_feature_t >= 1.0 / self.cfg.log.feature_rate_hz:
            self.last_feature_t = x.t
            self._csv.writerow([repr(v) for v in to_row(x)])
        for e in out.events:
            self._events.write(json.dumps(e.to_dict()) + "\n")
        if out.events:
            self._events.flush()
        if x.t - self.last_summary_t >= 60.0:
            self.last_summary_t = x.t
            self.write_summary(core)

    def write_summary(self, core: DmsCore) -> None:
        path = self.dir / "summary.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(core.trip_summary(), indent=1), encoding="utf-8")
        tmp.replace(path)
        self._features.flush()

    def close(self, core: DmsCore) -> None:
        self.write_summary(core)
        self._features.close()
        self._events.close()
