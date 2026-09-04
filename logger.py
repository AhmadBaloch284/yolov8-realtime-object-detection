# logger.py
import csv
import time
from pathlib import Path


class TrackLogger:
    """Writes one CSV row per tracked detection per frame."""

    def __init__(self, output_path="track_log.csv"):
        self.output_path = Path(output_path)
        self._file = None
        self._writer = None
        self._frame_number = 0

    def start(self):
        self._file = open(self.output_path, mode="w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow([
            "frame_number", "timestamp", "track_id",
            "class_name", "confidence", "x_center", "y_center",
            "dwell_seconds", "in_zone"
        ])
        self._frame_number = 0
        print(f"[Logger] Logging to '{self.output_path}'")

    def log_frame(self, detections, dwell_times, zone_ids_inside=None):
        """detections: list of detection dicts (must include track_id).
        dwell_times: dict {track_id: seconds_visible}.
        zone_ids_inside: set of track_ids currently inside the monitored zone."""
        if self._writer is None:
            return
        zone_ids_inside = zone_ids_inside or set()
        self._frame_number += 1
        ts = time.time()
        for det in detections:
            track_id = det.get("track_id")
            if track_id is None:
                continue
            x1, y1, x2, y2 = det["box"]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            dwell = dwell_times.get(track_id, 0.0)
            in_zone = track_id in zone_ids_inside
            self._writer.writerow([
                self._frame_number, f"{ts:.3f}", track_id,
                det["class_name"], f'{det["confidence"]:.3f}',
                cx, cy, f"{dwell:.2f}", in_zone
            ])

    def stop(self):
        if self._file:
            self._file.close()
            print(f"[Logger] Saved log to '{self.output_path}' "
                  f"({self._frame_number} frames)")
        self._file = None
        self._writer = None