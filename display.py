# display.py

import cv2
import time
from collections import deque
import config

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
_TRAIL_MAX_POINTS = 30
_TRAIL_STALE_FRAMES = 60


class FrameRenderer:

    def __init__(self):
        self._prev_time = time.time()  # for FPS calculation
        self.fps        = 0.0

        # Tracking-trail state
        self.track_history = {}   # track_id -> deque of (x, y) center points
        self._last_seen    = {}   # track_id -> frame number last seen
        self._frame_count  = 0

        # Dwell-time state
        self._first_seen_time = {}  # track_id -> time.time() when first detected

        # Zone-counting state
        self._zone_inside_now = set()   # track_ids currently inside the zone this frame
        self._zone_entered_ever = set() # track_ids that have entered the zone at least once

    def _update_fps(self):
        now            = time.time()
        instant_fps    = 1.0 / max(now - self._prev_time, 1e-6)
        self.fps       = 0.9 * self.fps + 0.1 * instant_fps
        self._prev_time = now

    @staticmethod
    def _point_in_zone(cx, cy):
        zx1, zy1, zx2, zy2 = config.ZONE_RECT
        return zx1 <= cx <= zx2 and zy1 <= cy <= zy2

    def get_zone_stats(self):
        """Return (current_occupancy, total_unique_entries)."""
        return len(self._zone_inside_now), len(self._zone_entered_ever)

    def get_dwell_times(self):
        now = time.time()
        return {
            tid: now - first_seen
            for tid, first_seen in self._first_seen_time.items()
        }

    def _draw_zone_box(self, frame):
        """Draw only the zone rectangle outline onto the frame. The counter
        text is drawn separately as a fixed HUD line (see _draw_zone_hud)
        so its position never depends on where the zone rectangle sits or
        whether it fits inside the current frame resolution."""
        zx1, zy1, zx2, zy2 = config.ZONE_RECT
        h, w = frame.shape[:2]
        # Clamp to frame bounds so the box always renders sensibly even if
        # config values exceed the actual camera/video resolution.
        zx1, zy1 = max(0, zx1), max(0, zy1)
        zx2, zy2 = min(w - 1, zx2), min(h - 1, zy2)
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), config.ZONE_COLOR, 2)

    def _draw_zone_hud(self, frame, y_pos):
        """Draw the zone occupancy/entry counter as a fixed HUD line at the
        given y position (stacked under FPS/Objects), independent of the
        zone rectangle's own position on screen."""
        occupancy, total_entries = self.get_zone_stats()
        zone_label = f"Zone: {occupancy} inside | {total_entries} total entries"

        (text_w, text_h), baseline = cv2.getTextSize(
            zone_label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
        )
        label_x = 10
        label_y1 = y_pos - text_h - 6
        label_y2 = y_pos + baseline + 4

        cv2.rectangle(
            frame,
            (label_x, label_y1),
            (label_x + text_w + 12, label_y2),
            (0, 0, 0), cv2.FILLED
        )
        cv2.putText(
            frame, zone_label,
            (label_x + 6, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9,
            config.ZONE_COLOR, 2, cv2.LINE_AA,
        )

    def _hud_reserved_height(self):
        """How many pixels at the top of the frame the HUD text occupies,
        so object labels can avoid drawing on top of it."""
        h = 0
        if config.SHOW_FPS:
            h += 42
        if config.SHOW_COUNT:
            h += 42
        if config.SHOW_ZONE:
            h += 36
        return h

    def draw(self, frame, detections):

        self._update_fps()
        self._frame_count += 1
        now = time.time()

        label_pad_v = 10
        label_pad_h = 6
        self._zone_inside_now = set()
        hud_reserved_h = self._hud_reserved_height()

        # Draw the zone box first so object boxes/labels render on top of it,
        # never the other way around.
        if config.SHOW_ZONE:
            self._draw_zone_box(frame)

        for det in detections:
            x1, y1, x2, y2 = det["box"]
            cid = det["class_id"]
            color = config.BOX_COLORS[cid % len(config.BOX_COLORS)]
            track_id = det.get("track_id")

            if track_id is not None:
                if track_id not in self._first_seen_time:
                    self._first_seen_time[track_id] = now
                dwell = now - self._first_seen_time[track_id]
                label = f'ID:{track_id} {det["class_name"]} {det["confidence"]:.0%} | {dwell:.1f}s'
            else:
                label = f'{det["class_name"]} {det["confidence"]:.0%}'

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, config.BOX_THICKNESS)

            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX,
                config.LABEL_FONT_SCALE, config.LABEL_THICKNESS,
            )
            label_h = text_h + baseline + label_pad_v * 2
            label_y1 = y1 - label_h - 4

            # If the label above the box would land inside the reserved HUD
            # area (e.g. a close-up subject whose box starts near y=0),
            # draw the label just inside the top of the box instead of
            # above it, so it never overlaps the FPS/Objects/Zone HUD text.
            if label_y1 < hud_reserved_h:
                label_y1 = y1 + 4
            label_y2 = label_y1 + label_h

            cv2.rectangle(frame, (x1, label_y1), (x1 + text_w + label_pad_h, label_y2), color, cv2.FILLED)

            brightness = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
            text_color = (0, 0, 0) if brightness > 160 else (255, 255, 255)

            cv2.putText(
                frame, label, (x1 + 3, label_y1 + label_pad_v + text_h),
                cv2.FONT_HERSHEY_SIMPLEX, config.LABEL_FONT_SCALE,
                text_color, config.LABEL_THICKNESS, cv2.LINE_AA,
            )

            if track_id is not None:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if track_id not in self.track_history:
                    self.track_history[track_id] = deque(maxlen=_TRAIL_MAX_POINTS)
                self.track_history[track_id].append((cx, cy))
                self._last_seen[track_id] = self._frame_count

                pts = list(self.track_history[track_id])
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i - 1], pts[i], color, 2)

                if self._point_in_zone(cx, cy):
                    self._zone_inside_now.add(track_id)
                    self._zone_entered_ever.add(track_id)

        stale_ids = [
            tid for tid, last in self._last_seen.items()
            if self._frame_count - last > _TRAIL_STALE_FRAMES
        ]
        for tid in stale_ids:
            self.track_history.pop(tid, None)
            self._last_seen.pop(tid, None)
            self._first_seen_time.pop(tid, None)

        next_hud_y = 36
        if config.SHOW_FPS:
            cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, next_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
            next_hud_y += 42

        if config.SHOW_COUNT:
            cv2.putText(frame, f"Objects: {len(detections)}", (10, next_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
            next_hud_y += 42

        if config.SHOW_ZONE:
            self._draw_zone_hud(frame, next_hud_y)
            next_hud_y += 36

        return frame

    def resize_for_display(self, frame):
        return cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))