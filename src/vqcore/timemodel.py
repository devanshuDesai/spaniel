"""Event time of the live runs of one stream.

Rules:
  - At the stream start and at each reconnect, the system stores an anchor: one UTC
    time with one monotonic time. The event time of a frame is the anchor plus the
    monotonic time since the anchor.
  - With camera time, a jump of more than 2 seconds gives a gap record and a new anchor.
    The jumped range is not scheduled time.
  - Event time never goes backward. The new anchor is above the highest event time that
    this process assigned and above the highest committed event time.
"""
from dataclasses import dataclass

JUMP_MS = 2000


@dataclass(frozen=True)
class Stamp:
    t_event: int
    time_source: str
    uncertainty_ms: int
    gap: tuple | None = None   # (t_start, t_end, reason) when this frame follows a jump


class LiveTimeModel:
    def __init__(self, time_source: str = "ingest", base_uncertainty_ms: int = 50,
                 high_committed_ms: int | None = None):
        if time_source not in ("ingest", "camera"):
            raise ValueError("time_source is ingest or camera")
        self.time_source = time_source
        self.base_uncertainty_ms = base_uncertainty_ms
        self.high_assigned: int | None = None            # in memory: covers records in the journal
        self.high_committed: int | None = high_committed_ms  # stored by api, known after a restart
        self._anchor_utc: int | None = None
        self._anchor_mono: int | None = None
        self._offset = 0             # event time minus the time of the clock source, after a backward step
        self._ref: tuple | None = None   # (source time, monotonic time) of the last frame
        self._uncertainty = base_uncertainty_ms

    def _floor(self) -> int | None:
        marks = [m for m in (self.high_assigned, self.high_committed) if m is not None]
        return max(marks) if marks else None

    def anchor(self, utc_ms: int, mono_ms: int) -> int:
        """Set a new anchor, at a stream start, a reconnect, or a change of run. Returns the size of the clamp.

        `utc_ms` is the UTC time of the host. With the camera clock as the time source, the anchor is used only
        for a frame with no camera time: the offset between the event time and the camera time does not change.
        """
        floor, step = self._floor(), 0
        if floor is not None and utc_ms <= floor:
            step = floor + 1 - utc_ms
        self._anchor_utc, self._anchor_mono = utc_ms + step, mono_ms
        if self.time_source == "ingest":
            self._ref = None                   # the media time starts again after a reconnect
            self._uncertainty = max(self.base_uncertainty_ms, step)
        return step                            # with the camera clock, a jump across the reconnect is still found

    def _anchor_on_camera(self, camera_utc_ms: int, mono_ms: int) -> None:
        """After a jump of the camera clock: the event time follows the camera time again, above the high mark."""
        floor, step = self._floor(), 0
        if floor is not None and camera_utc_ms <= floor:
            step = floor + 1 - camera_utc_ms
        self._anchor_utc, self._anchor_mono = camera_utc_ms + step, mono_ms
        self._offset = step
        self._uncertainty = max(self.base_uncertainty_ms, step)

    def stamp(self, mono_ms: int, camera_utc_ms: int | None = None, media_ms: int | None = None) -> Stamp:
        """The event time of one frame.

        A jump is measured against the last frame: the time of the clock source moved by
        more than 2 seconds more, or less, than the monotonic time.
        """
        if self._anchor_utc is None:
            raise RuntimeError("set an anchor first")
        t = self._anchor_utc + (mono_ms - self._anchor_mono)
        source = camera_utc_ms if self.time_source == "camera" else media_ms
        gap = None
        if source is not None:
            jump = 0
            if self._ref is not None:
                jump = (source - self._ref[0]) - (mono_ms - self._ref[1])
            if abs(jump) > JUMP_MS:
                last = self.high_assigned if self.high_assigned is not None else t
                if self.time_source == "camera":
                    self._anchor_on_camera(camera_utc_ms, mono_ms)
                else:
                    kept = self._uncertainty
                    self.anchor(t, mono_ms)                # the host clock continues
                    self._uncertainty = max(self._uncertainty, kept)   # the distance to the host clock did not change
                t = self._anchor_utc
                if self.time_source == "camera" and jump > 0:
                    gap = (last, t, "clock_jump")          # the jumped range is not scheduled time
                elif self.time_source == "camera":
                    gap = (t, t, "clock_step_back")        # the time continues 1 ms above the high mark
                    self._uncertainty = max(self._uncertainty, -jump)
                else:
                    gap = (t, t, "media_jump")
            elif self.time_source == "camera":
                t = camera_utc_ms + self._offset
                floor = self._floor()
                if floor is not None and t <= floor:
                    # A backward step below the jump limit: the time continues above the high mark. It gives
                    # no gap record. The uncertainty is the distance between the event time and the camera time.
                    self._offset += floor + 1 - t
                    self._uncertainty = max(self._uncertainty, self._offset, -jump)
                    t = floor + 1
            self._ref = (source, mono_ms)
        floor = self._floor()
        if floor is not None and t <= floor:
            t = floor + 1
        self.high_assigned = t
        return Stamp(t, self.time_source, self._uncertainty, gap)


def file_event_time(clip_start_utc_ms: int, media_time_ms: int) -> int:
    """A file run has its own time sequence: the clip start plus the media time."""
    return clip_start_utc_ms + media_time_ms
