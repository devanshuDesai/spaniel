"""Video sources: frames from a file or a stream, in real time, with the decoder of the GPU or of the CPU."""
import fcntl
import itertools
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from vqengine.images import SIZE
from vqengine.runtime import now_ms


def gpu_decoder(gpu: int) -> list:
    """The arguments of ffmpeg for the video decoder of GPU number `gpu`.

    The decoder `h264_cuvid` runs on the GPU only. With `-hwaccel cuda`, ffmpeg can use the CPU with no message. ffmpeg and
    PyTorch count the GPUs in the same way, because the new process gets the environment of this one (`CUDA_VISIBLE_DEVICES`).
    """
    return ["-c:v", "h264_cuvid", "-gpu", str(gpu)]


class Ended(RuntimeError):
    """The video came to its end."""


class SourceFailed(RuntimeError):
    """The decoder stopped with an error, or no frame came."""


def print_without(address, lines):
    """The messages of ffmpeg, without the address of the camera: it can have a password, and a log keeps the messages."""
    login = address.partition("://")[2].rpartition("@")[0]
    with lines:
        for line in lines:
            text = line.decode(errors="replace").replace(address, "the camera")
            print(text.replace(login, "…") if login else text, end="", file=sys.stderr, flush=True)


class LiveSource(threading.Thread):
    """Reads frames from ffmpeg in real time. The worker gets the newest frame, and a frame that waits too long is dropped."""

    def __init__(self, video, gpu=None, cores=None, others=None, buffers=5, wait_s=30, fps=5, loop=True, geometry=False):
        """`gpu`: the number of the GPU that decodes, or None for the CPU. `cores`: the cores of the engine. This thread runs on the
        last one. `others`: the cores for the decoder process. `loop`: start a file again at its end. An address (rtsp://…) gives its own pace."""
        super().__init__(daemon=True)
        self.wait_s, self.since = wait_s, None                # `since`: the start of the wait for a frame
        size = SIZE[0] * SIZE[1] * 3
        self.memory = [torch.empty(*SIZE, 3, dtype=torch.uint8, pin_memory=torch.cuda.is_available()) for _ in range(buffers)]
        self.views = [memoryview(m.numpy()).cast("B") for m in self.memory]
        self.geometry, self.shapes = geometry, [SIZE] * buffers
        self.scratch = memoryview(bytearray(size)) if geometry else None
        self.free, self.size, self.cores = queue.SimpleQueue(), size, cores
        for i in range(buffers):
            self.free.put(i)
        self.lock, self.latest, self.dropped, self.error, self.stop = threading.Condition(), None, 0, None, False
        # By default, the decoder on the CPU keeps one frame for each core and gives it later: 0.7 seconds late with 4 cores and 5 frames per second
        decoder = ["-thread_type", "slice"] if gpu is None else gpu_decoder(gpu)
        # A download can arrive faster than real time. Pace it like a file so votes still have
        # meaningful spacing, but never try to seek back to the start of a pipe.
        video = "pipe:0" if str(video) == "-" else str(video)
        pace = [] if "://" in video else ["-re", *(["-stream_loop", "-1"] if loop and video != "pipe:0" else [])]
        h, w = SIZE                                           # a 1080p picture stays as it is. Another size keeps its shape and gets black borders
        shape = f"scale={w}:{h}:force_original_aspect_ratio=decrease"
        if geometry:
            # PPM carries the actual scaled width and height on every frame. This works with
            # non-seekable input and avoids mistaking real black pixels for letterboxing.
            output = ["-c:v", "ppm", "-f", "image2pipe"]
        else:
            shape += f",pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
            output = ["-f", "rawvideo"]
        cmd = ["ffmpeg", "-nostdin", "-v", "error", *decoder, *pace, "-i", str(video), "-vf", f"fps={fps},{shape}", *output, "-pix_fmt", "rgb24", "-"]
        camera = "://" in str(video)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE if camera else None, bufsize=0, preexec_fn=(lambda: os.sched_setaffinity(0, others)) if others else None)
        self.messages = None
        if camera:
            self.messages = threading.Thread(target=print_without, args=(str(video), self.proc.stderr), daemon=True)
            self.messages.start()
        try:
            fcntl.fcntl(self.proc.stdout, 1031, 1 << 20)             # F_SETPIPE_SZ: a larger pipe needs fewer reads
        except OSError:
            pass

    def _end(self, partial=False):
        code = self.proc.wait(10)
        if partial or code:
            raise SourceFailed(f"the decoder stopped in the middle of the video (ffmpeg gave the code {code})")
        raise Ended("the video source stopped")

    def _header(self):
        read = self.proc.stdout.readline
        start = read(4)
        if not start:
            self._end()
        dimensions = read(32).split()
        if start != b"P6\n" or len(dimensions) != 2 or not all(x.isdigit() for x in dimensions) or read(5) != b"255\n":
            raise SourceFailed("unexpected frame header from ffmpeg")
        w, h = map(int, dimensions)
        if not (0 < h <= SIZE[0] and 0 < w <= SIZE[1]):
            raise SourceFailed("unexpected frame dimensions from ffmpeg")
        return h, w

    def run(self):
        try:
            if self.cores:
                os.sched_setaffinity(0, {self.cores[-1]})
            for seq in itertools.count():
                i = self.free.get()
                if self.stop:
                    return
                if self.geometry:
                    self.shapes[i] = self._header()
                h, w = self.shapes[i]
                padded = (h, w) != SIZE
                view, at, first = self.scratch[:h * w * 3] if padded else self.views[i], 0, None
                while at < len(view):
                    n = self.proc.stdout.readinto(view[at:])
                    if not n:
                        self._end(self.geometry or at)
                    first = first or now_ms()
                    at += n
                if padded:
                    x, y = (SIZE[1] - w) // 2, (SIZE[0] - h) // 2
                    slot = self.memory[i].numpy()
                    slot.fill(0)
                    slot[y:y + h, x:x + w] = torch.frombuffer(view, dtype=torch.uint8).view(h, w, 3).numpy()
                with self.lock:
                    if self.latest is not None:
                        self.dropped += 1
                        self.free.put(self.latest[2])
                    self.latest = (seq, first, i, now_ms())
                    self.lock.notify()
        except Exception as e:
            with self.lock:
                if not self.stop:
                    self.error = e
                self.lock.notify()

    def next(self, tick_s=None):
        """(number, arrival of the first byte, buffer, arrival of the last byte) of the newest frame. The numbers start at 0.

        With `tick_s`, the result is None if no frame comes in this time, so the caller can do other work before it waits again."""
        with self.lock:
            self.since = self.since or now_ms()
            while self.latest is None and not self.stop:
                if self.error:
                    raise self.error
                left = self.wait_s - (now_ms() - self.since) / 1000
                if left <= 0:
                    raise SourceFailed(f"no frame from the source in {self.wait_s} seconds")
                if not self.lock.wait(min(left, tick_s or left)) and tick_s:
                    return None
            if self.stop:
                raise Ended("the video source stopped")
            got, self.latest, self.since = self.latest, None, None
            return got

    def close(self):
        with self.lock:
            self.stop = True
            # A retained traceback can keep this reader, all its buffers and the
            # session's memory writer alive through the next reconnect attempt.
            self.error = None
            self.lock.notify_all()
        self.proc.kill()
        self.proc.wait(10)
        self.free.put(0)                                      # the thread can wait for a buffer
        if self.is_alive():
            self.join(10)
        self.proc.stdout.close()
        if self.messages is not None:
            self.messages.join(1)                             # stderr may itself be a slow pipe


class FrameSource:
    """Frames of the source at 1920 by 1080, as PIL images: a video, a directory of images, or synthetic frames."""

    def __init__(self, video=None, frames_dir=None, cache=64, fps="5"):
        self.fps = fps                                     # frames each second that the source gives, for a video
        self.kind = "video" if video else "directory" if frames_dir else "synthetic"
        self.path = str(video or frames_dir or "")
        self._proc, self._frames = None, []
        if frames_dir:
            files = sorted(p for p in Path(frames_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:cache]
            self._frames = [Image.open(p).convert("RGB").resize(SIZE[::-1], Image.BILINEAR) for p in files]
        elif not video:
            self._frames = [self._synthetic(i) for i in range(cache)]
        self._i = 0

    @staticmethod
    def _synthetic(i):
        im = Image.new("RGB", SIZE[::-1], (40 + i % 5 * 10, 60, 80))
        d = ImageDraw.Draw(im)
        for k in range(8):
            x, y = (150 + 200 * k + 23 * i) % 1700, 150 + 100 * k
            d.rectangle([x, y, x + 140, y + 220], fill=((40 * k) % 255, 200 - 20 * k, 90 + 15 * k))
        return im

    def _open(self):
        w, h = SIZE[::-1]
        self._proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i", self.path, "-vf", f"fps={self.fps},scale={w}:{h}",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)

    def next(self) -> Image.Image:
        if self.kind != "video":
            self._i += 1
            return self._frames[(self._i - 1) % len(self._frames)]
        if self._proc is None:
            self._open()
        w, h = SIZE[::-1]
        buf = self._proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            raise RuntimeError("the video source gave no frame")
        return Image.frombytes("RGB", SIZE[::-1], buf)

    def close(self):
        if self._proc is not None:
            with self._proc as proc:
                proc.kill()
            self._proc = None
