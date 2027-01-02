"""Scripted inference only. Keep real decoding, frame preparation, state, storage and transport."""
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image


def picture(red=200, blue=0, size=(64, 48), fmt="PNG"):
    data = BytesIO()
    Image.new("RGB", size, (red, 12, blue)).save(data, format=fmt)
    return data.getvalue()


class Detector:
    def __init__(self):
        self.calls = 0

    def features(self, names):
        if "too long" in names:
            raise ValueError("detector phrase too long")
        self.calls += 1
        return tuple(names)

    def load(self, names, features):
        assert tuple(names) == features
        self.names = names


class PixelEngine:
    def __init__(self, *args, **kw):
        self.fp = SimpleNamespace(tok=SimpleNamespace(encode=lambda s, **kw: s.split()))
        self.detector = Detector()
        self.comparisons = []
        self.resets = self.detections = self.map_encodes = 0
        self.readings = []

    def register(self, rows):
        self.rows = rows

    def phrase_features(self, names):
        self.map_encodes += 1
        return tuple(names)

    def phrases(self, names, features):
        assert tuple(names) == features

    def reset(self):
        self.resets += 1
        self.readings.clear()
        self.comparisons.clear()
        self.detections = 0

    def frame(self, k, held, *, shape=None):
        red, _, blue = (int(v) > 128 for v in held[540, 960])
        self.readings.append((red, blue))
        maps = np.zeros((4, 18, 32))
        maps[0, 5, 7] = 204
        maps[0, 5, 0] = 255
        maps[1, 3, 6] = 153
        p = []
        for row in self.rows:
            n = row["n"]
            if row["type"] == "count":
                p.append(np.eye(n)[5 if red else 0])
            else:
                p.append(np.eye(n)[int(not (blue if "blue" in row["suffix"] else red))])
        return {"p": p, "empty": False, "maps": maps, "vector": np.zeros(768)}

    def detect(self, threshold):
        self.detections += 1
        return {"text_labels": [*self.detector.names[:1]] * 2, "boxes": [[0, 108, 960, 1300], [0, 0, 30, 10]], "scores": [.8, .9]}

    def feature(self):
        return self.readings[-1]

    def compare(self, gap, rows, *, earlier=None):
        start, end = self.readings[-1 - gap] if earlier is None else earlier, self.feature()
        self.comparisons.append((start, end))
        return [np.eye(3)[int(u == v)] for u, v in zip(start, end)][:len(rows)]
