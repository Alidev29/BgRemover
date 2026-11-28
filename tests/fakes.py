import numpy as np


class FakeSegmenter:
    """Returns a centred disc mask at 1024x1024 and records the images it was given."""

    def __init__(self):
        self.calls = []
        yy, xx = np.mgrid[0:1024, 0:1024]
        self.mask = (((yy - 512) ** 2 + (xx - 512) ** 2) < 300**2).astype(np.float32)

    def predict(self, rgb):
        self.calls.append(rgb.copy())
        return self.mask


class FakeFactory:
    def __init__(self):
        self.requested = []
        self.segmenters = {}

    def __call__(self, key):
        self.requested.append(key)
        return self.segmenters.setdefault(key, FakeSegmenter())
