"""SAM3 object scores of the current floor for the S2 p model (model.StructModel).

Per frame (one every `period` s of decision time, not while climbing) sam3_server's "scores"
request gives the max mask score of each object prompt (below SAM3's noise floor 0.05: 0). Per
floor (features.FloorTracker on z_r, as the room map) the running max over its frames; value(z)
is the vector of the floor at z (zeros before its first frame). Offline the same from rendered
frames (~/objectnav_runs/floor_switch/analysis/objfeat: sam3_obj.py, make_obj_features.py).
"""
import numpy as np

from floor_switch.features import FloorTracker

OBJECTS = ('bed', 'nightstand', 'toilet', 'bathtub', 'shower', 'sink', 'refrigerator', 'stove',
           'kitchen_counter', 'dining_table', 'sofa', 'tv', 'desk', 'washing_machine', 'stairs')


def prompt(name):
    return name.replace('_', ' ')


class ObjectMap:
    def __init__(self, n=len(OBJECTS), period=5.0):
        self.n, self.period = n, period
        self.ft = FloorTracker()
        self.mx = []
        self.last_t = -1e9

    def track(self, z_r, climbing):
        """Every decision time: the floor index of z_r (None while unknown)."""
        k = self.ft.update(z_r, climbing)
        while len(self.mx) < len(self.ft.floors):
            self.mx.append(np.zeros(self.n))
        return k

    def due(self, t, k, climbing):
        """Whether the frame of decision time t is one to score (and mark it taken)."""
        if k is None or climbing or t - self.last_t < self.period:
            return False
        self.last_t = t
        return True

    def add(self, k, scores):
        self.mx[k] = np.maximum(self.mx[k], np.asarray(scores, dtype=np.float64))

    def value(self, z_r):
        i = self.ft.find(z_r) if z_r is not None else None
        if i is None or i >= len(self.mx):
            return np.zeros(self.n)
        return self.mx[i].copy()
