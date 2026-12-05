"""The p model in numpy for the online node (no torch in the ROS python).

online_model.json (scripts/export_model.py): the five MLP32 fold models of the CV (category
episode weights), each with the input normalisation of its training scenes; the logit is their
mean. The Platt constants (calibration.json, fitted on these models' out-of-fold logits) and the
rule constants (decision_constants.json, rule_selection.json).

Input: the 15 floor features (features.NAMES) + the 9-bin room histogram (rooms.ROOMS);
log1p on the count features (COUNTS), then (x - mu) / sd; the target one-hot goes to the head.
  logit_k = W3 relu(W2 [relu(W1 x_k + b1), one_hot] + b2) + b3   (x_k: fold k's normalisation)
  logit   = mean over the fold models
  p     = sigmoid(slope * logit + offset[category])

StructModel (online_model.json with "kind": "struct", the S2 model): a logistic model with one
column per role, from the 15 floor features and the 15 SAM3 object scores of the floor
(objects.ObjectMap: per-floor max over the frames):
  cov  = area / (area + K * frontier_size)               (area, frontier_size in m2 / cells)
  rel  = objects . w[category];  rn = clip((rel - q5) / (q95 - q5), 0, 1)
  pres = rn * cov,  abs = (1 - rn) * cov
  columns: cand_gamma, cand_pos, tentative, cov, dwell, o_area, o_exhausted, o_stair_floors,
           o_floors, pres_objs, abs_objs   (count features log1p), then (c - mu) / sd
  logit_k = coef . z + coef_oh . one_hot + bias;  logit = mean over the fold models
"""
import json
import math

import numpy as np

from floor_switch.features import NAMES, one_hot

COUNTS = ('n_frontier', 'cand_pos', 'cand_neg', 'o_floors', 'o_exhausted', 'o_stair_floors')


def preprocess(x):
    """log1p of the count features (train_baseline.load); x: (..., 15 or 24)."""
    x = np.array(x, dtype=np.float64)
    for n in COUNTS:
        j = NAMES.index(n)
        x[..., j] = np.log1p(x[..., j])
    return x


class _MLP:
    def __init__(self, m):
        w = {k: np.asarray(v, dtype=np.float64) for k, v in m['weights'].items()}
        self.W1, self.b1 = w['enc.0.weight'], w['enc.0.bias']
        self.W2, self.b2 = w['head.0.weight'], w['head.0.bias']
        self.W3, self.b3 = w['head.2.weight'], w['head.2.bias']
        self.mu, self.sd = np.asarray(m['mu']), np.asarray(m['sd'])

    def logit(self, xp, oh):
        z = (xp - self.mu) / self.sd
        h = np.maximum(self.W1 @ z + self.b1, 0.0)
        h = np.maximum(self.W2 @ np.concatenate([h, oh]) + self.b2, 0.0)
        return float((self.W3 @ h + self.b3)[0])


class _Struct:
    def __init__(self, m, K):
        self.w = {c: np.asarray(v, dtype=np.float64) for c, v in m['w'].items()}
        self.q = m['q']
        self.mu, self.sd = np.asarray(m['mu']), np.asarray(m['sd'])
        self.coef, self.coef_oh = np.asarray(m['coef']), np.asarray(m['coef_oh'])
        self.bias, self.K = float(m['bias']), K

    def logit(self, xp, objs, target, oh):
        f = dict(zip(NAMES, xp))
        area, fs = math.expm1(f['area']), math.expm1(f['frontier_size'])
        cov = area / (area + self.K * fs + 1e-9)
        w = self.w.get(target)
        rel = float(objs @ w) if w is not None else 0.0
        lo, hi = self.q
        rn = min(max((rel - lo) / (hi - lo + 1e-9), 0.0), 1.0)
        c = np.array([f['cand_gamma'], f['cand_pos'], f['tentative'], cov, f['dwell'], f['o_area'],
                      f['o_exhausted'], f['o_stair_floors'], f['o_floors'], rn * cov, (1.0 - rn) * cov])
        return float(self.coef @ ((c - self.mu) / self.sd) + self.coef_oh @ oh + self.bias)


class StructModel:
    """The S2 model (see the module doc); p(x 15 floor features, objects 15 SAM3 scores, target)."""
    kind = 'struct'

    def __init__(self, d):
        self.meta = d
        self.objects = list(d['objects'])
        self.members = [_Struct(m, float(d['K'])) for m in d['members']]
        self.slope = float(d['platt']['slope'])
        self.offset = {c: float(v) for c, v in d['platt']['offset'].items()}

    def p(self, x, objs, target):
        xp, oh = preprocess(x), one_hot(target)
        objs = np.asarray(objs, dtype=np.float64)
        z = float(np.mean([m.logit(xp, objs, target, oh) for m in self.members]))
        a = self.slope * z + self.offset.get(target, 0.0)
        return 1.0 / (1.0 + math.exp(-a)), z


def load(path):
    """PModel (MLP + rooms) or StructModel (kind "struct", SAM3 objects) from online_model.json."""
    d = json.load(open(path))
    return StructModel(d) if d.get('kind') == 'struct' else PModel(path)


class PModel:
    kind = 'mlp' 
    def __init__(self, path):
        d = json.load(open(path))
        self.meta = d
        self.members = [_MLP(m) for m in d['members']]
        self.slope = float(d['platt']['slope'])
        self.offset = {c: float(v) for c, v in d['platt']['offset'].items()}
        self.n_in = len(self.members[0].mu)

    def logit(self, x, target):
        """Mean logit of the fold models for one sample: x the raw features (15 + 9 rooms)."""
        xp, oh = preprocess(x), one_hot(target)
        return float(np.mean([m.logit(xp, oh) for m in self.members]))

    def p(self, x, target):
        """Calibrated p (target on the current floor) and the mean logit."""
        z = self.logit(x, target)
        a = self.slope * z + self.offset.get(target, 0.0)
        return 1.0 / (1.0 + math.exp(-a)), z
