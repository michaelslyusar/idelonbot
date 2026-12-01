"""
Fish and bomb movement in the fishing minigame.

Measured 2026-11-21 (fish_motion_check in the session notes): every moving fish / bomb swings
smoothly back and forth like a pendulum - a sine wave - with the same period (~5.53 s) and the same
swing (+-31 px on a 552 px lane = 5.7% of the lane). A constant-speed bounce fits 4x worse.
Objects can also stand still. Only the phase and centre differ per object.

So after watching a layout for ~1 s, each object's position at any later time is
    x(t) = centre + A * sin(w * t + phase)      (or just centre if it doesn't move)

Bombs that overlap merge into one blob, so bombs are tracked by their blob's LEFT and RIGHT edges
(each edge moves like a bomb). If an edge's fit is poor (bombs crossing / merging), the hazard is
widened to everywhere that edge could possibly be.
"""
import numpy as np

PERIOD_S = 5.53
AMP_FRAC = 0.0569  # swing amplitude as a fraction of the lane width
STILL_PX = 1.0  # std below this over the window = not moving
TRUST_RMS = 1.8  # a single sprite edge fits within ~0.8-1.5 px; worse = merged bombs swapping edges


class Edge:
    """One tracked x coordinate (an edge or a centre) and its sine fit."""

    def __init__(self):
        self.t, self.x = [], []
        self.fit = None  # (centre, amp, phase) ; amp 0 = still
        self.rms = None

    def add(self, t, x):
        self.t.append(t)
        self.x.append(float(x))

    def solve(self, amp, w):
        t, x = np.asarray(self.t), np.asarray(self.x)
        if len(t) < 4:
            self.fit, self.rms = None, None
            return
        if np.std(x) < STILL_PX:
            self.fit, self.rms = (float(x.mean()), 0.0, 0.0), float(np.std(x))
            return
        # amplitude and period are known: search the phase, the centre then follows directly
        ph = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        s = np.sin(w * t[None, :] + ph[:, None])  # (phases, samples)
        c = (x[None, :] - amp * s).mean(1)
        res = np.sqrt(((x[None, :] - c[:, None] - amp * s) ** 2).mean(1))
        i = int(np.argmin(res))
        self.fit, self.rms = (float(c[i]), amp, float(ph[i])), float(res[i])

    def at(self, T, w):
        c, a, p = self.fit
        return c + a * np.sin(w * T + p)

    def span(self, amp):
        """Every x this coordinate could reach (for when the fit can't be trusted)."""
        x = np.asarray(self.x)
        return float(x.min() - 2 * amp), float(x.max() + 2 * amp)


class Track:
    def __init__(self, t, a, b):
        self.left, self.right = Edge(), Edge()
        self.add(t, a, b)
        self.missed = 0

    def add(self, t, a, b):
        self.left.add(t, a)
        self.right.add(t, b)
        self.last = (a, b)
        self.missed = 0

    @property
    def centre(self):
        return (self.last[0] + self.last[1]) / 2


class Tracker:
    """Follows blobs of one object type across frames (nearest match; they move < 2 px per frame)."""

    def __init__(self, max_jump=10.0):
        self.tracks, self.max_jump = [], max_jump

    def update(self, t, blobs):
        free = list(self.tracks)
        for a, b in sorted(blobs, key=lambda ab: ab[0]):
            c = (a + b) / 2
            best = min(free, key=lambda tr: abs(tr.centre - c), default=None)
            if best is not None and abs(best.centre - c) <= self.max_jump + abs((b - a) - (best.last[1] - best.last[0])) / 2:
                best.add(t, a, b)
                free.remove(best)
            else:
                self.tracks.append(Track(t, a, b))
        for tr in free:
            tr.missed += 1
        self.tracks = [tr for tr in self.tracks if tr.missed <= 3]


class CycleMap:
    """
    Everything on the lane repeats every PERIOD seconds. Watch one whole cycle (plus a bit of overlap
    to measure the exact period), and the recording itself says where every fish and bomb will be
    at any later moment: look up the frame at the same point of the cycle. No tracking, so
    overlapping / hidden bombs need no special handling.
    """

    def __init__(self, period_s=PERIOD_S):
        self.frames = []  # (t, fish blobs, bomb blobs)
        self.period = period_s

    def add(self, t, fish, bombs):
        self.frames.append((t, fish, bombs))

    @property
    def span(self):
        return self.frames[-1][0] - self.frames[0][0] if self.frames else 0.0

    def fit_period(self, lane_l, lane_r, lo=5.2, hi=5.9):
        """Find the period that makes the recording repeat best (needs > one cycle of frames)."""
        t = np.array([f[0] for f in self.frames])
        w = int(lane_r - lane_l)

        def occ(blobs):
            o = np.zeros(w, bool)
            for a, b, *_ in blobs:
                o[max(0, int(a - lane_l)): max(0, int(b - lane_l))] = True
            return o

        o = np.array([occ(f[1]) | occ(f[2]) for f in self.frames])
        tol = max(0.02, float(np.median(np.diff(t))) * 0.6)
        best = None
        for p in np.arange(lo, min(hi, self.span - 0.2), 0.005):
            j = np.searchsorted(t, t + p)
            ok = j < len(t)
            if ok.sum() < 5:
                continue
            i, j = np.nonzero(ok)[0], j[ok]
            near = np.abs(t[j] - (t[i] + p)) < tol
            if near.sum() < 5:
                continue
            diff = (o[i[near]] ^ o[j[near]]).mean()
            if best is None or diff < best[0]:
                best = (diff, p)
        if best:
            self.period = float(best[1])
        return self.period, (best[0] if best else None)

    def build(self, step=0.01, spread=0.04):
        """Precompute at() for every `step` s of the cycle (planning looks up thousands of times)."""
        self.step = step
        self.table = [self._at(self.frames[0][0] + k * step, spread)
                      for k in range(int(np.ceil(self.period / step)))]

    def at(self, T, spread=0.04):
        if getattr(self, "table", None) is not None and spread == 0.04:
            k = int(round(((T - self.frames[0][0]) % self.period) / self.step)) % len(self.table)
            return self.table[k]
        return self._at(T, spread)

    def _at(self, T, spread=0.04):
        """(fish blobs, bomb blobs) at time T: from the recorded frames at that point of the cycle.
        Bombs are the union of frames within +-spread s of it (covers timing error)."""
        t0 = self.frames[0][0]
        ph = (T - t0) % self.period
        fish, bombs, best = [], [], None
        for t, f, b in self.frames:
            d = abs(((t - t0) % self.period) - ph)
            d = min(d, self.period - d)
            if d <= spread:
                bombs += b
            if best is None or d < best[0]:
                best = (d, f, b)
        if not bombs and best:
            bombs = best[2]
        return (best[1] if best else []), bombs


class Motion:
    """Watches fish and bombs for a while, then predicts where they will be."""

    def __init__(self, lane_w, period_s=PERIOD_S, amp_frac=AMP_FRAC):
        self.w = 2 * np.pi / period_s
        self.amp = amp_frac * lane_w
        self.bomb_w = 0.0815 * lane_w  # one bomb (45 px on a 552 px lane), used if only groups are seen
        self.fish, self.bombs = Tracker(), Tracker()

    def observe(self, t, fish_blobs, bomb_blobs):
        self.fish.update(t, fish_blobs)
        self.bombs.update(t, bomb_blobs)

    def solve(self):
        for tr in self.fish.tracks + self.bombs.tracks:
            tr.left.solve(self.amp, self.w)
            tr.right.solve(self.amp, self.w)
        widths = [np.median(np.subtract(tr.right.x, tr.left.x)) for tr in self.bombs.tracks]
        self.single = min(widths + [self.bomb_w])  # one bomb's width
        for tr in self.bombs.tracks:
            tr.group = max(np.subtract(tr.right.x, tr.left.x)) > 1.3 * self.single
            if tr.group:
                tr.members = self._group_members(tr)

    def _group_members(self, tr, tol=3.0):
        """
        Overlapping bombs hide each other. Every bomb in the group swings with the known amplitude and
        period and stayed inside the group's outline in every frame we saw - so list all (centre, phase)
        swings that fit inside it. Where the hidden bombs can be later = where those swings go.
        """
        t = np.asarray(tr.left.t)
        lo = np.asarray(tr.left.x) + self.single / 2 - tol  # a member's centre stays within these
        hi = np.asarray(tr.right.x) - self.single / 2 + tol
        ph = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        c = np.arange(lo.min() - self.amp, hi.max() + self.amp + 1, 1.0)
        x = c[:, None, None] + self.amp * np.sin(self.w * t[None, None, :] + ph[None, :, None])
        ok = ((x >= lo) & (x <= hi)).all(-1)  # (centres, phases)
        ci, pi = np.nonzero(ok)
        return c[ci], ph[pi]

    def fish_at(self, T, min_obs=8):
        """[(x_centre, half_width, reliable)] for each fish at time T."""
        out = []
        for tr in self.fish.tracks:
            if len(tr.left.t) < min_obs or tr.left.fit is None or tr.right.fit is None:
                continue
            l, r = tr.left.at(T, self.w), tr.right.at(T, self.w)
            ok = max(tr.left.rms, tr.right.rms) < TRUST_RMS
            out.append(((l + r) / 2, (r - l) / 2, ok))
        return out

    def hazards_at(self, T, margin):
        """x-intervals the bombs may cover at time T, widened by `margin` (and by more when unsure)."""
        out = []
        for tr in self.bombs.tracks:
            if getattr(tr, "group", False):
                cs, phs = tr.members
                if len(cs) == 0:  # nothing fits (odd shapes): everywhere they could reach
                    out.append((min(tr.left.x) - 2 * self.amp - margin, max(tr.right.x) + 2 * self.amp + margin))
                    continue
                xs = cs + self.amp * np.sin(self.w * T + phs)
                out.append((xs.min() - self.single / 2 - margin, xs.max() + self.single / 2 + margin))
                continue
            ends = []
            for e in (tr.left, tr.right):
                if e.fit is None or e.rms > TRUST_RMS:
                    ends.append(e.span(self.amp))  # can't trust it: anywhere it could swing to
                else:
                    x = e.at(T, self.w)
                    ends.append((x, x))
            out.append((ends[0][0] - margin, ends[1][1] + margin))
        return out
