"""
Idleon basketball minigame (Swishy Hoops).

How the game works (2026-11-21): releasing the mouse button makes the character jump off the moving
platform and throw at the top of the jump. Hold time and mouse position don't matter, and the throw
is always the same strength - the ONLY thing you control is WHEN you release. The platform swings up
and down (~5.3 s cycle); between rounds the platform and the hoop move.

So a shot = a fixed arc, carried up / down by where the platform is when you let go:
    x(s) = platform_centre + x0 + vx*s
    y(s) = platform_top + ay*s^2 + by*s + cy  (+ k0 + k1*s) * platform_speed      s = time since release
(the platform_speed terms say whether the platform's motion carries into the jump - learned once
there are shots at different platform speeds).

    python hoops_bot.py --watch       find hoop + platform, measure the platform's swing (no shot)
    python hoops_bot.py --calibrate   YOU shoot; for every release it records the platform, the hoop and
                                      the ball's whole flight, and fits the shot model (no lives at risk
                                      beyond your own shots)
    python hoops_bot.py --play        the bot shoots: maps the platform's cycle each round, then releases
                                      at the moment that drops the ball through the middle of the rim

Everything is in hoops_config.json (positions, platform motion, shot model) and hoops_shots.json
(every recorded shot). Hotkeys while running: F8 pause / resume, Esc stop.
"""
import argparse
import ctypes
import json
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

import hoops_detect as hd

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "hoops_config.json"
SHOTS = HERE / "hoops_shots.json"
BALL_R = 34  # px, screen
HUD_PX = 130  # the top strip of the screen has orange HUD bits (title, icons) - never the ball there
# the ball must come down this far inside the rim's visible ends (in ball radii). The front edge
# catches more than the picture suggests: a ball coming down 42 px inside it still landed on it.
FRONT_CLEAR, BACK_CLEAR = 1.6, 1.1

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def mss_instance():
    import mss

    return mss.MSS() if hasattr(mss, "MSS") else mss.mss()


def load_cfg():
    return json.loads(CONFIG.read_text()) if CONFIG.exists() else {}


def save_cfg(cfg):
    CONFIG.write_text(json.dumps(cfg, indent=2))


# ------------------------------------------------------------------------------------------ screen
def detect(timeout=20.0):
    """Find rim + platform on any monitor. Returns screen coords + the monitor it's on, or None."""
    end = time.time() + timeout
    with mss_instance() as sct:
        while time.time() < end:
            for mon in sct.monitors[1:]:
                shot = np.asarray(sct.grab(mon))[..., :3][..., ::-1]
                ui = hd.find_hoops(shot)
                if ui:
                    dx, dy = mon["left"], mon["top"]
                    for part in ui.values():
                        for k in part:
                            part[k] += dx if k in ("left", "right") else dy
                    ui["monitor"] = {k: mon[k] for k in ("left", "top", "width", "height")}
                    return ui
            time.sleep(0.5)
    return None


class Court:
    """Half-resolution grabs of the game's monitor (fast enough for ~30 fps) + screen conversion."""

    def __init__(self, sct, mon):
        self.sct, self.mon = sct, mon
        self.fresh = True  # was the last grab a new picture? (screen freezes / repeated frames happen)
        self.last_fresh = time.perf_counter()
        self._sig = None

    def grab(self):
        t0 = time.perf_counter()
        g = np.asarray(self.sct.grab(self.mon))[::2, ::2, :3][..., ::-1]
        t1 = time.perf_counter()
        img = np.ascontiguousarray(g)
        sig = img[::12, ::12].tobytes()  # stars twinkle and the platform moves: identical = frozen
        self.fresh = sig != self._sig
        self._sig = sig
        t = (t0 + t1) / 2  # the picture is from somewhere in the grab
        if self.fresh:
            self.last_fresh = t
        return t, img

    @property
    def frozen_for(self):
        return time.perf_counter() - self.last_fresh

    def grab_full(self, region):
        """Full-resolution grab of just `region` (the court between platform and hoop): finer and
        faster than half-resolution whole-monitor grabs. Sets .fresh like grab()."""
        t0 = time.perf_counter()
        g = np.asarray(self.sct.grab(region))[..., :3][..., ::-1]
        t1 = time.perf_counter()
        img = np.ascontiguousarray(g)
        sig = img[::24, ::24].tobytes()
        self.fresh = sig != getattr(self, "_sig_full", None)
        self._sig_full = sig
        t = (t0 + t1) / 2
        if self.fresh:
            self.last_fresh = t
        return t, img

    def court_region(self, info):
        """Platform's left edge .. a bit past the hoop, whole height of the monitor."""
        m = self.mon
        x0 = int(info["platform"]["left"]) - 20
        if info.get("plat_motion"):
            x0 = int(info["plat_motion"].lo - (info["platform"]["right"] - info["platform"]["left"]) / 2) - 20
        x0 = max(m["left"], x0)
        right = info["rim"]["right"]
        if info.get("rim_motion"):
            right += info["rim_motion"].hi - info["rim"]["left"]
        x1 = min(m["left"] + m["width"], int(right) + 160)
        return {"left": x0, "top": m["top"], "width": x1 - x0, "height": m["height"]}

    def sx(self, x):
        return x * 2 + self.mon["left"]

    def sy(self, y):
        return y * 2 + self.mon["top"]

    def platform(self, img):
        p = hd.find_platform(img, x_to=0.45)
        if not p:
            return None
        return {"left": self.sx(p["left"]), "right": self.sx(p["right"]), "top": self.sy(p["top"]),
                "half_right": p["right"]}

    def rim(self, img):
        r = hd.find_rim(img, x_from=0.45)
        if not r:
            return None
        return {"left": self.sx(r["left"]), "right": self.sx(r["right"]), "top": self.sy(r["top"]),
                "y": self.sy(r["y"])}


class Cycle:
    """The platform's up/down motion, from samples covering > 1 cycle: top(T) and speed(T) at any time."""

    def __init__(self, ts, ys):
        self.ts, self.ys = np.asarray(ts), np.asarray(ys, float)
        best = None
        span = self.ts[-1] - self.ts[0]
        for p in np.arange(3.0, min(9.0, span - 0.5), 0.005):
            m = self.ts + p <= self.ts[-1]
            if m.sum() < 10:
                continue
            d = float(np.mean((self.ys[m] - np.interp(self.ts[m] + p, self.ts, self.ys)) ** 2))
            if best is None or d < best[0]:
                best = (d, p)
        self.period = float(best[1]) if best else 5.3
        self.repeat_rms = float(np.sqrt(best[0])) if best else None
        # smooth repeating curve through ALL samples (sum of K harmonics of the period): the raw
        # samples move in steps, so speeds read straight off them are useless
        self.K = 3  # 3 harmonics: one fastest rise / fall per cycle (more starts fitting noise)
        w = 2 * np.pi / self.period
        self.t0 = float(self.ts[0])
        m = self._basis(self.ts)
        self.coef, *_ = np.linalg.lstsq(m, self.ys, rcond=None)
        self.fit_rms = float(np.sqrt(np.mean((m @ self.coef - self.ys) ** 2)))

    def _basis(self, T):
        T = np.atleast_1d(np.asarray(T, float)) - self.t0
        w = 2 * np.pi / self.period
        cols = [np.ones_like(T)]
        for k in range(1, self.K + 1):
            cols += [np.sin(k * w * T), np.cos(k * w * T)]
        return np.stack(cols, 1)

    def top(self, T):
        return float((self._basis(T) @ self.coef)[0])

    def speed(self, T):
        """px/s, + = moving down - the derivative of the smooth curve."""
        T = np.atleast_1d(np.asarray(T, float)) - self.t0
        w = 2 * np.pi / self.period
        v = 0.0
        for k in range(1, self.K + 1):
            v += self.coef[2 * k - 1] * k * w * np.cos(k * w * T) - self.coef[2 * k] * k * w * np.sin(k * w * T)
        return float(v[0])

    @property
    def range(self):
        return float(self.ys.min()), float(self.ys.max())


class RimMotion:
    """The hoop swinging left / right (later rounds): left(t) = c + a sin(w t) + b cos(w t), fitted on
    the rim's left edge seen while mapping. y stays put."""

    def __init__(self, ts, lefts):
        ts, lefts = np.asarray(ts, float), np.asarray(lefts, float)
        self.t0 = float(ts[0])
        t = ts - self.t0
        best = None
        for P in np.arange(2.0, 12.0, 0.01):
            w = 2 * np.pi / P
            A = np.c_[np.ones_like(t), np.sin(w * t), np.cos(w * t)]
            co, *_ = np.linalg.lstsq(A, lefts, rcond=None)
            r = float(np.sqrt(np.mean((A @ co - lefts) ** 2)))
            if best is None or r < best[0]:
                best = (r, P, co)
        self.rms, self.period, self.co = best
        self.lo, self.hi = float(self.co[0] - np.hypot(*self.co[1:])), float(self.co[0] + np.hypot(*self.co[1:]))

    def left(self, T):
        w = 2 * np.pi / self.period
        t = np.asarray(T, float) - self.t0
        return self.co[0] + self.co[1] * np.sin(w * t) + self.co[2] * np.cos(w * t)

    def rim_at(self, rim, T):
        """The rim dict moved to where the hoop is at time T."""
        dx = float(self.left(T)) - rim["left"]
        return dict(rim, left=rim["left"] + dx, right=rim["right"] + dx)

    def moved(self, rim_seen, T, rim_ref, tol=20):
        """Is a rim seen at time T somewhere the swing doesn't explain (= a new round)?"""
        return abs(rim_seen["left"] - float(self.left(T))) > tol or abs(rim_seen["top"] - rim_ref["top"]) > 15


def plat_cx(info, T):
    """Platform centre x at time T (it can swing sideways in later rounds)."""
    pm = info.get("plat_motion")
    if pm:
        return float(pm.left(T))
    pl = info["platform"]
    return (pl["left"] + pl["right"]) / 2


def plat_vx(info, T):
    pm = info.get("plat_motion")
    return float((pm.left(T + 0.01) - pm.left(T - 0.01)) / 0.02) if pm else 0.0


def rim_shift(info, T):
    """Rim at time T (the hoop can swing sideways AND up / down in later rounds) or the mapped rim."""
    rm, rmy = info.get("rim_motion"), info.get("rim_motion_y")
    r = rm.rim_at(info["rim"], T) if rm else dict(info["rim"])
    if rmy:
        dy = float(rmy.left(T)) - info["rim"]["top"]
        r = dict(r, top=info["rim"]["top"] + dy, y=info["rim"].get("y", info["rim"]["top"]) + dy)
    return r


def rim_top_at(info, T):
    rmy = info.get("rim_motion_y")
    return float(rmy.left(T)) if rmy else float(info["rim"]["top"])


def rim_moved(info, rim_seen, T):
    """Is a rim seen at time T somewhere its mapped motion doesn't explain (= a new round)?"""
    exp = rim_shift(info, T)
    return abs(rim_seen["left"] - exp["left"]) > 20 or abs(rim_seen["top"] - exp["top"]) > 20


class LocalCycle:
    """Stand-in for Cycle when a shot comes before the map is complete: the platform's height and
    speed around the last samples (quadratic through the last 0.5 s)."""

    def __init__(self, ts, ys, period=5.0):
        ts, ys = np.asarray(ts, float), np.asarray(ys, float)
        k = ts >= ts[-1] - 0.5
        if k.sum() < 4:
            k = np.arange(len(ts)) >= len(ts) - 4
        self.t0 = float(ts[-1])
        self.c = np.polyfit(ts[k] - self.t0, ys[k], 2 if k.sum() >= 6 else 1)
        self.ys = ys
        self.period = period
        self.repeat_rms = None

    def top(self, T):
        return float(np.polyval(self.c, T - self.t0))

    def speed(self, T):
        return float(np.polyval(np.polyder(self.c), T - self.t0))

    @property
    def range(self):
        return float(self.ys.min()), float(self.ys.max())


# -------------------------------------------------------------------------------------- shot model
class Model:
    """Fitted from every recorded shot (hoops_shots.json)."""

    def __init__(self, d):
        self.d = d

    @property
    def speed_known(self):
        return self.d.get("speed_known", False)

    def path(self, s, top, cx, pv):
        d = self.d
        x = cx + d["x0"] + d["vx"] * s
        y = top + d["ay"] * s * s + d["by"] * s + d["cy"] + (d.get("k0", 0) + d.get("k1", 0) * s) * pv
        return x, y

    def crossing(self, line_y, top, cx, pv):
        """x where the ball centre comes DOWN through height line_y, and when (s); None if it never does."""
        d = self.d
        a = d["ay"]
        b = d["by"] + d.get("k1", 0) * pv
        c = d["cy"] + d.get("k0", 0) * pv + top - line_y
        disc = b * b - 4 * a * c
        if a <= 0 or disc < 0:
            return None
        s = (-b + np.sqrt(disc)) / (2 * a)  # the later root = on the way down
        return cx + d["x0"] + d["vx"] * s + d.get("x_bias", 0.0), s

    @staticmethod
    def fit(shots):
        """Least squares over all flight points of all shots (before the ball reaches the hoop)."""
        X, Yx, A, Yy = [], [], [], []
        pvs = [sh["platform_speed"] for sh in shots]
        speed_known = len(shots) >= 3 and float(np.std(pvs)) > 60
        for sh in shots:
            for s, x, y in sh["points"]:
                X.append([s, 1.0])
                Yx.append(x - sh["platform_cx"])
                row = [s * s, s, 1.0]
                if speed_known:
                    row += [sh["platform_speed"], sh["platform_speed"] * s]
                A.append(row)
                Yy.append(y - sh["platform_top"])
        (vx, x0), *_ = np.linalg.lstsq(np.array(X), np.array(Yx), rcond=None)
        coef, *_ = np.linalg.lstsq(np.array(A), np.array(Yy), rcond=None)
        res_y = np.array(A) @ coef - np.array(Yy)
        res_x = np.array(X) @ np.array([vx, x0]) - np.array(Yx)
        d = {"vx": round(float(vx), 3), "x0": round(float(x0), 2), "ay": round(float(coef[0]), 3),
             "by": round(float(coef[1]), 3), "cy": round(float(coef[2]), 2), "speed_known": speed_known,
             "shots": len(shots), "rms_x_px": round(float(np.sqrt(np.mean(res_x ** 2))), 2),
             "rms_y_px": round(float(np.sqrt(np.mean(res_y ** 2))), 2),
             "platform_speeds_seen": [round(min(pvs)), round(max(pvs))],
             "fitted": datetime.now().strftime("%Y-%m-%d %H:%M")}
        if speed_known:
            d["k0"], d["k1"] = round(float(coef[3]), 4), round(float(coef[4]), 4)
        return Model(d)


def clean_flight(shot, extend=True):
    """The ball's flight once clear of the character and before it hits anything. The ball usually
    touches the hoop just ABOVE the rim line, so (extend=True) the last clean, falling stretch is
    continued along its own arc to 60 px below the rim line - a short step - so the crossing of the
    rim line is in the data."""
    out, xmax = [], -1e9
    for p in shot["all_points"]:
        if p[1] <= shot["platform_cx"] + 170:
            continue
        if p[1] < xmax - 8:
            break
        xmax = max(xmax, p[1])
        out.append(p)
    c = contact_and_crossing(shot)[0] if out else None
    if c:  # stop at the contact
        out = [p for p in out if p[0] <= c[2]]
    # a ball in free flight has ONE highest point: going up again after it = it bounced (off the rim
    # or board) even if it kept moving right
    if len(out) >= 4:
        ys = np.array([p[2] for p in out])
        apex = int(np.argmin(ys))
        for i in range(apex + 1, len(out)):
            if ys[i] < ys[apex:i].max() - 12:
                out = out[:i - 1]
                break
    if not out:
        return np.zeros((0, 3))
    f = np.array(out)
    if extend and len(f) >= 6 and f[-1, 2] > f[-4, 2]:  # falling at the end
        seg = f[-8:]
        lx, ly = np.polyfit(seg[:, 0], seg[:, 1], 1), np.polyfit(seg[:, 0], seg[:, 2], 2)
        stop = shot["rim"]["top"] + 60
        extra = []
        for t in np.arange(f[-1, 0] + 0.025, f[-1, 0] + 0.3, 0.025):
            y = np.polyval(ly, t)
            extra.append((t, np.polyval(lx, t), y))
            if y >= stop:
                break
        if extra:
            f = np.vstack([f, np.array(extra)])
    return f


def shot_inputs(shot):
    top = shot.get("platform_top_measured") or shot["platform_top"]
    v = shot.get("platform_speed_measured") or shot["platform_speed"]
    return top, v


class TimeModel:
    """
    Data-driven: for every moment T after release (0.9 .. 2.6 s, 25 ms steps), the ball's position is a
    straight-line function of the platform's height and speed at release:
        y(T) = a(T) + b(T)*top + c(T)*speed        x(T) = platform_centre + d(T) + e(T)*speed
    fitted on every recorded shot whose clean flight covers T. Only the part of the flight that is
    on screen is used (high shots leave the top of the screen), and nothing assumes a shape.
    """

    GRID = np.round(np.arange(0.9, 2.601, 0.025), 3)

    def __init__(self, d):
        self.d = d
        self.T = np.array(d["T"])
        self.cy = np.array(d["cy"])
        self.cx = np.array(d["cx"])
        self.err = np.array(d["loo_px"])

    @staticmethod
    def fit(shots, min_shots=5, drop_px=120):
        """Fit; then drop shots the others disagree with wildly (bad detections) and fit again."""
        tm = TimeModel._fit(shots, min_shots)
        if tm is None:
            return None
        bad = []
        for sh in shots:
            top, v = shot_inputs(sh)
            f = clean_flight(sh)
            if len(f) < 4:
                continue
            x, y, _ = tm.at(top, v, sh["platform_cx"])
            m = (tm.T >= f[0, 0]) & (tm.T <= f[-1, 0])
            if m.sum() >= 3 and np.median(np.abs(np.interp(tm.T[m], f[:, 0], f[:, 2]) - y[m])) > drop_px:
                bad.append(sh)
        if bad:
            tm2 = TimeModel._fit([sh for sh in shots if sh not in bad], min_shots)
            if tm2:
                tm2.d["dropped"] = [f"{sh['source']} {sh['time']}" for sh in bad]
                return tm2
        return tm

    @staticmethod
    def _fit(shots, min_shots=5):
        T, cy, cx, loo, n = [], [], [], [], []
        flights = [(shot_inputs(sh), sh["platform_cx"], clean_flight(sh)) for sh in shots if not sh.get("exclude")]
        flights = [fl for fl in flights if len(fl[2]) >= 4 and np.ptp(fl[2][:, 1]) > 300]  # it really flew
        for t in TimeModel.GRID:
            rows = []
            for (top, v), pcx, f in flights:
                if len(f) >= 4 and f[0, 0] <= t <= f[-1, 0]:
                    rows.append((top, v, np.interp(t, f[:, 0], f[:, 1]) - pcx, np.interp(t, f[:, 0], f[:, 2])))
            if len(rows) < min_shots:
                continue
            r = np.array(rows)
            A = np.c_[np.ones(len(r)), r[:, 0], r[:, 1]]
            ky, *_ = np.linalg.lstsq(A, r[:, 3], rcond=None)
            Ax = np.c_[np.ones(len(r)), r[:, 1]]
            kx, *_ = np.linalg.lstsq(Ax, r[:, 2], rcond=None)
            # leave-one-out error: how far off is it on a shot it hasn't seen
            e = []
            for i in range(len(r)):
                kk, *_ = np.linalg.lstsq(np.delete(A, i, 0), np.delete(r[:, 3], i), rcond=None)
                e.append(r[i, 3] - A[i] @ kk)
            T.append(float(t)); cy.append(ky.tolist()); cx.append(kx.tolist())
            loo.append(float(np.sqrt(np.mean(np.square(e))))); n.append(len(r))
        if not T:
            return None
        return TimeModel({"T": T, "cy": cy, "cx": cx, "loo_px": loo, "shots_per_T": n,
                          "fitted": datetime.now().strftime("%Y-%m-%d %H:%M"), "shots": len(shots)})

    def at(self, top, v, pcx):
        """Predicted (x, y, error) arrays over T."""
        y = self.cy[:, 0] + self.cy[:, 1] * top + self.cy[:, 2] * v
        x = pcx + self.cx[:, 0] + self.cx[:, 1] * v
        return x, y, self.err

    def crossing(self, line_y, top, v, pcx):
        """(x, T, error) where the ball comes DOWN through height line_y, or None (outside the data)."""
        x, y, e = self.at(top, v, pcx)
        for i in range(1, len(self.T)):
            if y[i - 1] < line_y <= y[i] and y[i] > y[i - 1]:
                f = (line_y - y[i - 1]) / (y[i] - y[i - 1])
                return x[i - 1] + f * (x[i] - x[i - 1]), self.T[i - 1] + f * (self.T[i] - self.T[i - 1]), e[i]
        # still above the line where the data ends: continue the last 0.3 s of the predicted path
        # (a falling parabola) up to 0.25 s further
        k = self.T >= self.T[-1] - 0.3
        if k.sum() >= 5 and y[-1] < line_y and y[-1] > y[-4]:
            ly, lx = np.polyfit(self.T[k], y[k], 2), np.polyfit(self.T[k], x[k], 1)
            for t in np.arange(self.T[-1], self.T[-1] + 0.25, 0.005):
                if np.polyval(ly, t) >= line_y:
                    return float(np.polyval(lx, t)), float(t), float(e[-1]) * 1.5
        return None


def pre_contact_points(shot):
    """The ball's free flight: tracked points right of the character, while it still moves right,
    before it reaches the rim or touches anything (no bounces, no 'stuck' detections)."""
    pts = [p for p in shot.get("all_points", []) if p[1] > shot["platform_cx"] + 170]
    c = first_contact(shot)
    if c:
        pts = [p for p in pts if p[0] < c[2] - 0.02]
    pts = [p for p in pts if p[1] < shot["rim"]["left"] - 20]
    out = []
    for p in pts:
        if out and (p[1] - out[-1][1] < 3 or p[0] - out[-1][0] > 0.3):
            break
        out.append(p)
    return np.array(out, float) if out else np.zeros((0, 3))


class PhysModel:
    """
    Physics of the throw (2026-11-21, from the recorded flights): the ball moves sideways at a constant
    ~690 px/s whatever the hoop, and falls with constant gravity; the platform's height and speed at
    release set its height and upward speed:
        x(s) = platform_centre + a + b*s
        y(s) = c0 + c1*top + c2*v + (c3 + c4*v + c5*top)*s + g*s^2/2       s = time since release
    Fitted on the free flight of every recorded shot. Unlike the time model it extends to any hoop
    height (low hoops need flights longer than any recorded one).
    """

    def __init__(self, d):
        self.d = d
        self.ky = np.array(d["ky"])
        self.kx = np.array(d["kx"] + [0.0] * (3 - len(d["kx"])))
        self.err = d.get("crossing_err_px", 30.0)

    @staticmethod
    def _rows(shots):
        rows = []
        for sh in shots:
            if sh.get("exclude"):
                continue
            P = pre_contact_points(sh)
            if len(P) >= 8 and np.ptp(P[:, 1]) >= 300:
                top, v = shot_inputs(sh)
                rows.append((sh, P, top, v))
        return rows

    @staticmethod
    def _feats(top, v, t):
        one = np.ones_like(t)
        return np.stack([one, top * one, v * one, t, v * t, top * t, 0.5 * t * t], 1)

    @staticmethod
    def _solve(rows):
        A = np.vstack([PhysModel._feats(top, v, P[:, 0]) for _, P, top, v in rows])
        b = np.concatenate([P[:, 2] for _, P, _, _ in rows])
        ky, *_ = np.linalg.lstsq(A, b, rcond=None)
        X = np.vstack([np.c_[np.ones(len(P)), P[:, 0], sh.get("platform_vx", 0.0) * P[:, 0]] for sh, P, _, _ in rows])
        bx = np.concatenate([P[:, 1] - sh["platform_cx"] for sh, P, _, _ in rows])
        kx, *_ = np.linalg.lstsq(X, bx, rcond=None)
        return ky, kx

    @staticmethod
    def fit(shots, min_shots=6):
        rows = PhysModel._rows(shots)
        if len(rows) < min_shots:
            return None
        ky, kx = PhysModel._solve(rows)
        # leave-one-out: path error, and crossing error on the shots whose flight reached the rim line
        path, cross = [], []
        for i, (sh, P, top, v) in enumerate(rows):
            k2, x2 = PhysModel._solve(rows[:i] + rows[i + 1:])
            m = PhysModel({"ky": k2.tolist(), "kx": x2.tolist()})
            path.append(float(np.sqrt(np.mean((PhysModel._feats(top, v, P[:, 0]) @ k2 - P[:, 2]) ** 2))))
            xa, _ = actual_crossing(sh)
            c = m.crossing(sh["rim"]["top"], top, v, sh["platform_cx"], sh.get("platform_vx", 0.0))
            if xa is not None and c is not None:
                cross.append(c[0] - xa)
        ce = np.array(cross)
        # the median absolute error: a few 'actual' crossings are themselves badly extrapolated
        err = float(np.median(np.abs(ce))) * 1.5 if len(ce) else 30.0
        return PhysModel({"ky": ky.tolist(), "kx": kx.tolist(), "shots": len(rows), "g": round(float(ky[6]), 1),
                          "vx": round(float(kx[1]), 1), "platform_vx_carry": round(float(kx[2]), 3), "loo_path_px": round(float(np.mean(path)), 1),
                          "loo_crossing_err_px": [round(float(e), 1) for e in ce], "crossing_err_px": round(err, 1),
                          "fitted": datetime.now().strftime("%Y-%m-%d %H:%M")})

    def at(self, top, v, pcx, ts, vx=0.0):
        y = self._feats(top, v, np.asarray(ts, float)) @ self.ky
        x = pcx + self.kx[0] + (self.kx[1] + self.kx[2] * vx) * np.asarray(ts, float)
        return x, y

    def crossing(self, line_y, top, v, pcx, vx=0.0):
        """(x, T, error) where the ball comes DOWN through height line_y, or None."""
        c0, c1, c2, c3, c4, c5, g = self.ky
        a, b, c = 0.5 * g, c3 + c4 * v + c5 * top, c0 + c1 * top + c2 * v - line_y
        disc = b * b - 4 * a * c
        if a <= 0 or disc < 0:
            return None
        T = (-b + np.sqrt(disc)) / (2 * a)
        if not 0.3 < T < 4:
            return None
        return float(pcx + self.kx[0] + (self.kx[1] + self.kx[2] * vx) * T), float(T), float(self.err)


def load_time_model():
    """The model used to plan shots: the physics model once it has enough shots, else the time model."""
    cfg = load_cfg()
    if cfg.get("phys_model"):
        return PhysModel(cfg["phys_model"])
    d = cfg.get("time_model")
    return TimeModel(d) if d else None


def load_shots():
    return json.loads(SHOTS.read_text()) if SHOTS.exists() else []


def save_shot(shot):
    shots = load_shots()
    shots.append(shot)
    SHOTS.write_text(json.dumps(shots, indent=1))
    return shots


# ------------------------------------------------------------------------------------------ session
class Session:
    def __init__(self, mon):
        from pynput import keyboard, mouse

        self.mouse_mod = mouse
        self.m = mouse.Controller()
        self.mon = mon
        self.state = {"paused": False, "quit": False}
        keyboard.Listener(on_press=self._key).start()
        self.log_dir = HERE / "logs" / f"hoops_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, k):
        from pynput import keyboard

        if k == keyboard.Key.f8:
            self.state["paused"] = not self.state["paused"]
            print("PAUSED" if self.state["paused"] else "RUNNING")
        elif k == keyboard.Key.esc:
            self.state["quit"] = True
            return False

    def check(self):
        while self.state["paused"] and not self.state["quit"]:
            time.sleep(0.05)
        if self.state["quit"]:
            raise SystemExit("stopped")

    # -- measuring ------------------------------------------------------------------------------
    FREEZE_S = 0.2  # no new picture for this long = frozen (game or screen)

    def watch(self, court, min_s=4.0, max_s=15.0, overlap=1.0, interrupt=None):
        """
        Map the platform's cycle + the orange scenery (so the ball can be found). The platform speeds
        up between rounds, so the watch lasts until a whole cycle + `overlap` s has been seen and the
        recording repeats cleanly (like the fishing map). Frozen frames are skipped; a freeze longer
        than FREEZE_S restarts the mapping (if the game itself paused, the old timing is wrong).
        interrupt(): when it turns true (a shot was released while mapping) the watch ends at once with
        what it has ('partial': the platform's motion only around now) so that shot can be followed.
        """
        for attempt in range(4):
            ts, ys, frames, plat, rim, hearts = [], [], [], None, None, None
            rim_s = []  # (t, left, top): the hoop can swing left / right
            pxs = []  # platform centre x per sample: the platform can swing sideways too
            start = time.perf_counter()
            cyc, froze, next_fit = None, False, start + min_s
            while time.perf_counter() - start < max_s:
                self.check()
                t, img = court.grab()
                if not court.fresh:
                    if court.frozen_for > self.FREEZE_S and ts:
                        froze = True
                        break
                    continue
                p = court.platform(img)
                if p:
                    ts.append(t)
                    ys.append(p["top"])
                    pxs.append((p["left"] + p["right"]) / 2)
                    plat = p
                if interrupt is not None and interrupt() and len(ts) >= 6 and rim is not None and frames:
                    static = hd.orange_mask(np.stack(frames)).mean(0) > 0.5
                    return {"cycle": LocalCycle(ts, ys, (load_cfg().get("platform_motion") or {}).get("period_s", 5.0)),
                            "platform": plat, "rim": rim, "static": static, "hearts": hearts,
                            "watched_s": round(ts[-1] - ts[0], 2), "partial": True}
                if len(frames) < 60 and len(ts) % 3 == 0:
                    frames.append(img)
                if rim is None or len(ts) % 2 == 0:
                    r_ = court.rim(img)
                    if r_:
                        rim_s.append((t, r_["left"], r_["top"]))
                        if rim is None:
                            rim, rim_t = r_, t
                if hearts is None:
                    hearts = hd.find_hearts(img)
                if t >= next_fit and len(ts) >= 40:
                    next_fit = t + 0.5
                    c = Cycle(ts, ys)
                    if ts[-1] - ts[0] >= c.period + overlap and c.repeat_rms is not None and c.repeat_rms < 6:
                        cyc = c
                        break
            if froze:
                print(f"   screen froze for {court.frozen_for:.2f}s while mapping - starting the map again")
                continue
            if len(ts) < 40 or rim is None:
                return None
            cyc = cyc or Cycle(ts, ys)
            static = hd.orange_mask(np.stack(frames)).mean(0) > 0.5
            out = {"cycle": cyc, "platform": plat, "rim": rim, "static": static, "hearts": hearts,
                   "watched_s": round(ts[-1] - ts[0], 2)}
            if len(pxs) >= 20 and np.ptp(pxs) > 15:
                out["plat_motion"] = RimMotion(ts, pxs)  # same back-and-forth fit, on the centre x
            lefts = np.array([r_[1] for r_ in rim_s])
            tops = np.array([r_[2] for r_ in rim_s], float)
            if len(rim_s) >= 20 and (np.ptp(lefts) > 15 or np.ptp(tops) > 10):
                ts_r = [r_[0] for r_ in rim_s]
                rm = RimMotion(ts_r, lefts)
                out["rim_motion"] = rm
                out["rim"] = dict(rim)  # reference: the first rim seen (the motions give the offsets)
                msg = f"   hoop moves: sideways {np.ptp(lefts):.0f}px"
                if np.ptp(tops) > 10:
                    out["rim_motion_y"] = RimMotion(ts_r, tops)
                    msg += f", up/down {np.ptp(tops):.0f}px"
                print(msg + f" (cycle {rm.period:.2f}s)")
                worst = max(rm.rms, out["rim_motion_y"].rms if "rim_motion_y" in out else 0)
                if worst > 8:
                    print(f"   (the hoop's motion doesn't fit a smooth back-and-forth well: {worst:.0f}px)")
            return out
        return None

    def follow_shot(self, court, t_release, info, seconds=4.2, keep=None, stop=None):
        """Track the ball after a release at FULL resolution over just the court; returns
        (points [(s, x, y)], lives_after). keep: dict filled with platform samples + frames (report)."""
        pts = []
        reg = court.court_region(info)
        half = (info["platform"]["right"] - info["platform"]["left"]) / 2
        far_right = (info["plat_motion"].hi + half) if info.get("plat_motion") else info["platform"]["right"]
        x_min = int(far_right) + 30 - reg["left"]  # right of the character, wherever the platform swings
        first, static, tentative = [], None, None
        n_fr = 0
        end = t_release + seconds
        if keep is not None:
            keep["frame_geom"] = (reg["left"], reg["top"], 1.0)
        while time.perf_counter() < end:
            if stop is not None and stop() and time.perf_counter() - t_release > 2.3:
                break  # the next shot has started (the ball has reached the hoop by now)
            t, img = court.grab_full(reg)
            if not court.fresh:
                continue
            s_ = t - t_release
            if static is None:
                # scenery that is orange (title, rim, board): what stays put in the first frames
                first.append(hd.orange_mask(img))
                if len(first) >= 6:
                    static = np.mean(first, 0) > 0.8
                    # the HUD corners (score balls top-left, title / hearts / reward top-right) flicker:
                    # never the ball. The rest of the top of the screen stays open - high shots go there.
                    hx = lambda x: int(np.clip(x - reg["left"], 0, static.shape[1]))
                    hy = lambda y: int(np.clip(y - reg["top"], 0, static.shape[0]))
                    m_ = self.mon
                    static[:hy(m_["top"] + 150), :hx(m_["left"] + 300)] = True
                    static[:hy(m_["top"] + 250), hx(m_["left"] + m_["width"] - 420):] = True
                continue
            # several orange blobs can show up (HUD icons, flickering text): follow the one that
            # continues the ball's path; the ball starts at the character
            st_ = static
            if info.get("rim_motion"):
                # a moving hoop isn't in the 'static' scenery: blank its rim strip where it is now - the
                # latest measured rim if recent, else the motion map - or its orange highlight gets
                # followed instead of the ball. The ball is far bigger than the strip, so it's still
                # found when it passes through the rim.
                rt_ = (keep or {}).get("rim_track") or []
                if rt_ and s_ - rt_[-1][0] < 0.15:
                    rl, rtop = rt_[-1][1], rt_[-1][2]
                else:
                    r_ = rim_shift(info, t)
                    rl, rtop = r_["left"], r_["top"]
                w_ = info["rim"]["right"] - info["rim"]["left"]
                st_ = static.copy()
                y0_, y1_ = int(rtop - reg["top"] - 14), int(rtop - reg["top"] + 22)
                x0_, x1_ = int(rl - reg["left"] - 16), int(rl + w_ - reg["left"] + 16)
                st_[max(0, y0_):max(0, y1_), max(0, x0_):max(0, x1_)] = True
            cands = hd.find_balls(img, st_, x_min, 480, y_min=0)
            b = None
            if cands:
                if pts:
                    (sp, xp, yp) = pts[-1]
                    vx_ = (pts[-1][1] - pts[-2][1]) / max(1e-3, pts[-1][0] - pts[-2][0]) if len(pts) >= 2 else 700.0
                    vy_ = (pts[-1][2] - pts[-2][2]) / max(1e-3, pts[-1][0] - pts[-2][0]) if len(pts) >= 2 else 0.0
                    dt_ = s_ - sp
                    # follow the arc (gravity ~1240 px/s2): the ball can vanish for a while above the
                    # screen / behind the HUD and must be picked up again where it falls back into view
                    px = xp - reg["left"] + vx_ * dt_
                    py = yp - reg["top"] + vy_ * dt_ + 0.5 * 1240.0 * dt_ * dt_
                    c_ = min(cands, key=lambda c: np.hypot(c[0] - px, c[1] - py))
                    if np.hypot(c_[0] - px, c_[1] - py) < 160 + 250 * max(0.0, dt_ - 0.1):
                        b = c_
                else:
                    # not locked on yet: accept a blob once it has moved RIGHT across two frames
                    # (the ball may first appear anywhere - on high shots it is above the HUD line
                    # while it leaves the character's hands); static HUD bits never move like that
                    if tentative is not None:
                        c_ = min(cands, key=lambda c: np.hypot(c[0] - tentative[1], c[1] - tentative[2]))
                        if 8 < c_[0] - tentative[1] < 120 and abs(c_[1] - tentative[2]) < 120:
                            pts.append((tentative[0], tentative[1] + reg["left"], tentative[2] + reg["top"]))
                            b = c_
                    if b is None:
                        tentative = (round(s_, 4), *min(cands, key=lambda c: c[0]))
            if b:
                pts.append((round(s_, 4), b[0] + reg["left"], b[1] + reg["top"]))
            if keep is not None and info.get("rim_motion") and n_fr % 2 == 0:
                rr = hd.find_rim(img, x_from=0.4)
                if rr:
                    # the orange ball is about as wide as a rim: keep only rims near where the hoop should be
                    ex_ = rim_shift(info, t)
                    if np.hypot(rr["left"] + reg["left"] - ex_["left"], rr["top"] + reg["top"] - ex_["top"]) > 60:
                        rr = None
                if rr:
                    keep.setdefault("rim_track", []).append((round(s_, 4), rr["left"] + reg["left"], rr["top"] + reg["top"]))
            n_fr += 1
            if keep is not None:
                if s_ < 0.6:
                    pl = hd.find_platform(img, x_to=min(1.0, (info["platform"]["right"] + 60 - reg["left"]) / reg["width"]))
                    if pl:
                        keep.setdefault("platform", []).append((s_, pl["top"] + reg["top"]))
                if 0.6 <= s_ <= 2.8 and len(keep.get("frames", [])) < 90:
                    keep.setdefault("frames", []).append((s_, img[::2, ::2]))  # half size to save memory
        lives = None
        if info["hearts"]:
            lives = hd.count_hearts(court.grab()[1], info["hearts"][1])
        return pts, lives

    @staticmethod
    def until_hoop(pts, rim, start_x):
        """Flight points from when the ball is clear of the character (start_x) until it reaches the
        hoop (bounces / the net change its path)."""
        out = []
        for i, (s, x, y) in enumerate(pts):
            if x < start_x and not out:
                continue
            if out and (x < out[-1][1] - 8 or x > rim["right"] + BALL_R):
                break  # going back left = bounced; past the backboard
            if len(out) >= 3 and out[-1][2] > out[-3][2] + 40 and y < out[-1][2] - 20:
                break  # was falling fast, now going up = bounced
            if y > rim["top"] - 1.2 * BALL_R and x > rim["left"] - BALL_R:
                break  # reached the rim
            out.append([s, x, y])
        return out

    @staticmethod
    def went_in_moving(pts, rim_at):
        """went_in for a moving hoop: rim_at(s) gives the rim when the ball is at time s."""
        for (s0, x0, y0), (s1, x1, y1) in zip(pts, pts[1:]):
            r = rim_at((s0 + s1) / 2)
            if y0 < r["top"] <= y1:
                xc = x0 + (x1 - x0) * (r["top"] - y0) / max(1e-6, y1 - y0)
                if r["left"] < xc < r["right"]:
                    return True
        return False

    @staticmethod
    def went_in(pts, rim):
        """Did the ball centre come down through the rim's opening?"""
        for (s0, x0, y0), (s1, x1, y1) in zip(pts, pts[1:]):
            if y0 < rim["top"] <= y1:
                xc = x0 + (x1 - x0) * (rim["top"] - y0) / max(1e-6, y1 - y0)
                if rim["left"] < xc < rim["right"]:
                    return True
        return False

    def record(self, info, t_release, pts, lives_before, lives_after, source, rim_track=None):
        cyc, rim = info["cycle"], info["rim"]
        rim_note = None
        went_in_moving = None
        if info.get("rim_motion"):
            # a moving hoop: judge the shot against where the hoop was when the ball came down -
            # measured during the flight when possible, else from the motion map
            w = info["rim"]["right"] - info["rim"]["left"]
            tr = np.array(rim_track, float) if rim_track and len(rim_track) >= 3 else None

            def rim_at(s_):
                if tr is not None and tr[0, 0] - 0.2 <= s_ <= tr[-1, 0] + 0.2:
                    left, top_ = float(np.interp(s_, tr[:, 0], tr[:, 1])), float(np.interp(s_, tr[:, 0], tr[:, 2]))
                    return dict(info["rim"], left=left, right=left + w, top=top_, y=top_ + 6)
                return rim_shift(info, t_release + s_)

            s_c = next((s1 for (s0, x0, y0), (s1, x1, y1) in zip(pts, pts[1:])
                        if y0 < rim_at((s0 + s1) / 2)["top"] <= y1), 1.9)
            mapped = rim_shift(info, t_release + s_c)
            rim = rim_at(s_c)
            if tr is not None:
                rim_note = round(float(np.hypot(mapped["left"] - rim["left"], mapped["top"] - rim["top"])), 1)
            went_in_moving = self.went_in_moving(pts, rim_at)
            rim = {k: (round(float(v), 1) if isinstance(v, (float, np.floating)) else v) for k, v in rim.items()}
        top, pv = cyc.top(t_release), cyc.speed(t_release)
        plat = info["platform"]
        flight = self.until_hoop(pts, rim, plat_cx(info, t_release) + 170)
        shot = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "source": source, "t_release": round(t_release, 4),
                "platform_top": round(top, 1), "platform_speed": round(pv, 1),
                "platform_cx": round(plat_cx(info, t_release), 1), "platform_vx": round(plat_vx(info, t_release), 1),
                "rim": rim,
                "went_in": went_in_moving if went_in_moving is not None else self.went_in(pts, rim),
                "rim_map_error_px": rim_note,
                "rim_track": [list(r) for r in rim_track] if rim_track else None,
                "lives_before": lives_before, "lives_after": lives_after,
                "points": flight, "all_points": [list(p) for p in pts]}
        return shot


def contact_and_crossing(shot):
    """
    The ball's own arc, fitted on its clean flight; the first point that leaves that arc by > 20 px is
    where it hit something. Where it came down = its arc (from just before the contact) extended to the
    rim line. Returns (contact (x, y, s, where) or None, crossing x or None, how).
    """
    rim = shot["rim"]
    w = rim["right"] - rim["left"]
    pts = [p for p in shot["all_points"] if p[1] > shot["platform_cx"] + 170]
    if len(pts) < 8:
        return None, None, "ball not tracked well enough"
    k = next((i for i, p in enumerate(pts) if p[1] >= rim["left"] - 3 * BALL_R), len(pts))
    if k < 6:
        return None, None, "too few points before the hoop"
    s_, x_, y_ = np.array(pts[:k]).T
    cx, cy = np.polyfit(s_, x_, 1), np.polyfit(s_, y_, 2)
    contact, last = None, k - 1
    off = [np.hypot(np.polyval(cx, p[0]) - p[1], np.polyval(cy, p[0]) - p[2]) for p in pts]
    xmax = -1e9
    for i in range(1, len(pts)):
        s1, x1, y1 = pts[i]
        xmax = max(xmax, pts[i - 1][1])
        near = pts[i - 1][1] >= rim["left"] - 2 * BALL_R  # contacts only happen at the hoop
        if not near:
            continue
        back = x1 < xmax - 15  # bounced back left (rim / backboard)
        stalled = (y1 > rim["top"] - 1.6 * BALL_R and i >= 2 and pts[i - 1][2] - pts[i - 2][2] > 10
                   and y1 - pts[i - 1][2] < 4)  # stopped falling at rim height: landed on the rim
        if back or stalled:
            if back:
                i = max(range(i), key=lambda j: pts[j][1]) + 1  # the contact was at the rightmost point
            s0, x0, y0 = pts[i - 1]
            where = ("FRONT of the rim (short)" if x0 < rim["left"] + 0.35 * w else
                     "BACK of the rim / backboard (long)" if x0 > rim["left"] + 0.55 * w else "middle of the rim")
            contact = (x0, y0, s0, where)
            break
        last = i
    # local arc over the last clean points, extended to the rim line
    seg = np.array(pts[max(0, last - 7): last + 1])
    if len(seg) >= 4:
        lx, ly = np.polyfit(seg[:, 0], seg[:, 1], 1), np.polyfit(seg[:, 0], seg[:, 2], 2)
    else:
        lx, ly = cx, cy
    a, b, c = ly[0], ly[1], ly[2] - rim["top"]
    disc = b * b - 4 * a * c
    if a <= 0 or disc < 0:
        return contact, None, "its arc never reaches the rim line"
    sc = (-b + np.sqrt(disc)) / (2 * a)
    return contact, float(np.polyval(lx, sc)), "its arc reached the rim line"


def first_contact(shot):
    return contact_and_crossing(shot)[0]


def actual_crossing(shot):
    _, x, how = contact_and_crossing(shot)
    return x, how


def analyze(shot, model, cfg=None):
    """Explain a shot: timing, platform prediction, model. Returns printable lines."""
    rim, p = shot["rim"], shot.get("planned")
    lo, hi = rim["left"] + BALL_R * FRONT_CLEAR, rim["right"] - BALL_R * BACK_CLEAR
    centre = (lo + hi) / 2
    lines = [f"SHOT {shot['time']} ({shot['source']}): " + ("IN" if shot["went_in"] else "MISSED")
             + (f", lives {shot['lives_before']} -> {shot['lives_after']}" if shot.get("lives_after") is not None else "")]
    lines.append(f"  rim x {rim['left']:.0f}-{rim['right']:.0f}, top y {rim['top']:.0f} -> the ball centre must come down "
                 f"between x {lo:.0f} and {hi:.0f} (centre {centre:.0f})")
    top_m, pv_m = shot.get("platform_top_measured"), shot.get("platform_speed_measured")
    top_c, pv_c = shot["platform_top"], shot["platform_speed"]
    cx = shot["platform_cx"]
    if p:
        lines.append(f"  release: planned {p['t_release']:.3f}, actual {shot['t_release']:.3f} "
                     f"({(shot['t_release'] - p['t_release']) * 1000:+.1f} ms)")
        lines.append(f"  platform at release: planned top {p['platform_top']:.0f} ({p['platform_speed']:+.0f}px/s), "
                     f"cycle map says {top_c:.0f} ({pv_c:+.0f}px/s)"
                     + (f", measured live {top_m:.0f} ({pv_m:+.0f}px/s) -> cycle-map error {top_c - top_m:+.0f}px"
                        if top_m is not None else ""))
    top_use = top_m if top_m is not None else top_c
    pv_use = pv_m if pv_m is not None else pv_c
    x_act, how = actual_crossing(shot)
    contact = first_contact(shot)
    if contact and not shot["went_in"]:
        lines.append(f"  first contact at ({contact[0]:.0f},{contact[1]:.0f}) {contact[2]:.2f}s after release: {contact[3]}")
    x_mod = model.crossing(rim["top"], top_use, cx, pv_use)
    x_mod = x_mod[0] if x_mod else None
    if x_act is not None:
        side = "short (front of the rim)" if x_act < lo else "long (back of the rim / board)" if x_act > hi else "inside"
        lines.append(f"  ball: {how}: x {x_act:.0f} -> {x_act - centre:+.0f}px from centre, {side}")
    else:
        lines.append(f"  ball: {how}")
    h = height_over_rim(shot)
    if h is not None:
        made = [(shot_speed(sh), height_over_rim(sh)) for sh in load_shots() if sh.get("went_in") and sh is not shot]
        lines.append(f"  ball passed over the rim centre {h:+.0f}px above the rim top, platform speed at release "
                     f"{shot_speed(shot):+.0f}px/s" + (f" | baskets so far: " + ", ".join(
                         f"{v:+.0f}px/s -> {hh:+.0f}px" for v, hh in made if hh is not None) if made else ""))
    if p and p.get("x_cross") is not None and x_act is not None and x_mod is not None:
        total = x_act - p["x_cross"]
        plat_part = x_mod - p["x_cross"]
        model_part = x_act - x_mod
        lines.append(f"  error vs plan {total:+.0f}px = platform/timing {plat_part:+.0f}px (the platform wasn't where the "
                     f"cycle map said) + shot model {model_part:+.0f}px (the arc itself)")
        if abs(model_part) >= abs(plat_part):
            if not model.speed_known and abs(pv_use - np.mean(model.d.get("platform_speeds_seen", [pv_use]))) > 40:
                lines.append(f"  -> mostly the MODEL. This shot was released at platform speed {pv_use:+.0f}px/s; the model "
                             f"has only seen {model.d.get('platform_speeds_seen')} - the platform's motion probably "
                             "carries into the jump. This shot is now part of the data, so the model learns it.")
            else:
                lines.append("  -> mostly the MODEL (the arc). This shot is now part of the fit.")
        else:
            lines.append("  -> mostly the PLATFORM PREDICTION / TIMING: the cycle map or the release timing is off.")
    elif x_mod is not None and x_act is not None:
        lines.append(f"  the model, for the platform as it really was, predicted x {x_mod:.0f} ({x_act - x_mod:+.0f}px off)")
    return lines


def report_images(shot, model, keep, mon, out_dir, n):
    """Overlay of planned / model / real path + frames of the ball at the hoop."""
    from PIL import Image, ImageDraw

    frames = keep.get("frames") or []
    if not frames:
        return
    gx, gy, _ = keep.get("frame_geom", (mon["left"], mon["top"], 1.0))
    hx = lambda x: (x - gx) / 2
    hy = lambda y: (y - gy) / 2
    base = min(frames, key=lambda f: abs(f[0] - 1.0))[1]
    im = Image.fromarray(base)
    d = ImageDraw.Draw(im)
    rim = shot["rim"]
    d.rectangle([hx(rim["left"]), hy(rim["top"]) - 2, hx(rim["right"]), hy(rim["top"]) + 6], outline=(0, 255, 0), width=2)
    for lab, top, pv, col in (("plan", (shot.get("planned") or {}).get("platform_top"), (shot.get("planned") or {}).get("platform_speed"), (0, 255, 0)),
                              ("model", shot.get("platform_top_measured") or shot["platform_top"],
                               shot.get("platform_speed_measured") or shot["platform_speed"], (255, 255, 0))):
        if top is None:
            continue
        path = [model.path(s_, top, shot["platform_cx"], pv) for s_ in np.arange(0.5, 2.4, 0.02)]
        d.line([(hx(x), hy(y)) for x, y in path], fill=col, width=1)
    for s_, x, y in shot["all_points"]:
        d.ellipse([hx(x) - 2, hy(y) - 2, hx(x) + 2, hy(y) + 2], outline=(255, 0, 255))
    d.text((5, 5), "green = planned path, yellow = model for the real platform, magenta = real ball", fill=(255, 255, 255))
    im.save(out_dir / f"shot{n:02d}_paths.png")
    near = [f for f in frames if 1.2 <= f[0] <= 2.6][::3][:10]
    if near:
        x0, x1 = int(hx(rim["left"]) - 90), int(hx(rim["right"]) + 40)
        y0, y1 = int(hy(rim["top"]) - 110), int(hy(rim["top"]) + 60)
        tiles = [Image.fromarray(f[1]).crop((x0, y0, x1, y1)) for f in near]
        w, h = tiles[0].size
        sheet = Image.new("RGB", (w * len(tiles), h + 14))
        for i, (t_, f) in enumerate(zip(tiles, near)):
            sheet.paste(t_, (i * w, 14))
            ImageDraw.Draw(sheet).text((i * w + 2, 1), f"{f[0]:.2f}s", fill=(255, 0, 255))
        sheet.save(out_dir / f"shot{n:02d}_at_hoop.png")


def height_over_rim(shot):
    """How high (px) the ball was above the rim top when it first passed over the rim's centre."""
    rim = shot["rim"]
    xc = (rim["left"] + rim["right"]) / 2
    a = [p for p in shot["all_points"] if p[1] > shot["platform_cx"] + 170]
    for (s0, x0, y0), (s1, x1, y1) in zip(a, a[1:]):
        if x0 < xc <= x1:
            return rim["top"] - (y0 + (y1 - y0) * (xc - x0) / (x1 - x0))
    return None


def shot_speed(shot):
    return shot.get("platform_speed_measured") or shot["platform_speed"]


def plan_time(tm, info, now):
    """Release moment whose ball (time model) comes down through the middle of the rim's window.
    Returns (plan, why)."""
    cyc, rim = info["cycle"], info["rim"]
    pcx = (info["platform"]["left"] + info["platform"]["right"]) / 2
    lo, hi = rim["left"] + BALL_R * FRONT_CLEAR, rim["right"] - BALL_R * BACK_CLEAR
    centre = (lo + hi) / 2
    best, near = [], []
    rm = info.get("rim_motion")
    # a swinging hoop: look further ahead, the platform's and the hoop's cycles line up only now and then
    horizon = max(cyc.period, 2 * rm.period) if rm else cyc.period
    for t_r in np.arange(now + 0.35, now + 0.35 + horizon, 0.005):
        top, v = cyc.top(t_r), cyc.speed(t_r)
        pcx = plat_cx(info, t_r)
        line = rim["top"]
        c = None
        for _ in range(3):  # the hoop's height when the ball arrives depends on when it arrives
            c = (tm.crossing(line, top, v, pcx, plat_vx(info, t_r)) if isinstance(tm, PhysModel) else
                 tm.crossing(line, top, v, pcx))
            if c is None or not info.get("rim_motion_y"):
                break
            line = rim_top_at(info, t_r + c[1])
        if c is None:
            continue
        dx = float(rm.left(t_r + c[1])) - rim["left"] if rm else 0.0  # where the hoop is when the ball arrives
        row = (abs(c[0] - dx - centre), t_r, c[0], c[2], top, v, c[1], dx)
        near.append(row)
        if lo <= c[0] - dx <= hi:
            best.append(row)
    guess = False
    if not best:
        if not near:
            return None, "the model has no data for this hoop position yet (it comes down outside the recorded flights)"
        # nothing lands inside by the model: take the release that comes closest - a best guess. The
        # model is unsure here anyway (few shots at this hoop height), and the shot teaches it.
        best, guess = near, True
    m = min(b[0] for b in best)
    d, t_r, xc, err, top, v, T, dx = min((b for b in best if b[0] <= m + 4), key=lambda b: b[1])
    return {"t_release": t_r, "x_cross": xc, "off_centre": xc - dx - centre, "platform_top": top,
            "platform_speed": v, "model_error_px": err, "arrive_s": T, "window": [lo + dx, hi + dx],
            "hoop_shift": dx, "guess": guess}, None


def plan_by_speed(info, now, tol=40.0):
    """
    The game aims the throw at the hoop itself; what decides a basket is the platform's motion at
    release (2026-11-21: the faster it rose, the higher the ball arrived). So: release when the
    platform moves like it did for the shots that went in.
    """
    makes = [sh for sh in load_shots() if sh.get("went_in")]
    if not makes:
        return None, "no basket recorded yet - nothing to copy (use Calibrate or free shots first)"
    target = float(np.mean([shot_speed(sh) for sh in makes]))
    cyc = info["cycle"]
    ts = np.arange(now + 0.35, now + 0.35 + cyc.period, 0.005)
    sp = np.array([cyc.speed(t) for t in ts])
    i = int(np.argmin(np.abs(sp - target)))
    if abs(sp[i] - target) > tol:
        return None, (f"the platform never moves at {target:+.0f}px/s this round (closest {sp[i]:+.0f}px/s) - "
                      "it changes speed between rounds")
    t_r = float(ts[i])
    return {"t_release": t_r, "platform_top": cyc.top(t_r), "platform_speed": float(sp[i]),
            "target_speed": target, "makes": len(makes)}, None


def prompt_line(shot, model=None):
    res = "IN" if shot["went_in"] else "miss"
    if shot["lives_before"] is not None and shot["lives_after"] is not None:
        res += f" (lives {shot['lives_before']}->{shot['lives_after']})"
    extra = ""
    if model and shot["points"]:
        xc = model.crossing(shot["rim"]["top"], shot["platform_top"], shot["platform_cx"], shot["platform_speed"])
        if xc:
            extra = f" | model says it crossed the rim line at x {xc[0]:.0f} (rim {shot['rim']['left']:.0f}-{shot['rim']['right']:.0f})"
    h = height_over_rim(shot)
    extra += f" | over the rim centre {h:+.0f}px above the rim" if h is not None else ""
    return (f"shot: platform top {shot['platform_top']:.0f} moving {shot['platform_speed']:+.0f}px/s, "
            f"{len(shot['points'])} flight points -> {res}{extra}")


def log_round(info):
    """Remember each round's platform cycle, to see how it changes between rounds."""
    cfg = load_cfg()
    c = info["cycle"]
    lo, hi = c.range
    rounds = cfg.setdefault("rounds", [])
    prev = rounds[-1] if rounds else None
    rounds.append({"time": datetime.now().strftime("%H:%M:%S"), "period_s": round(c.period, 3),
                   "top_range": [round(lo), round(hi)], "repeat_rms_px": c.repeat_rms and round(c.repeat_rms, 1),
                   "rim": info["rim"], "lives": info["hearts"][0] if info["hearts"] else None})
    cfg["rounds"] = rounds[-200:]
    save_cfg(cfg)
    change = ""
    if prev:
        change = f" (previous round {prev['period_s']:.2f}s: {(c.period / prev['period_s'] - 1) * 100:+.1f}%)"
    print(f"   platform: top {lo:.0f}-{hi:.0f}, cycle {c.period:.2f}s{change}, mapped from {info['watched_s']}s "
          f"of fresh frames (repeats within {c.repeat_rms:.1f}px)")


def refit(cfg=None):
    cfg = load_cfg()  # fresh: other parts (round log) write the same file
    pm = PhysModel.fit(load_shots())
    if pm:
        cfg["phys_model"] = pm.d
        save_cfg(cfg)
        print(f"   physics model from {pm.d['shots']} shots: sideways {pm.d['vx']:.0f}px/s, gravity {pm.d['g']:.0f}px/s2, "
              f"path error on unseen shots {pm.d['loo_path_px']}px, at the rim ~{pm.d['crossing_err_px']:.0f}px "
              f"(each: {pm.d['loo_crossing_err_px']})")
        cfg = load_cfg()
    tm = TimeModel.fit(load_shots())
    if tm:
        cfg["time_model"] = tm.d
        save_cfg(cfg)
        e = tm.err
        print(f"   time model from {tm.d['shots']} shots: covers {tm.T[0]:.2f}-{tm.T[-1]:.2f}s after release, "
              f"error on unseen shots {e.min():.0f}-{e.max():.0f}px (median {np.median(e):.0f}px)"
              + (f", ignored as bad data: {tm.d['dropped']}" if tm.d.get("dropped") else ""))
        cfg = load_cfg()
    shots = [s for s in load_shots() if len(s["points"]) >= 6]
    if not shots:
        return None
    model = Model.fit(shots)
    # what matters is where the ball comes down at the rim: measure the model's error there on every
    # shot (with the platform where it really was) and correct for it
    errs = []
    for sh in shots:
        xa, _ = actual_crossing(sh)
        top = sh.get("platform_top_measured") or sh["platform_top"]
        pv = sh.get("platform_speed_measured") or sh["platform_speed"]
        xm = model.crossing(sh["rim"]["top"], top, sh["platform_cx"], pv)
        if xa is not None and xm is not None:
            errs.append(xa - xm[0])
    if errs:
        model.d["x_bias"] = round(float(np.median(errs)), 1)
        model.d["rim_errors_px"] = [round(e, 1) for e in errs]
    cfg["shot_model"] = model.d
    save_cfg(cfg)
    d = model.d
    print(f"   shot model from {d['shots']} shots: fit rms x {d['rms_x_px']}px y {d['rms_y_px']}px, "
          f"correction at the rim {d.get('x_bias', 0):+.0f}px (errors {d.get('rim_errors_px')}), "
          f"platform speeds seen {d['platform_speeds_seen']} px/s, platform motion carried into the jump: "
          + (f"yes, k0={d['k0']} k1={d['k1']}" if d["speed_known"] else "not known yet (need shots at different platform speeds)"))
    return model


# --------------------------------------------------------------------------------------- calibrate
def calibrate(ui):
    """You shoot; every release is recorded and the model refitted."""
    from pynput import mouse

    sess = Session(ui["monitor"])
    releases = deque()
    mon = ui["monitor"]

    def on_click(x, y, button, pressed):
        if not pressed and button == mouse.Button.left and \
                mon["left"] <= x < mon["left"] + mon["width"] and mon["top"] <= y < mon["top"] + mon["height"]:
            releases.append(time.perf_counter())

    mouse.Listener(on_click=on_click).start()
    cfg = load_cfg()
    print("CALIBRATING - shoot normally whenever you like. Shots at different platform heights and while it's\n"
          "moving up AND down teach the most. Esc to finish.")
    with mss_instance() as sct:
        court = Court(sct, ui["monitor"])
        info = None
        while True:
            sess.check()
            if info is None:
                print("   mapping the platform (a shot now is still recorded)")
                releases.clear()
                info = sess.watch(court, interrupt=lambda: bool(releases))
                if info is None:
                    print("   can't see the court - is the minigame open?")
                    time.sleep(1)
                    continue
                if info.get("partial"):
                    print(f"   shot during mapping - following it (platform measured from {info['watched_s']:.1f}s of samples)")
                else:
                    log_round(info)
                    print(f"   ready - rim x {info['rim']['left']:.0f}-{info['rim']['right']:.0f} y {info['rim']['top']:.0f}. "
                          "Shoot as often as you like; after a BASKET it maps the new round by itself")
                next_check = time.perf_counter() + 1.0
            if not releases:
                if time.perf_counter() > next_check:  # the hoop moved (a basket, or a round we missed)?
                    next_check = time.perf_counter() + 1.0
                    _, img_c = court.grab()
                    r_c = court.rim(img_c)
                    if r_c and rim_moved(info, r_c, time.perf_counter()):
                        print(f"   the hoop moved to x {r_c['left']:.0f} y {r_c['top']:.0f} - new round")
                        info = None
                        continue
                time.sleep(0.01)
                continue
            t_r = releases.popleft()
            if time.perf_counter() - t_r > 0.6:
                print("   (a release while the previous ball was still being followed came too late to track - skipped)")
                continue
            t_, img_ = court.grab()
            pl_now, rim_now = court.platform(img_), court.rim(img_)
            lo_, hi_ = info["cycle"].range
            why = ("platform not found" if pl_now is None else "hoop not found" if rim_now is None else
                   None if info.get("partial") else
                   f"platform hardly moves ({hi_ - lo_:.0f}px)" if hi_ - lo_ < 100 else
                   f"platform at {pl_now['top']:.0f}, the map says {info['cycle'].top(t_):.0f}"
                   if abs(pl_now["top"] - info["cycle"].top(t_)) > 40 else None)
            if why:
                print(f"   [{datetime.now():%H:%M:%S}] click ignored ({why}) - if that was a real shot, the map is off:"
                      " mapping again")
                info = None
                continue
            print(f"   [{datetime.now():%H:%M:%S}] shot at platform top {pl_now['top']:.0f} - following the ball")
            lives0 = hd.count_hearts(img_, info["hearts"][1]) if info["hearts"] else None
            keep = {"platform": []}
            pts, lives1 = sess.follow_shot(court, t_r, info, stop=lambda: bool(releases), keep=keep)
            shot = sess.record(info, t_r, pts, lives0, lives1, "you", keep.get("rim_track"))
            save_shot(shot)
            model = refit(cfg)
            print(prompt_line(shot, model))
            n_shot = len(load_shots())
            try:
                report_images(shot, model, keep, ui["monitor"], sess.log_dir, n_shot)
                print(f"   pictures: {sess.log_dir.name}/shot{n_shot:02d}_*.png")
            except Exception as e:  # pictures are a bonus - never stop calibrating for them
                print(f"   (no pictures: {e})")
            # new round only after a basket (hoop / platform move): then map again
            t2, img2 = court.grab()
            r2, p2 = court.rim(img2), court.platform(img2)
            if info.get("partial") or shot["went_in"] or r2 is None or p2 is None or rim_moved(info, r2, t2)                     or abs(p2["left"] - info["platform"]["left"]) > 15:
                info = None


# -------------------------------------------------------------------------------------------- play
def plan(model, info, now, margin=1.1):
    """Release time whose ball comes down through the middle of the rim. -> dict or None (+ why)."""
    cyc, rim = info["cycle"], info["rim"]
    cx = (info["platform"]["left"] + info["platform"]["right"]) / 2
    lo, hi = rim["left"] + BALL_R * FRONT_CLEAR, rim["right"] - BALL_R * BACK_CLEAR
    centre = (lo + hi) / 2  # aim at the middle of the window the ball can really fall through
    cal_pv = model.d.get("platform_speeds_seen", [0, 0])
    best, why = [], "the ball can't come down inside the rim at any platform height"
    for t_r in np.arange(now + 0.35, now + 0.35 + cyc.period, 0.005):
        top, pv = cyc.top(t_r), cyc.speed(t_r)
        if not model.speed_known and not (cal_pv[0] - 60 <= pv <= cal_pv[1] + 60):
            why = (f"the good moments are when the platform moves at speeds the model hasn't seen "
                   f"(seen {cal_pv} px/s) - record a few of your own shots with Calibrate first")
            continue
        c = model.crossing(rim["top"], top, cx, pv)
        if c is None or not (lo <= c[0] <= hi):
            continue
        best.append((abs(c[0] - centre), t_r, c[0], top, pv))
    if not best:
        return None, why
    m = min(b[0] for b in best)
    err, t_r, xc, top, pv = min((b for b in best if b[0] <= m + 6), key=lambda b: b[1])  # earliest near-best
    return {"t_release": t_r, "x_cross": xc, "off_centre": xc - centre, "platform_top": top, "platform_speed": pv}, None


def play(ui):
    cfg = load_cfg()
    if "shot_model" not in cfg:
        print("no shot model yet - run Calibrate first")
        return
    model = Model(cfg["shot_model"])
    sess = Session(ui["monitor"])
    made = taken = unknown = 0
    unseen_since = None
    print("PLAYING - F8 pause, Esc stop. Misses don't stop it any more; it stops when the game is gone.")
    with mss_instance() as sct:
        court = Court(sct, ui["monitor"])
        while True:
            sess.check()
            info = sess.watch(court)
            if info is None:
                unseen_since = unseen_since or time.time()
                if time.time() - unseen_since > 20:
                    print(f"the game is gone (game over?) - stopping. {made} baskets in {taken - unknown} tracked shots")
                    return
                print("   can't see the court - waiting")
                time.sleep(1)
                continue
            unseen_since = None
            log_round(info)
            lives0 = info["hearts"][0] if info["hearts"] else None
            if lives0 == 0:
                print("no lives left - game over")
                return
            tm = load_time_model()
            if tm is None:
                print("   no time model yet - record shots first (Calibrate / free shots)")
                return
            p, why = plan_time(tm, info, time.perf_counter())
            if p is None:
                p2, why2 = plan_by_speed(info, time.perf_counter())
                if p2 is None:
                    print(f"   no shot: {why} (and copying a basket's platform speed: {why2})")
                    return
                print(f"   {why} - best guess: release when the platform moves like it did for a basket")
                p = dict(p2, x_cross=float("nan"), off_centre=float("nan"), model_error_px=float("nan"),
                         window=[float("nan"), float("nan")], guess=True)
            elif p.get("guess"):
                print(f"   the model says nothing lands inside this rim - BEST GUESS shot (closest it gets: "
                      f"{p['off_centre']:+.0f}px from the window centre); it records the shot so the model learns this hoop")
            print(f"   rim x {info['rim']['left']:.0f}-{info['rim']['right']:.0f} y {info['rim']['top']:.0f}: release in "
                  f"{p['t_release'] - time.perf_counter():.2f}s at platform top {p['platform_top']:.0f} moving "
                  f"{p['platform_speed']:+.0f}px/s -> ball down at x {p['x_cross']:.0f} ({p['off_centre']:+.0f}px from the "
                  f"window centre, window {p['window'][0]:.0f}-{p['window'][1]:.0f}), model error ~{p['model_error_px']:.0f}px")
            # click inside the game (position doesn't matter) and release exactly on time
            pl = info["platform"]
            sess.m.position = (int((pl["left"] + pl["right"]) / 2), int(pl["top"]) - 120)
            keep = {"platform": []}
            abort = None
            while time.perf_counter() < p["t_release"] - 0.06:
                sess.check()
                if p["t_release"] - time.perf_counter() < 1.0:  # measure the platform live just before
                    t, img = court.grab()
                    if not court.fresh:
                        if court.frozen_for > 0.15:
                            abort = f"screen froze for {court.frozen_for:.2f}s right before the shot"
                            break
                        continue
                    pl_ = court.platform(img)
                    if pl_:
                        keep["platform"].append((t - p["t_release"], pl_["top"]))
                        off = [abs(top - info["cycle"].top(p["t_release"] + s_)) for s_, top in keep["platform"][-5:]]
                        if len(off) >= 4 and float(np.median(off)) > 12:
                            abort = (f"platform is {float(np.median(off)):.0f}px away from the cycle map "
                                     "(game hiccup or speed change)")
                            break
                    if info.get("rim_motion"):
                        r_ = court.rim(img)
                        if r_:
                            exp_ = rim_shift(info, t)
                            keep.setdefault("rim_pre", []).append(
                                float(np.hypot(r_["left"] - exp_["left"], r_["top"] - exp_["top"])))
                            ro = keep["rim_pre"][-5:]
                            if len(ro) >= 4 and float(np.median(np.abs(ro))) > 20:
                                abort = (f"the hoop is {float(np.median(ro)):+.0f}px from where its swing map says "
                                         "(its swing changed)")
                                break
                else:
                    time.sleep(0.002)
            if abort:
                print(f"   NOT shooting: {abort} - mapping the platform again")
                continue
            sess.m.press(sess.mouse_mod.Button.left)
            while time.perf_counter() < p["t_release"]:
                pass
            sess.m.release(sess.mouse_mod.Button.left)
            t_r = time.perf_counter()
            pts, lives1 = sess.follow_shot(court, t_r, info, keep=keep)
            shot = sess.record(info, t_r, pts, lives0, lives1, "bot", keep.get("rim_track"))
            if shot.get("rim_map_error_px") is not None:
                print(f"   hoop: the swing map was {shot['rim_map_error_px']:+.0f}px off where the hoop really was")
            shot["planned"] = {k: [round(float(x), 4) for x in v] if isinstance(v, (list, tuple, np.ndarray))
                               else round(float(v), 4) if isinstance(v, (int, float, np.number)) else v
                               for k, v in p.items()}
            # where the platform REALLY was at release: live samples just before + just after
            ps = sorted((s_ + (p["t_release"] - t_r) if s_ < 0 else s_, top) for s_, top in keep["platform"])
            ps = [(s_, top) for s_, top in ps if -0.25 <= s_ <= 0.25]
            if len(ps) >= 4:
                ss, tt = np.array(ps).T
                c = np.polyfit(ss, tt, 2)
                shot["platform_top_measured"] = round(float(np.polyval(c, 0.0)), 1)
                shot["platform_speed_measured"] = round(float(c[1]), 1)  # slope at the release moment
            untracked = len(shot["all_points"]) < 6
            if untracked:
                # the ball was lost (not a miss we know of): keep it out of the models
                shot["exclude"], shot["exclude_why"] = True, "ball not tracked"
            save_shot(shot)
            taken += 1
            if untracked:
                unknown += 1
                print(f"   ball not tracked ({len(shot['all_points'])} points) - result unknown, not used for the model"
                      f"   | {made}/{taken - unknown} in, {unknown} unknown")
            else:
                failed = not shot["went_in"]
                if shot["went_in"] and lives0 is not None and lives1 is not None and lives1 < lives0:
                    print(f"   (hearts read {lives0}->{lives1} after a basket - a misread, carrying on)")
                made += not failed
                print(prompt_line(shot, model) + f"   | {made}/{taken - unknown} in")
                if failed:
                    # keep playing; the analysis + pictures are saved for later
                    print("   MISSED:")
                    for line in analyze(shot, model):
                        print("  " + line)
                    try:
                        report_images(shot, model, keep, ui["monitor"], sess.log_dir, taken)
                        (sess.log_dir / f"shot{taken:02d}.json").write_text(json.dumps(shot, indent=1))
                        print(f"     pictures + data: {sess.log_dir.name}/shot{taken:02d}_*")
                    except Exception as e:
                        print(f"     (no pictures: {e})")
            m2 = refit(cfg)
            if m2:
                model = m2
            time.sleep(0.8)


# ------------------------------------------------------------------------------------- free shots
def free(ui, explore=14, aim_tries=6, phases=16):
    """
    Before the first basket, shots are free. Shoot at many different points of the platform's cycle
    (high / low, rising / falling) to measure the arc and how the platform's motion changes it. The
    first basket ends free mode, so the first `explore` shots avoid moments the model thinks could
    score; then it aims (up to `aim_tries` shots) - a basket proves the calibration.
    """
    sess = Session(ui["monitor"])
    print("FREE-SHOT CALIBRATION - hands off the mouse. F8 pause, Esc stop.")
    n = made = 0
    tried_phases = []
    with mss_instance() as sct:
        court = Court(sct, ui["monitor"])
        info = None
        while n < explore + aim_tries:
            sess.check()
            if info is None:
                info = sess.watch(court)
                if info is None:
                    print("   can't see the court - waiting")
                    time.sleep(1)
                    continue
                log_round(info)
            tm = load_time_model()
            model = tm
            cyc, rim = info["cycle"], info["rim"]
            lo, hi = rim["left"] + BALL_R * FRONT_CLEAR, rim["right"] - BALL_R * BACK_CLEAR
            cx = (info["platform"]["left"] + info["platform"]["right"]) / 2
            now = time.perf_counter()
            if n < explore or model is None:
                # explore: the cycle phase farthest from the ones already used, avoiding likely baskets
                t1 = cyc.ts[-1]
                cands = []
                for k in range(phases):
                    ph = k / phases
                    if any(min(abs(ph - q), 1 - abs(ph - q)) < 0.5 / phases for q in tried_phases):
                        continue
                    # next time that phase comes round, at least 0.4 s from now
                    t_r = t1 - cyc.period + ph * cyc.period
                    while t_r < now + 0.4:
                        t_r += cyc.period
                    if tm:
                        c = tm.crossing(rim["top"], cyc.top(t_r), cyc.speed(t_r), cx)
                        # might go in (window widened by the model's own error) -> would end free mode early
                        if c and lo - 25 - c[2] <= c[0] <= hi + 25 + c[2]:
                            continue
                    gap = min([min(abs(ph - q), 1 - abs(ph - q)) for q in tried_phases] or [1.0])
                    cands.append((-gap, t_r, ph))
                if not cands:
                    tried_phases = []  # all phases used: start another pass, offset by half a step
                    phases *= 2
                    continue
                _, t_r, ph = min(cands)
                tried_phases.append(ph)
                kind = "explore"
                plan_ = {"t_release": t_r, "platform_top": cyc.top(t_r), "platform_speed": cyc.speed(t_r)}
                if tm:
                    c = tm.crossing(rim["top"], plan_["platform_top"], plan_["platform_speed"], cx)
                    plan_["x_cross"] = c[0] if c else float("nan")
                    plan_["off_centre"] = plan_["x_cross"] - (lo + hi) / 2
            else:
                plan_, why = plan_time(tm, info, now)
                if plan_ is None:
                    print(f"   can't aim yet: {why} - exploring more")
                    explore += 3
                    continue
                kind = "AIM"
            print(f"   #{n + 1} {kind}: release in {plan_['t_release'] - time.perf_counter():.2f}s at platform top "
                  f"{plan_['platform_top']:.0f} ({plan_['platform_speed']:+.0f}px/s)"
                  + (f", model: ball comes down at x {plan_['x_cross']:.0f} (window {lo:.0f}-{hi:.0f})"
                     if plan_.get("x_cross") == plan_.get("x_cross") and "x_cross" in plan_ else ""))
            # same pre-release check as play: abort on a freeze or if the platform isn't where the map says
            pl = info["platform"]
            sess.m.position = (int((pl["left"] + pl["right"]) / 2), int(pl["top"]) - 120)
            keep, abort = {"platform": []}, None
            while time.perf_counter() < plan_["t_release"] - 0.06:
                sess.check()
                if plan_["t_release"] - time.perf_counter() < 1.0:
                    t, img = court.grab()
                    if not court.fresh:
                        if court.frozen_for > 0.15:
                            abort = f"screen froze for {court.frozen_for:.2f}s"
                            break
                        continue
                    p_ = court.platform(img)
                    if p_:
                        keep["platform"].append((t - plan_["t_release"], p_["top"]))
                        off = [abs(top - cyc.top(plan_["t_release"] + s_)) for s_, top in keep["platform"][-5:]]
                        if len(off) >= 4 and float(np.median(off)) > 12:
                            abort = f"platform {float(np.median(off)):.0f}px away from the map"
                            break
                else:
                    time.sleep(0.002)
            if abort:
                print(f"   not shooting: {abort} - mapping again")
                if kind == "explore":
                    tried_phases.pop()
                info = None
                continue
            sess.m.press(sess.mouse_mod.Button.left)
            while time.perf_counter() < plan_["t_release"]:
                pass
            sess.m.release(sess.mouse_mod.Button.left)
            t_r = time.perf_counter()
            pts, _ = sess.follow_shot(court, t_r, info, keep=keep)
            shot = sess.record(info, t_r, pts, None, None, f"free-{kind.lower()}")
            shot["planned"] = {k: round(float(v), 4) for k, v in plan_.items() if v == v}
            ps = sorted((s_ + (plan_["t_release"] - t_r) if s_ < 0 else s_, top) for s_, top in keep["platform"])
            ps = [(s_, top) for s_, top in ps if -0.35 <= s_ <= 0.35]
            if len(ps) >= 4:
                ss, tt = np.array(ps).T
                c2 = np.polyfit(ss, tt, 2)
                shot["platform_top_measured"] = round(float(np.polyval(c2, 0.0)), 1)
                shot["platform_speed_measured"] = round(float(c2[1]), 1)
            save_shot(shot)
            n += 1
            contact, x_dn, _ = contact_and_crossing(shot)
            res = "IN" if shot["went_in"] else (contact[3] if contact else "miss")
            print(f"      -> {res}" + (f", came down at x {x_dn:.0f}" if x_dn else ""))
            refit()
            if shot["went_in"]:
                made += 1
                print(f"BASKET on shot {n} ({kind}) - free mode is over, the real game has started.")
                if kind != "AIM":
                    print("   (an exploring shot went in by itself - it's in the data too)")
                for line in analyze(shot, Model(load_cfg()["shot_model"])):
                    print(line)
                return
            time.sleep(0.3)
    print(f"done: {n} free shots, no basket yet - Analyze last / the shot log show what to fix")


# -------------------------------------------------------------------------------------------- main
def fit_motion(t, y):
    t, y = np.asarray(t), np.asarray(y, float)
    c = Cycle(t, y)
    return {"period_s": round(c.period, 3), "repeat_rms_px": c.repeat_rms and round(c.repeat_rms, 2)}


class _Tee:
    """Everything printed also goes to logs/hoops_session_<time>.txt (the launcher's window is the only
    other place it shows), so a session can be checked afterwards."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8", buffering=1)
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def main():
    (HERE / "logs").mkdir(exist_ok=True)
    tee = _Tee(HERE / "logs" / f"hoops_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    sys.stdout = tee
    sys.stderr = tee
    print(f"[{datetime.now():%H:%M:%S}] hoops_bot {' '.join(sys.argv[1:])}")
    try:
        _main()
    except Exception:
        import traceback

        traceback.print_exc()
        raise


def _main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--detect", action="store_true")
    a.add_argument("--watch", action="store_true")
    a.add_argument("--calibrate", action="store_true")
    a.add_argument("--play", action="store_true")
    a.add_argument("--analyze", action="store_true", help="explain the last recorded shot")
    a.add_argument("--free", action="store_true",
                   help="free-shot calibration (before the first basket misses cost nothing)")
    args = a.parse_args()
    if args.analyze:
        shots = load_shots()
        if not shots:
            print("no shots recorded yet")
            return
        cfg = load_cfg()
        # judge the shot with the model as it was BEFORE this shot was added
        prev = [s_ for s_ in shots[:-1] if len(s_["points"]) >= 6]
        model = Model.fit(prev) if prev else Model(cfg["shot_model"])
        for line in analyze(shots[-1], model):
            print(line)
        logs = sorted((HERE / "logs").glob("hoops_*/shot*_paths.png"))
        if logs:
            print(f"  latest pictures: {logs[-1].parent}")
        return
    if not (args.detect or args.watch or args.calibrate or args.play or args.free):
        a.print_help()
        return
    print("Looking for Swishy Hoops on screen...")
    ui = detect()
    if ui is None:
        print("   not found - open the basketball minigame and try again")
        sys.exit(1)
    r, p = ui["rim"], ui["platform"]
    print(f"   rim x {r['left']}-{r['right']} at y {r['y']} | platform x {p['left']}-{p['right']}, top y {p['top']}")
    cfg = load_cfg()
    cfg.update(ui, detected=datetime.now().strftime("%Y-%m-%d %H:%M"))
    save_cfg(cfg)
    try:
        if args.watch:
            with mss_instance() as sct:
                court = Court(sct, ui["monitor"])
                info = Session.watch(type("S", (), {"check": lambda s: None, "FREEZE_S": Session.FREEZE_S})(), court)
            if info:
                log_round(info)
            if info:
                c = info["cycle"]
                lo, hi = c.range
                cfg["platform_motion"] = {"top_min_y": lo, "top_max_y": hi, "period_s": round(c.period, 3),
                                          "repeat_rms_px": c.repeat_rms and round(c.repeat_rms, 2)}
                save_cfg(cfg)
                print(f"   platform top moves between y {lo:.0f} and {hi:.0f} ({hi - lo:.0f}px), cycle {c.period:.2f}s "
                      f"(repeats within {c.repeat_rms:.1f}px), lives {info['hearts'][0] if info['hearts'] else '?'}")
        if args.calibrate:
            calibrate(ui)
        if args.play:
            play(ui)
        if args.free:
            free(ui)
    except SystemExit as e:
        print(e)


if __name__ == "__main__":
    main()
