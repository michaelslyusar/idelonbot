"""
Idleon darts minigame (Throwy Darts).

How the game works (learned 2026-11-21 from 21 calibration throws):
  * the character stands on a plank holding a dart whose angle sweeps up and down by itself - a sine,
    e.g. -15..+65 deg every 3.7 s at the start, faster and wider later (2.15 s, -22..+72 deg at ~85 pts)
  * the dart turns around a pivot at a FIXED place on the plank: (plank left + 110, plank top - 98),
    the dart tip runs on a 112 px circle around it
  * a click throws: the dart leaves ~60 ms after the button is RELEASED (~160 ms after the press),
    at the angle the sweep has reached by then
  * flight: ~890 px/s sideways, gravity ~590 px/s^2, wind pushes ~25 px/s^2 per mph in the arrow's
    direction (Wind: None / "N mph" + an arrow at any angle; the arrow turns pink at higher speeds)
  * the scoring column on the right: blue +1, gold +2, green +3, red +5 (bullseye); the plank (and the
    wind) change after EVERY throw - immediately, while the dart is still flying
  * missing the board ends the game

    python darts_bot.py --watch       find board + character, read the wind, measure the aim sweep
    python darts_bot.py --calibrate   YOU throw; every throw is recorded (round, wind, aim sweep, flight,
                                      landing) to darts_shots.json and the physics model is refitted
    python darts_bot.py --play        the bot throws: maps the sweep each round, aims for red, releases on time;
                                      every throw is recorded too, so playing keeps calibrating the model
    python darts_bot.py --fit         fit the physics model to all recorded throws and show its errors

Hotkeys while running: F8 pause / resume, Esc stop.
"""
import argparse
import ctypes
import hashlib
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

import darts_detect as dd

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "darts_config.json"
SHOTS = HERE / "darts_shots.json"
TEMPLATES = HERE / "darts_wind_templates.json"
PRE_S = 4.0  # aim samples kept before a click
DART_R = 112.0  # pivot -> tip, px
PIVOT_OFF = (110.0, -98.0)  # pivot relative to (plank left, plank top)

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def mss_instance():
    import mss

    return mss.MSS() if hasattr(mss, "MSS") else mss.mss()


def load_json(p, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def save_cfg(cfg):
    CONFIG.write_text(json.dumps(cfg, indent=2))


def grab(sct, reg):
    t0 = time.perf_counter()
    img = np.asarray(sct.grab(reg))[..., :3][..., ::-1]
    return (t0 + time.perf_counter()) / 2, np.ascontiguousarray(img)


def now():
    return datetime.now().strftime("%H:%M:%S")


# ------------------------------------------------------------------------------------------ geometry
def pivot_prior(char):
    return (char["plank_left"] + PIVOT_OFF[0], char["plank_top"] + PIVOT_OFF[1]) if "plank_left" in char else None


def fit_pivot(pts, prior, w=0.02):
    """Centre of the tip's 112 px circle from tip samples (x, y), pulled weakly towards the plank prior.
    -> (cx, cy, rms) or None."""
    if prior is None:
        return None
    c = np.array(prior, float)
    if len(pts) < 5:
        return float(c[0]), float(c[1]), None
    P = np.array(pts, float)
    for _ in range(30):
        d = P - c
        r = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
        J = -d / r[:, None]
        A = np.r_[J, w * np.eye(2)]
        b = np.r_[-(r - DART_R), -w * (c - np.array(prior))]
        dc, *_ = np.linalg.lstsq(A, b, rcond=None)
        c = c + dc
        if np.abs(dc).max() < 1e-3:
            break
    d = P - c
    rms = float(np.sqrt(np.mean((np.hypot(d[:, 0], d[:, 1]) - DART_R) ** 2)))
    if np.hypot(*(c - np.array(prior))) > 25 or rms > 4:  # tip samples disagree: trust the plank
        return float(prior[0]), float(prior[1]), rms
    return float(c[0]), float(c[1]), rms


def sweep_fit(samples, pivot):
    """angle(t) = c + s sin(2 pi t/P) + k cos(2 pi t/P) through tip samples [(t, x, y)] (t relative to the
    press). -> dict or None. Good for extrapolating a few hundred ms past the last sample."""
    if pivot is None or len(samples) < 8:
        return None
    t = np.array([q[0] for q in samples], float)
    ang = np.array([dd.angle_deg((q[1], q[2]), pivot) for q in samples])
    if t[-1] - t[0] < 0.15:
        return None
    best = None
    for P in np.arange(1.5, 5.0, 0.01):
        w = 2 * np.pi / P
        A = np.c_[np.ones_like(t), np.sin(w * t), np.cos(w * t)]
        co, *_ = np.linalg.lstsq(A, ang, rcond=None)
        rms = float(np.sqrt(np.mean((A @ co - ang) ** 2)))
        if best is None or rms < best[0]:
            best = (rms, P, co)
    rms, P, co = best
    return {"P": round(float(P), 3), "c": round(float(co[0]), 3), "s": round(float(co[1]), 3),
            "k": round(float(co[2]), 3), "rms": round(rms, 2), "t_first": round(float(t[0]), 3),
            "t_last": round(float(t[-1]), 3), "min": round(float(ang.min()), 1), "max": round(float(ang.max()), 1)}


def sweep_angle(sw, t):
    w = 2 * np.pi / sw["P"]
    return sw["c"] + sw["s"] * np.sin(w * t) + sw["k"] * np.cos(w * t)


# ------------------------------------------------------------------------------------------ screen
def look(sct, mon):
    """Board + character on this monitor (monitor-image coords), or None."""
    _, img = grab(sct, mon)
    b = dd.find_board(img)
    if b is None:
        return None, img
    ch = dd.find_character(img, b["left"] - 150, b["top"] - 30, b["bottom"] + 60)
    if ch is None or "plank_left" not in ch:
        return None, img
    return {"board": b, "char": ch}, img


def same_layout(a, b, tol=6):
    if a is None or b is None:
        return False
    ca, cb = a["char"], b["char"]
    if abs(ca["plank_left"] - cb["plank_left"]) > tol or abs(ca["plank_top"] - cb["plank_top"]) > tol:
        return False
    sa, sb = a["board"]["segments"], b["board"]["segments"]
    return len(sa) == len(sb) and all(abs(x["y0"] - y["y0"]) <= tol and x["color"] == y["color"] for x, y in zip(sa, sb))


def detect(timeout=20.0):
    """Monitor showing the darts game (a stable layout, same twice in a row)."""
    end = time.time() + timeout
    with mss_instance() as sct:
        while time.time() < end:
            for mon in sct.monitors[1:]:
                lay, _ = look(sct, mon)
                if lay:
                    time.sleep(0.25)
                    lay2, _ = look(sct, mon)
                    if same_layout(lay, lay2):
                        return {k: mon[k] for k in ("left", "top", "width", "height")}
            time.sleep(0.4)
    return None


def to_screen(d, dx, dy):
    out = dict(d)
    for k, v in d.items():
        if isinstance(v, (int, float)) and k in ("left", "right", "x", "plank_left", "plank_right"):
            out[k] = v + dx
        elif isinstance(v, (int, float)) and k in ("top", "bottom", "y", "plank_top"):
            out[k] = v + dy
    if "segments" in d:
        out["segments"] = [dict(s, y0=s["y0"] + dy, y1=s["y1"] + dy) for s in d["segments"]]
    return out


def wind_box(board):
    """The 'Wind:' panel in the top bar (text + arrow), placed from the board."""
    return {"left": board["left"] - 800, "top": board["top"] - 160, "width": 262, "height": 90}


def score_box(board):
    return {"left": board["left"] - 1662, "top": board["top"] - 152, "width": 215, "height": 74}


def picture_sig(img):
    """Short signature of a HUD picture: bright pixels on 8x8 cells. Same picture -> same signature."""
    r, g = img[..., 0].astype(int), img[..., 1].astype(int)
    m = (r > 170) & (g > 140)
    h, w = m.shape
    cells = m[: h // 8 * 8, : w // 8 * 8].reshape(h // 8, 8, w // 8, 8).mean((1, 3)) > 0.2
    return hashlib.md5(np.packbits(cells).tobytes()).hexdigest()[:10]


def wind_text(w):
    if w is None:
        return "wind ?"
    if w.get("none"):
        return "wind none"
    mph = w.get("mph")
    d = w.get("dir_deg")
    return (f"wind {mph if mph is not None else '?(' + w.get('digits', '') + ')'} mph "
            f"towards {'?' if d is None else f'{d:.0f}'} deg")


def wind_vector(w):
    """(mph * cos, mph * sin) with y UP, or None when unreadable."""
    if w is None:
        return None
    if w.get("none"):
        return 0.0, 0.0
    if w.get("mph") is None or w.get("dir_deg") is None:
        return None
    a = np.radians(w["dir_deg"])
    return w["mph"] * np.cos(a), w["mph"] * np.sin(a)


class Round:
    """One round (one throw, the plank moves after every throw): layout in screen coords, wind, aim."""

    def __init__(self, sct, mon, lay, img, log_dir, n, templates):
        dx, dy = mon["left"], mon["top"]
        self.board = to_screen(lay["board"], dx, dy)
        self.char = to_screen(lay["char"], dx, dy)
        self.mon = mon
        self.n = n
        x0, y0, x1, y1 = dd.aim_region(lay["char"], img.shape[1], img.shape[0])
        self.aim_reg = {"left": x0 + dx, "top": y0 + dy, "width": x1 - x0, "height": y1 - y0}
        fx0 = max(mon["left"], self.char["plank_left"] - 60)
        fx1 = min(mon["left"] + mon["width"], self.board["right"] + 10)
        fy0 = max(mon["top"], self.board["top"] - 120)
        fy1 = min(mon["top"] + mon["height"], self.board["bottom"] + 80)
        self.flight_reg = {"left": fx0, "top": fy0, "width": fx1 - fx0, "height": fy1 - fy0}
        _, self.wind_img = grab(sct, wind_box(self.board))
        self.wind_sig = picture_sig(self.wind_img)
        try:
            self.wind = dd.read_wind(self.wind_img, templates)
        except Exception as e:
            self.wind = {"error": str(e)}
        self.wind_file = f"round{n:02d}_wind.png"
        try:
            from PIL import Image

            Image.fromarray(self.wind_img).save(log_dir / self.wind_file)
        except Exception:
            self.wind_file = None
        self.prior = pivot_prior(self.char)
        self.pivot = {"x": self.prior[0], "y": self.prior[1], "rms": None, "from": "plank"}
        self.samples = deque()  # (t, x, y) tip, screen coords
        self.t0 = time.perf_counter()

    def add(self, t, x, y):
        self.samples.append((t, x, y))
        while self.samples and t - self.samples[0][0] > PRE_S:
            self.samples.popleft()

    def refit_pivot(self):
        f = fit_pivot([(q[1], q[2]) for q in self.samples], self.prior)
        if f:
            self.pivot = {"x": round(f[0], 1), "y": round(f[1], 1), "rms": f[2] and round(f[2], 2),
                          "from": "samples" if f[2] is not None and (f[0], f[1]) != tuple(self.prior) else "plank"}
        return self.pivot

    def info(self):
        return {"n": self.n, "board": self.board, "char": self.char, "pivot": self.pivot, "wind": self.wind,
                "wind_sig": self.wind_sig, "wind_file": self.wind_file}


# ------------------------------------------------------------------------------------------ flight
def sprite_mask(img):
    return dd.dark_mask(img) | dd.white_mask(img)


def components(mask, cell=4):
    """Connected blobs of a mask (8-neighbour on a `cell`-px grid). -> list of (xs, ys) full-res pixels."""
    h, w = mask.shape
    H, W = h // cell, w // cell
    grid = mask[: H * cell, : W * cell].reshape(H, cell, W, cell).any((1, 3))
    lab = np.zeros((H, W), np.int32)
    n = 0
    for y0, x0 in zip(*np.nonzero(grid)):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy in (y - 1, y, y + 1):
                for xx in (x - 1, x, x + 1):
                    if 0 <= yy < H and 0 <= xx < W and grid[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n
                        stack.append((yy, xx))
    ys, xs = np.nonzero(mask[: H * cell, : W * cell])
    pl = lab[ys // cell, xs // cell]
    order = np.argsort(pl)
    pl, xs, ys = pl[order], xs[order], ys[order]
    cuts = np.searchsorted(pl, np.arange(1, n + 2))
    return [(xs[cuts[i]: cuts[i + 1]], ys[cuts[i]: cuts[i + 1]]) for i in range(n) if cuts[i + 1] > cuts[i]]


def dart_like(xs, ys):
    """Centre / tip / direction of a blob if it's dart-shaped (long and thin, dart-sized), else None."""
    n = len(xs)
    if n < 120 or n > 3500:
        return None
    pts = np.c_[xs - xs.mean(), ys - ys.mean()].astype(float)
    _, sv, vt = np.linalg.svd(pts, full_matrices=False)
    if sv[1] <= 0 or sv[0] / sv[1] < 2.2:
        return None
    vx, vy = vt[0]
    if vx < 0:
        vx, vy = -vx, -vy
    proj = pts @ np.array([vx, vy])
    k = int(np.argmax(proj))  # front end along the dart's axis (it flies point first, to the right)
    return {"cx": float(xs.mean()), "cy": float(ys.mean()), "tip_x": float(xs[k]), "tip_y": float(ys[k]),
            "dir_deg": float(np.degrees(np.arctan2(-vy, vx))), "n": int(n), "len": float(proj.max() - proj.min())}


def follow(sct, rnd, bg_mask, t_press, events, wait_s=3.0, fly_s=3.0):
    """Track the thrown dart (dart-shaped new blobs along a sensible path) until it sticks in the board
    or leaves. The plank jumps to its next place while the dart flies - the character there is a big
    round blob, never dart-shaped. Returns (points [(s, cx, cy, tip_x, tip_y, dir, n)], release_t)."""
    reg = rnd.flight_reg
    ox, oy = reg["left"], reg["top"]
    piv = rnd.pivot
    yy, xx = np.mgrid[0:reg["height"], 0:reg["width"]]
    held = np.hypot(xx + ox - piv["x"], yy + oy - piv["y"]) < DART_R + 14  # the held dart / arm
    excl = held | bg_mask
    board_x = rnd.board["left"]
    pts, release_t, still = [], None, 0
    end_wait = t_press + wait_s
    last_seen = None
    while True:
        while events:
            kind, t_e = events.popleft()
            if kind == "release" and release_t is None:
                release_t = t_e
        t, img = grab(sct, reg)
        if not pts and t > end_wait:
            break
        if pts and t - (pts[0][0] + t_press) > fly_s:
            break
        m = sprite_mask(img) & ~excl
        cands = []
        for xs, ys in components(m):
            d = dart_like(xs + ox, ys + oy)
            if d:
                cands.append(d)
        pick = None
        if not pts:
            # first sighting: just right of the pivot, around its height
            ok = [d for d in cands if piv["x"] - 30 < d["cx"] < piv["x"] + 520 and abs(d["cy"] - piv["y"]) < 320]
            pick = min(ok, key=lambda d: d["cx"]) if ok else None
        else:
            s_last, *_ = pts[-1]
            dt = (t - t_press) - s_last
            if len(pts) >= 2 and pts[-1][0] > pts[-2][0]:
                vx = (pts[-1][1] - pts[-2][1]) / (pts[-1][0] - pts[-2][0])
                vy = (pts[-1][2] - pts[-2][2]) / (pts[-1][0] - pts[-2][0])
            else:
                vx, vy = 890.0, 0.0
            if pts[-1][3] >= board_x - 12:
                vx, vy = 0.0, 0.0  # sticking in the board
            px, py = pts[-1][1] + vx * dt, pts[-1][2] + vy * dt
            ok = [d for d in cands if np.hypot(d["cx"] - px, d["cy"] - py) < 110 and d["cx"] > pts[-1][1] - 25]
            pick = min(ok, key=lambda d: np.hypot(d["cx"] - px, d["cy"] - py)) if ok else None
        if pick is None:
            if pts and last_seen is not None and t - last_seen > 0.35:
                break  # gone (off the screen / behind something)
            continue
        last_seen = t
        if pts and abs(pick["tip_x"] - pts[-1][3]) < 2 and abs(pick["tip_y"] - pts[-1][4]) < 2:
            still += 1
        else:
            still = 0
        pts.append((round(t - t_press, 4), round(pick["cx"], 1), round(pick["cy"], 1), round(pick["tip_x"], 1),
                    round(pick["tip_y"], 1), round(pick["dir_deg"], 1), pick["n"]))
        if still >= 2 and pick["tip_x"] >= board_x - 15:
            break  # stuck in the board
    while events:
        kind, t_e = events.popleft()
        if kind == "release" and release_t is None:
            release_t = t_e
    return pts, release_t


def in_flight(shot):
    """Tracked points before the dart reached the board."""
    bx = shot["round"]["board"]["left"]
    return [p for p in shot["flight"] if p[3] < bx - 6]


def track_rms(fl):
    """How far the tracked tip strays from a smooth arc (px). Clean flights: 0.5-4."""
    if len(fl) < 6:
        return 99.0
    t = np.array([q[0] for q in fl])
    out = 0.0
    for i in (3, 4):
        v = np.array([q[i] for q in fl])
        out = max(out, float(np.sqrt(np.mean((np.polyval(np.polyfit(t, v, 2), t) - v) ** 2))))
    return out


def landing_from_track(shot):
    """Tip position where the dart stuck (last points at the board), or None."""
    bx = shot["round"]["board"]["left"]
    at = [p for p in shot["flight"] if p[3] >= bx - 15]
    if len(at) < 2:
        return None
    return float(np.median([p[3] for p in at[-3:]])), float(np.median([p[4] for p in at[-3:]]))


def fit_track(pts):
    """Quadratic fit of the tip's flight, s = time since the press."""
    if len(pts) < 5:
        return None
    s = np.array([q[0] for q in pts])
    x = np.array([q[3] for q in pts])
    y = np.array([q[4] for q in pts])
    A = np.c_[np.ones_like(s), s, s ** 2]
    cx_, *_ = np.linalg.lstsq(A, x, rcond=None)
    cy_, *_ = np.linalg.lstsq(A, y, rcond=None)
    rx = float(np.sqrt(np.mean((A @ cx_ - x) ** 2)))
    ry = float(np.sqrt(np.mean((A @ cy_ - y) ** 2)))
    return {"x": [round(float(v), 3) for v in cx_], "y": [round(float(v), 3) for v in cy_],
            "ax": round(2 * float(cx_[2]), 1), "ay": round(2 * float(cy_[2]), 1), "rms": [round(rx, 2), round(ry, 2)],
            "n": int(len(s)), "s_range": [round(float(s[0]), 3), round(float(s[-1]), 3)]}


# ------------------------------------------------------------------------------------------ model
# p = launch speed (px/s), gravity (px/s^2, down), wind accel per mph (px/s^2), delay after release (s),
#     launch distance from the pivot (px), angle offset (deg)
P_NAMES = ["v", "g", "k_wind", "delay_s", "launch_r", "angle_off", "k_wind_y", "v_per_deg"]
P0 = np.array([960.0, 660.0, 26.0, 0.04, 94.0, -1.7, 26.0, 0.0])
# k_wind: sideways push per mph, k_wind_y: up/down push per mph (they differ a little), v_per_deg: the
# throw is a bit faster when aimed higher (held-out landing error 37.6 -> 33.5 px with these, 2026-11-21)


def shot_inputs(s):
    """What the model needs from a recorded shot, or None."""
    sw, w = s.get("sweep"), wind_vector(s["round"].get("wind"))
    piv = s["round"].get("pivot")
    if sw is None or w is None or piv is None:
        return None
    if sw["rms"] > 1.5 or sw["max"] - sw["min"] < 3 or sw["t_last"] - sw["t_first"] < 0.25 or sw["t_last"] < -0.7:
        return None  # the aim wasn't seen well enough right before the click
    t_rel = s["release_s"] if s.get("release_s") is not None else 0.1
    return {"sw": sw, "wind": w, "piv": (piv["x"], piv["y"]), "t_rel": t_rel, "board_x": s["round"]["board"]["left"]}


def simulate(p, inp, ts=None):
    """Tip position at times ts (s since press); and the landing (x, y) at the board's face."""
    v, g, kw, d, L, a0, kwy, vs = p
    t_l = inp["t_rel"] + d
    ang = sweep_angle(inp["sw"], t_l) + a0
    th = np.radians(ang)
    c, s_ = np.cos(th), np.sin(th)
    v = v + vs * (ang - 20.0)
    x0, y0 = inp["piv"][0] + L * c, inp["piv"][1] - L * s_
    wx, wy = inp["wind"]
    ax, ay = kw * wx, g - kwy * wy  # screen y down
    vx, vy = v * c, -v * s_
    out = None
    if ts is not None:
        tt = np.asarray(ts) - t_l
        out = np.c_[x0 + vx * tt + 0.5 * ax * tt ** 2, y0 + vy * tt + 0.5 * ay * tt ** 2]
    # time to reach the board face: x0 + vx T + ax T^2 / 2 = board_x
    bx = inp["board_x"]
    if abs(ax) > 1e-6:
        disc = vx * vx + 2 * ax * (bx - x0)
        T = (-vx + np.sqrt(disc)) / ax if disc >= 0 else np.nan
    else:
        T = (bx - x0) / vx if vx > 0 else np.nan
    land = (bx, y0 + vy * T + 0.5 * ay * T * T) if np.isfinite(T) and T > 0 else (bx, np.nan)
    return out, land


def residuals(p, data, w_land=3.0):
    r = []
    for inp, ts, xy, land_y in data:
        pr, land = simulate(p, inp, ts)
        if len(ts):
            r.append((pr - xy).ravel())
        if land_y is not None:
            r.append([w_land * (land[1] - land_y) if np.isfinite(land[1]) else 500.0])
    return np.concatenate(r) if r else np.zeros(0)


def fit_model(shots, verbose=True):
    data = []
    for s in shots:
        inp = shot_inputs(s)
        if inp is None:
            continue
        fl = in_flight(s)
        xs_ = [q[3] for q in fl]
        if len(fl) < 6 or xs_[-1] - xs_[0] < 300 or np.mean(np.diff(xs_) > -3) < 0.9 or track_rms(fl) > 6:
            fl = []  # not a clean flight (an older recording that latched onto something else)
        land = s.get("land") if s.get("land_from") == "track" else None
        if not fl and not land:
            continue
        ts = np.array([q[0] for q in fl])
        xy = np.array([[q[3], q[4]] for q in fl]) if fl else np.zeros((0, 2))
        data.append((inp, ts, xy, land["y"] if land else None))
    if len(data) < 3:
        return None, data
    p = P0.copy()
    lam = 1e-2
    cost = float(np.sum(residuals(p, data) ** 2))
    for _ in range(200):
        r = residuals(p, data)
        J = np.zeros((len(r), len(p)))
        for i in range(len(p)):
            h = max(1e-4, abs(p[i]) * 1e-4)
            q = p.copy()
            q[i] += h
            J[:, i] = (residuals(q, data) - r) / h
        A = J.T @ J
        A_ = A + lam * np.diag(np.diag(A) + 1e-9)
        step = np.linalg.solve(A_, -J.T @ r)
        q = p + step
        c2 = float(np.sum(residuals(q, data) ** 2))
        if c2 < cost:
            p, cost, lam = q, c2, lam / 3
            if np.abs(step).max() < 1e-6:
                break
        else:
            lam *= 4
            if lam > 1e8:
                break
    model = {k: round(float(v), 4) for k, v in zip(P_NAMES, p)}
    errs = []
    for inp, ts, xy, land_y in data:
        _, land = simulate(p, inp)
        if land_y is not None and np.isfinite(land[1]):
            errs.append(land[1] - land_y)
    model["shots"] = len(data)
    model["land_err_px"] = [round(float(e), 1) for e in errs]
    model["land_rms_px"] = round(float(np.sqrt(np.mean(np.square(errs)))), 1) if errs else None
    model["fitted"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    return model, data


def backfill(shots):
    """Older recordings lack the sweep / wind reading / track landing: derive them from what was saved."""
    templates = load_json(TEMPLATES, None)
    sig_map = {}
    try:
        from PIL import Image

        for f in sorted((HERE / "logs").glob("darts_*/round*_wind.png")):
            img = np.array(Image.open(f).convert("RGB"))
            sig_map.setdefault(picture_sig(img), dd.read_wind(img, templates))
    except Exception:
        pass
    for s in shots:
        rd = s["round"]
        if "plank_left" in rd["char"] and (rd.get("pivot") is None or "from" not in rd["pivot"]):
            pre = [(q[1], q[2]) for q in s["aim_samples"] if q[0] < 0]
            f = fit_pivot(pre[-120:], pivot_prior(rd["char"]))
            rd["pivot"] = {"x": round(f[0], 1), "y": round(f[1], 1), "rms": f[2] and round(f[2], 2), "from": "backfill"}
        if s.get("sweep") is None and rd.get("pivot"):
            pre = [q for q in s["aim_samples"] if q[0] < 0][-150:]
            s["sweep"] = sweep_fit(pre, (rd["pivot"]["x"], rd["pivot"]["y"]))
        if rd.get("wind") is None and rd.get("wind_sig") in sig_map:
            rd["wind"] = sig_map[rd["wind_sig"]]
        if s.get("land_from") is None:
            lt = landing_from_track(s)
            if lt:
                s["land"], s["land_from"] = {"x": round(lt[0], 1), "y": round(lt[1], 1)}, "track"
                seg = dd.segment_at(rd["board"], lt[1])
                s["segment"], s["points"] = seg, seg["points"] if seg else 0
            else:
                s["land_from"] = "unsure"
    return shots


def model_params(model):
    """Parameter vector from a saved model (older saves lack the newer parameters)."""
    d = dict(zip(P_NAMES, P0))
    d.update({"k_wind_y": model.get("k_wind", d["k_wind_y"]), "v_per_deg": 0.0})
    d.update({k: v for k, v in model.items() if k in P_NAMES})
    return np.array([d[k] for k in P_NAMES])


def predict_land(model, inp):
    p = model_params(model)
    _, land = simulate(p, inp)
    return land[1]


# ------------------------------------------------------------------------------------------ session
class Session:
    def __init__(self, mon):
        from pynput import keyboard, mouse

        self.mon = mon
        self.state = {"paused": False, "quit": False}
        self.events = deque()
        keyboard.Listener(on_press=self._key).start()

        def on_click(x, y, button, pressed):
            if button == mouse.Button.left and mon["left"] <= x < mon["left"] + mon["width"] \
                    and mon["top"] <= y < mon["top"] + mon["height"]:
                self.events.append(("press" if pressed else "release", time.perf_counter()))

        mouse.Listener(on_click=on_click).start()
        self.log_dir = HERE / "logs" / f"darts_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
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


def new_round(sess, sct, n, templates, timeout=15.0):
    """Wait for a still layout (two looks 0.2 s apart agree) and start a Round."""
    end = time.time() + timeout
    while time.time() < end:
        sess.check()
        lay, img = look(sct, sess.mon)
        if lay:
            time.sleep(0.2)
            lay2, img2 = look(sct, sess.mon)
            if same_layout(lay, lay2):
                return Round(sct, sess.mon, lay2, img2, sess.log_dir, n, templates)
        time.sleep(0.1)
    return None


def describe_round(rnd):
    c = rnd.char
    p = rnd.pivot
    return (f"round {rnd.n}: plank x {c['plank_left']} top y {c['plank_top']}, pivot ({p['x']:.0f}, {p['y']:.0f}) | "
            f"{wind_text(rnd.wind)}")


def save_shot_picture(log_dir, rnd, shot, k, img):
    """Half-size picture of the throw: tracked tip points, pivot, aim at launch, landing."""
    try:
        from PIL import Image, ImageDraw

        reg = rnd.flight_reg
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        ox, oy = reg["left"], reg["top"]
        for p in shot["flight"]:
            d.ellipse([p[3] - ox - 3, p[4] - oy - 3, p[3] - ox + 3, p[4] - oy + 3], outline=(255, 0, 255), width=2)
        piv = rnd.pivot
        px, py = piv["x"] - ox, piv["y"] - oy
        d.ellipse([px - 5, py - 5, px + 5, py + 5], outline=(0, 120, 255), width=3)
        a = shot.get("angle_at_launch")
        if a is not None:
            d.line([px, py, px + 500 * np.cos(np.radians(a)), py - 500 * np.sin(np.radians(a))], fill=(0, 255, 0), width=2)
        if shot.get("land"):
            lx, ly = shot["land"]["x"] - ox, shot["land"]["y"] - oy
            d.line([lx - 40, ly, lx + 40, ly], fill=(255, 255, 0), width=3)
        if shot.get("predicted_y") is not None:
            ly = shot["predicted_y"] - oy
            d.line([rnd.board["left"] - ox - 60, ly, rnd.board["left"] - ox, ly], fill=(0, 255, 255), width=3)
        im = im.resize((im.width // 2, im.height // 2))
        im.save(log_dir / f"shot{k:02d}.png")
    except Exception as e:
        print(f"   (no picture: {e})")


def calibrate(mon, watch_only=False):
    sess = Session(mon)
    templates = load_json(TEMPLATES, None)
    shots = load_json(SHOTS, [])
    cfg = load_json(CONFIG, {})
    model = cfg.get("model")
    print("WATCHING - don't throw" if watch_only else
          "CALIBRATING - throw normally (wait for 'ready' each round). Throws at many different angles and\n"
          "   in different winds teach the most. Esc to finish.")
    n_round = 0
    with mss_instance() as sct:
        rnd = None
        while True:
            sess.check()
            if rnd is None:
                n_round += 1
                rnd = new_round(sess, sct, n_round, templates)
                if rnd is None:
                    print("   can't see the darts game - is the minigame open?")
                    n_round -= 1
                    time.sleep(1)
                    continue
                _, bg_img = grab(sct, rnd.flight_reg)
                bg_mask = sprite_mask(bg_img)
                print(describe_round(rnd))
                if rnd.wind.get("glyphs_unknown"):
                    print(f"   (wind number not readable yet - picture saved as {rnd.wind_file}; tell Claude its value)")
                sess.events.clear()
                ready_said = False
            t, sub = grab(sct, rnd.aim_reg)
            tip = dd.find_tip(sub)
            if tip:
                rnd.add(t, tip[0] + rnd.aim_reg["left"], tip[1] + rnd.aim_reg["top"])
            if not ready_said and len(rnd.samples) >= 12:
                ready_said = True
                rnd.refit_pivot()
                print("   ready")
            if watch_only:
                if time.perf_counter() - rnd.t0 > 6:
                    rnd.refit_pivot()
                    pv = rnd.pivot
                    t_p = time.perf_counter()
                    sw = sweep_fit([(q[0] - t_p, q[1], q[2]) for q in rnd.samples], (pv["x"], pv["y"]))
                    if sw:
                        print(f"   aim sweep: {sw['min']:.0f}..{sw['max']:.0f} deg, cycle {sw['P']:.2f}s (sine fits within "
                              f"{sw['rms']:.1f} deg); pivot ({pv['x']:.0f}, {pv['y']:.0f}) from {pv['from']}")
                    cfg.update(last_round=rnd.info(), last_sweep=sw, monitor=mon,
                               detected=datetime.now().strftime("%Y-%m-%d %H:%M"))
                    save_cfg(cfg)
                    return
                continue
            # ---- a click: follow the throw
            press = None
            while sess.events:
                kind, t_e = sess.events.popleft()
                if kind == "press":
                    press = t_e
                    break
            if press is None:
                continue
            if time.perf_counter() - press > 0.4:
                print("   (a click came too late to follow - skipped)")
                continue
            pre = [q for q in rnd.samples if q[0] <= press]
            rnd.refit_pivot()
            _, model = record_throw(sess, sct, rnd, bg_mask, press, pre, shots, model, cfg, "you")
            rnd = None  # the plank moves after every throw


def record_throw(sess, sct, rnd, bg_mask, press, pre, shots, model, cfg, source, plan=None):
    """Follow the dart thrown at `press`, record the throw, refit every 3 throws. -> (shot or None, model)"""
    pv = (rnd.pivot["x"], rnd.pivot["y"])
    flight, release = follow(sct, rnd, bg_mask, press, sess.events)
    _, after = grab(sct, rnd.flight_reg)
    _, hud = grab(sct, score_box(rnd.board))
    if len(flight) < 3:
        print("   (click, but no dart seen flying - not recorded)")
        return None, model
    if True:
            pre_rel = [(round(q[0] - press, 4), round(q[1], 1), round(q[2], 1)) for q in pre]
            sw = sweep_fit(pre_rel[-150:], pv)
            rel_s = round(release - press, 4) if release else None
            shot = {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "source": source, "round": rnd.info(),
                "press_s": 0.0, "release_s": rel_s, "sweep": sw,
                "angle_at_press": None if sw is None else round(float(sweep_angle(sw, 0.0)), 2),
                "aim_samples": pre_rel, "flight": flight,
            }
            if plan:
                shot["plan"] = plan
            shot["track_fit"] = fit_track(in_flight(shot))
            lt = landing_from_track(shot)
            if lt:
                shot["land"], shot["land_from"] = {"x": round(lt[0], 1), "y": round(lt[1], 1)}, "track"
            else:
                last = flight[-1]
                shot["land"], shot["land_from"] = None, f"lost at x {last[3]:.0f} y {last[4]:.0f}"
            seg = dd.segment_at(rnd.board, shot["land"]["y"]) if shot["land"] else None
            shot["segment"], shot["points"] = seg, seg["points"] if seg else 0
            d_model = (model or {}).get("delay_s", 0.06)
            if sw is not None:
                shot["angle_at_launch"] = round(float(sweep_angle(sw, (rel_s or 0.1) + d_model)), 2)
            inp = shot_inputs(shot)
            if model and inp:
                shot["predicted_y"] = round(float(predict_land(model, inp)), 1)
            shots.append(shot)
            SHOTS.write_text(json.dumps(shots, indent=1))
            k = len(shots)
            try:
                from PIL import Image

                Image.fromarray(hud).save(sess.log_dir / f"shot{k:02d}_score.png")
            except Exception:
                pass
            save_shot_picture(sess.log_dir, rnd, shot, k, after)
            print(shot_line(shot, k))
            if k % 3 == 0:
                m2, _ = fit_model(backfill(load_json(SHOTS, [])))
                if m2:
                    model = m2
                    cfg["model"] = model
                    save_cfg(cfg)
                    print(f"   model refitted on {model['shots']} throws: landing error rms {model['land_rms_px']} px")
            return shot, model


# -------------------------------------------------------------------------------------------- play
def land_y_for_aim(p, piv, wind, board_x, aim_deg):
    """Predicted landing y for a dart launched when the aim is at aim_deg."""
    inp = {"sw": {"P": 1.0, "c": aim_deg, "s": 0.0, "k": 0.0}, "wind": wind, "piv": piv, "t_rel": 0.0,
           "board_x": board_x}
    return simulate(p, inp)[1][1]


def plan_throw(model, rnd, sw, wind, t_min):
    """Aim + moment for the best reachable segment. sw: sweep fitted with t relative to 'now' (=0);
    t_min: earliest release (s from now). -> dict or (None, why)."""
    p = model_params(model)
    piv = (rnd.pivot["x"], rnd.pivot["y"])
    amp = float(np.hypot(sw["s"], sw["k"]))
    lo, hi = sw["c"] - amp + 1.5, sw["c"] + amp - 1.5  # stay off the very ends of the sweep
    aims = np.arange(lo, hi, 0.1)
    if len(aims) < 5:
        return None, "sweep too small"
    ys = np.array([land_y_for_aim(p, piv, wind, rnd.board["left"], a) for a in aims])
    best = None
    for seg in sorted(rnd.board["segments"], key=lambda s_: -s_["points"]):
        ty = (seg["y0"] + seg["y1"]) / 2
        ok = np.isfinite(ys)
        if not ok.any():
            break
        i = int(np.argmin(np.where(ok, np.abs(ys - ty), np.inf)))
        if abs(ys[i] - ty) < (seg["y1"] - seg["y0"]) / 2 - 8:
            best = (seg, ty, float(aims[i]), float(ys[i]))
            break
    if best is None:
        return None, f"no segment reachable (landing y {np.nanmin(ys):.0f}..{np.nanmax(ys):.0f})"
    seg, ty, aim, py = best
    d = model["delay_s"]
    # first moment after t_min + d when the sweep passes `aim`
    ts = np.arange(t_min + d, t_min + d + sw["P"] * 1.05, 0.001)
    a = sweep_angle(sw, ts) - aim
    cross = np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0]
    if len(cross) == 0:
        return None, "sweep never reaches the aim"
    i = cross[0]
    t_launch = float(ts[i] + (ts[i + 1] - ts[i]) * abs(a[i]) / (abs(a[i]) + abs(a[i + 1])))
    rate = float((sweep_angle(sw, t_launch + 0.005) - sweep_angle(sw, t_launch - 0.005)) / 0.01)
    return {"aim_deg": round(aim, 2), "target_y": round(ty, 1), "predicted_y": round(py, 1), "segment": seg["color"],
            "points": seg["points"], "t_launch": t_launch, "t_release": t_launch - d, "rate_deg_s": round(rate, 1)}, None


def sweep_fit_fixed(samples, pivot, P):
    """Sweep with a known period: only offset / phase / amplitude (a linear fit - fast, every frame)."""
    if len(samples) < 8:
        return None
    t = np.array([q[0] for q in samples], float)
    ang = np.array([dd.angle_deg((q[1], q[2]), pivot) for q in samples])
    w = 2 * np.pi / P
    A = np.c_[np.ones_like(t), np.sin(w * t), np.cos(w * t)]
    co, *_ = np.linalg.lstsq(A, ang, rcond=None)
    rms = float(np.sqrt(np.mean((A @ co - ang) ** 2)))
    return {"P": P, "c": float(co[0]), "s": float(co[1]), "k": float(co[2]), "rms": rms}


def final_approach(sct, rnd, P, plan, delay, press_s, window_s=1.0, commit_s=0.025):
    """Sample the aim until the press is commit_s away; returns the release time (perf_counter) or None
    when the sweep stops fitting (then the caller plans again)."""
    piv = (rnd.pivot["x"], rnd.pivot["y"])
    aim, sign = plan["aim_deg"], np.sign(plan["rate_deg_s"])
    end = time.perf_counter() + 1.5
    t_rel_abs = None
    while time.perf_counter() < end:
        t, sub = grab(sct, rnd.aim_reg)
        tip = dd.find_tip(sub)
        if tip:
            rnd.add(t, tip[0] + rnd.aim_reg["left"], tip[1] + rnd.aim_reg["top"])
        now_ = time.perf_counter()
        sm = [(q[0] - now_, q[1], q[2]) for q in rnd.samples if now_ - q[0] < window_s]
        sw = sweep_fit_fixed(sm, piv, P)
        if sw is None or sw["rms"] > 1.0:
            return None
        ts = np.arange(0.0, 0.6, 0.0005)
        a = sweep_angle(sw, ts) - aim
        rate = np.gradient(sweep_angle(sw, ts), ts)
        idx = [i for i in np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0] if np.sign(rate[i]) == sign]
        if not idx:
            continue  # not within the next 0.6 s yet: keep watching
        i = idx[0]
        t_launch = float(ts[i] + (ts[i + 1] - ts[i]) * abs(a[i]) / (abs(a[i]) + abs(a[i + 1])))
        t_rel_abs = now_ + t_launch - delay
        if t_rel_abs - press_s - time.perf_counter() < commit_s:
            return t_rel_abs if t_rel_abs - press_s > time.perf_counter() - 0.005 else None
    return None


# ------------------------------------------------------------------------------ learning new digits
def wind_calibration(shots):
    """(gravity, push per mph) measured straight from clean recorded flights (each flight's own
    acceleration): ~590 px/s2 and ~27 px/s2 per mph on 2026-11-21."""
    rows = []
    for s_ in shots:
        fl = in_flight(s_)
        w = s_["round"].get("wind") or {}
        if len(fl) < 10 or track_rms(fl) > 4 or w.get("mph") is None or w.get("guessed"):
            continue
        t = np.array([q[0] for q in fl])
        rows.append((w["mph"], 2 * np.polyfit(t, [q[3] for q in fl], 2)[0], 2 * np.polyfit(t, [q[4] for q in fl], 2)[0]))
    r = np.array(rows, float) if rows else np.zeros((0, 3))
    g0 = float(np.median(r[r[:, 0] == 0][:, 2])) if (r[:, 0] == 0).sum() >= 3 else 590.0
    w = r[:, 0] > 0
    k = float(np.median(np.hypot(r[w, 1], r[w, 2] - g0) / r[w, 0])) if w.sum() >= 3 else 27.0
    return g0, k


def flight_mph(shot, g0, k):
    """The wind's mph as this dart's flight felt it (its sideways / extra downward push), or None."""
    fl = in_flight(shot)
    if len(fl) < 10 or track_rms(fl) > 4:
        return None
    t = np.array([q[0] for q in fl])
    ax = 2 * np.polyfit(t, [q[3] for q in fl], 2)[0]
    ay = 2 * np.polyfit(t, [q[4] for q in fl], 2)[0]
    return float(np.hypot(ax, ay - g0) / k)


def wind_candidates(w, templates):
    """Numbers the wind value can be when some of its digits are unknown: an unknown glyph is one of
    the digits there's no template for yet (a known digit would have matched)."""
    import itertools

    digits = w.get("digits") or ""
    missing = [d for d in "0123456789" if d not in (templates or {}).get("digits", {})]
    holes = [i for i, ch in enumerate(digits) if ch == "?"]
    if not digits or not holes or not missing:
        return []
    out = []
    for combo in itertools.product(missing, repeat=len(holes)):
        txt = list(digits)
        for i, d in zip(holes, combo):
            txt[i] = d
        if txt[0] != "0" or len(txt) == 1:
            out.append(int("".join(txt)))
    return sorted(set(out))


def learn_digits(w, value, templates):
    """Save the unknown glyphs of wind reading w as the digits of `value`."""
    digits, keys = w["digits"], list(w.get("glyphs_unknown") or [])
    txt = str(value)
    if len(txt) != len(digits) or len(keys) != digits.count("?"):
        return []
    learned = []
    for ch, real in zip(digits, txt):
        if ch == "?":
            templates.setdefault("digits", {}).setdefault(real, []).append(keys.pop(0))
            learned.append(real)
    TEMPLATES.write_text(json.dumps(templates))
    return learned


def play(mon, press_ms=40):
    """The bot throws: every round it maps the aim sweep, picks the aim for red (else the best reachable
    segment) and releases at the right moment. Every throw is recorded like a calibration throw."""
    from pynput import mouse

    sess = Session(mon)
    ms = mouse.Controller()
    templates = load_json(TEMPLATES, None)
    shots = load_json(SHOTS, [])
    cfg = load_json(CONFIG, {})
    model = cfg.get("model")
    if not model:
        print("no model yet - calibrate first (or press Fit summary)")
        return
    print("PLAYING - hands off the mouse. F8 pause, Esc stop. Every throw is also recorded for the model.")
    n_round, thrown, pts_total = 0, 0, 0
    last_mph = 5
    g0, k_mph = wind_calibration(shots)
    with mss_instance() as sct:
        rnd = None
        while True:
            sess.check()
            if rnd is None:
                n_round += 1
                rnd = new_round(sess, sct, n_round, templates)
                if rnd is None:
                    print("   can't see the darts game any more (game over?) - stopping")
                    break
                _, bg_img = grab(sct, rnd.flight_reg)
                bg_mask = sprite_mask(bg_img)
                print(describe_round(rnd))
                wind = wind_vector(rnd.wind)
                pending = None
                if wind is not None and not rnd.wind.get("none"):
                    last_mph = rnd.wind["mph"]
                if wind is None:
                    cands = wind_candidates(rnd.wind, {"digits": {}}) if rnd.wind.get("dir_deg") is not None else []
                    known_tint = rnd.wind.get("tint") in ((templates or {}).get("digits_by_colour") or {})
                    arrow_ok = (rnd.wind.get("arrow_iou") or 0) >= 0.75
                    if not known_tint or not arrow_ok:
                        # a new colour tier (its digits AND its arrow may read wrong): guessing here sent
                        # darts 200+ px off and into 'Bust' (2026-11-21) - stop instead
                        why = "a wind colour never seen before" if not known_tint else "the arrow doesn't read clearly"
                        print(f"   can't read this wind ({why}, picture {rnd.wind_file}) - throw this one yourself, "
                              "tell Claude the wind value; stopping")
                        break
                    if not cands:
                        print(f"   can't read this wind (picture {rnd.wind_file}) - throw this one yourself, tell Claude "
                              "the wind value; stopping")
                        break
                    # a digit never seen before: throw with the most likely value (winds change gradually),
                    # then tell from the dart's flight which one it really was and learn the digit
                    guess = min(cands, key=lambda c: abs(c - last_mph))
                    pending = {"wind": dict(rnd.wind), "cands": cands}
                    rnd.wind = dict(rnd.wind, mph=guess, guessed=True)
                    wind = wind_vector(rnd.wind)
                    print(f"   wind number not readable ('{pending['wind']['digits']} mph', picture {rnd.wind_file}): "
                          f"throwing as {guess} mph (the last wind was {last_mph}) - tell Claude the real value so it "
                          "can learn the digit")
                click_at = (int(mon["left"] + mon["width"] / 2), int(rnd.board["bottom"] - 40))
                if ms.position != click_at:
                    ms.position = click_at
                next_plan, plan, last_why = 0.0, None, None
            t, sub = grab(sct, rnd.aim_reg)
            tip = dd.find_tip(sub)
            if tip:
                rnd.add(t, tip[0] + rnd.aim_reg["left"], tip[1] + rnd.aim_reg["top"])
            age = time.perf_counter() - rnd.t0
            if age < 1.3 or time.perf_counter() < next_plan:
                continue
            if age > 12:
                print(f"   no throw planned in 12 s ({last_why}) - next round")
                rnd = None
                continue
            next_plan = time.perf_counter() + 0.12
            rnd.refit_pivot()
            t_ref = time.perf_counter()
            samples = [(q[0] - t_ref, q[1], q[2]) for q in rnd.samples if t_ref - q[0] < 2.5]
            sw = sweep_fit(samples, (rnd.pivot["x"], rnd.pivot["y"]))
            if sw is None or sw["rms"] > 1.0 or sw["t_last"] - sw["t_first"] < 0.9:
                last_why = "aim sweep not clear"
                continue
            plan, why = plan_throw(model, rnd, sw, wind, t_min=0.15)
            if plan is None:
                last_why = why
                continue
            if plan["t_release"] > 0.35:
                continue  # still far off: refit the sweep closer to the moment
            # ---- final approach: keep watching the aim right up to the click. Every new sample refits
            # the sweep's phase (period kept) on the last second and recomputes the moment the aim
            # reaches plan['aim_deg'] - no blind extrapolation over half a second any more
            t_rel_abs = final_approach(sct, rnd, sw["P"], plan, model["delay_s"], press_ms / 1000)
            if t_rel_abs is None:
                next_plan = 0.0
                continue
            t_press_abs = t_rel_abs - press_ms / 1000
            sess.events.clear()
            while time.perf_counter() < t_press_abs:
                pass
            press = time.perf_counter()
            ms.press(mouse.Button.left)
            while time.perf_counter() < t_rel_abs:
                pass
            ms.release(mouse.Button.left)
            pre = [q for q in rnd.samples if q[0] <= press]
            plan_rec = {k: v for k, v in plan.items() if k not in ("t_launch", "t_release")}
            plan_rec["release_late_ms"] = round((time.perf_counter() - t_rel_abs) * 1000, 1)
            print(f"   [{now()}] throw: aim {plan['aim_deg']:.1f} deg (sweeping {plan['rate_deg_s']:+.0f} deg/s) for "
                  f"{plan['segment']} at y {plan['target_y']:.0f}")
            shot, model = record_throw(sess, sct, rnd, bg_mask, press, pre, shots, model, cfg, "bot", plan_rec)
            thrown += 1
            if shot and shot.get("segment"):
                pts_total += shot["points"]
                print(f"   -> {shot['segment']['color']} +{shot['points']}  (bot total {pts_total} in {thrown} throws)")
            elif shot:
                print("   -> landing not seen - missed the board?")
            rnd = None
    print(f"done: {thrown} throws, {pts_total} points")


def shot_line(shot, k):
    f = lambda v, u="": "?" if v is None else f"{v:.1f}{u}"
    tr = shot.get("track_fit")
    seg = shot["segment"]
    phys = f"flight {tr['n']} pts" if tr else f"flight: only {len(in_flight(shot))} points in the air"
    land = shot["land"]
    where = f"landed y {land['y']:.0f} -> {seg['color']} +{seg['points']}" if land and seg else \
        f"landed y {land['y']:.0f} (off the board?)" if land else f"landing not seen ({shot['land_from']})"
    rel = f", released +{shot['release_s'] * 1000:.0f}ms" if shot["release_s"] is not None else ""
    pred = ""
    if shot.get("predicted_y") is not None and land:
        pred = f" | model said y {shot['predicted_y']:.0f} ({shot['predicted_y'] - land['y']:+.0f})"
    sw = shot.get("sweep")
    swt = f", sweep {sw['P']:.2f}s" if sw else ""
    return (f"   shot {k}: aim {f(shot['angle_at_press'], ' deg')} at click{rel}, ~{f(shot.get('angle_at_launch'), ' deg')} "
            f"at launch{swt} | {phys} | {where}{pred}")


# ------------------------------------------------------------------------------------------ fit
def fit_summary():
    shots = backfill(load_json(SHOTS, []))
    SHOTS.write_text(json.dumps(shots, indent=1))
    model, data = fit_model(shots)
    if model is None:
        print(f"only {len(data)} usable throws - calibrate more")
        return
    cfg = load_json(CONFIG, {})
    cfg["model"] = model
    save_cfg(cfg)
    print(f"model from {model['shots']} throws:")
    print(f"   launch speed {model['v']:.0f} px/s, gravity {model['g']:.0f} px/s2, wind {model['k_wind']:.1f} px/s2 per mph")
    print(f"   the dart leaves {model['delay_s'] * 1000:.0f} ms after the release, {model['launch_r']:.0f} px from the pivot, "
          f"angle offset {model['angle_off']:+.1f} deg")
    print(f"   landing error: rms {model['land_rms_px']} px  (board segments are 63-122 px tall; red is 63)")
    p = model_params(model)
    for s in shots:
        inp = shot_inputs(s)
        if inp is None:
            continue
        _, land = simulate(p, inp)
        ly = s["land"]["y"] if s.get("land") else None
        print(f"   {s['time'][11:]} {wind_text(s['round'].get('wind')):28s} aim@click {s.get('angle_at_press') or 0:5.1f} "
              f"predicted y {land[1]:6.0f}  actual {'?' if ly is None else f'{ly:.0f}'} ({s.get('land_from')})"
              + ("" if ly is None or not np.isfinite(land[1]) else f"  err {land[1] - ly:+.0f}"))


# ------------------------------------------------------------------------------------------ main
class _Tee:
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
    tee = _Tee(HERE / "logs" / f"darts_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    sys.stdout = tee
    sys.stderr = tee
    print(f"[{now()}] darts_bot {' '.join(sys.argv[1:])}")
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--watch", action="store_true")
    a.add_argument("--calibrate", action="store_true")
    a.add_argument("--fit", action="store_true")
    a.add_argument("--play", action="store_true", help="the bot throws (and records every throw)")
    args = a.parse_args()
    try:
        if args.fit:
            fit_summary()
            return
        if not (args.watch or args.calibrate or args.play):
            a.print_help()
            return
        print("Looking for Throwy Darts on screen...")
        mon = detect()
        if mon is None:
            print("   not found - open the darts minigame and try again")
            sys.exit(1)
        if args.play:
            play(mon)
        else:
            calibrate(mon, watch_only=args.watch)
    except SystemExit as e:
        print(e)
    except Exception:
        import traceback

        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
