"""
Idleon chopping minigame auto-clicker.

How it works
  * Every frame it screenshots ONLY the bar area (plus the strip above it where the leaf pointer flies).
  * It reads the bar's centre row and classifies each pixel as yellow / green / red, so it always
    knows where the zones are right now (they move between chops).
  * It finds the leaf pointer's x position. The leaf bounces at constant speed between two fixed walls,
    so BounceModel fits that motion to the last 0.5 s of positions (across bounces), which averages
    out the game's uneven frame pacing, and predicts where it will be when a click lands.
  * When the predicted position is inside the yellow zone (or green if no yellow exists), it left-clicks
    the CHOP button.
  * After each click it watches for the zones to re-shuffle (= the game registered the chop), estimates
    where the leaf really was at that moment, and nudges the lead time toward zero error. The tuned
    lead is saved in chop_config.json. Each click gets one timeline PNG in logs/ (see Logger).

Usage
  python chop_bot.py            find the bar + CHOP button on screen automatically, then run
  python chop_bot.py --recalibrate    manual calibration with F8 (if auto-detection gets it wrong)
  python chop_bot.py --lead-ms 55     starting lead (default: last tuned value, or 40)
  python chop_bot.py --no-auto-lead   keep the lead fixed
  python chop_bot.py --test shot.png X Y   check detection on a screenshot; X Y = any point on the bar

Hotkeys while running:  F8 = pause / resume,  Esc = quit
"""
import argparse
import colorsys
import ctypes
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).with_name("chop_config.json")
NONE, RED, YELLOW, GREEN = 0, 1, 2, 3

# Make screen coordinates and mouse coordinates agree on scaled (125%/150%) displays.
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


# ---------------------------------------------------------------- detection
def classify(rgb: np.ndarray) -> np.ndarray:
    """rgb: (..., 3) uint8 -> zone class per pixel, by hue."""
    a = rgb.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(-1), a.min(-1)
    d = mx - mn + 1e-6
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    sat = d / (mx + 1e-6)
    ok = (sat > 0.45) & (mx > 0.35)
    out = np.zeros(rgb.shape[:-1], np.uint8)
    out[ok & ((h < 15) | (h > 330))] = RED
    out[ok & (h >= 38) & (h <= 65)] = YELLOW
    out[ok & (h >= 75) & (h <= 150)] = GREEN
    return out


def segments(row: np.ndarray, cls: int):
    """Contiguous [start, end) runs of a class along a 1-D array."""
    m = np.concatenate([[False], row == cls, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def find_leaf(strip: np.ndarray, min_rows: int):
    """strip: (H, W, 3) area above the bar. Returns leaf centre x or None."""
    s = strip.astype(np.int16)
    r, g, b = s[..., 0], s[..., 1], s[..., 2]
    green = (g > 90) & (g > r + 25) & (g > b + 45)
    cols = green.sum(0)
    if cols.max() < min_rows:
        return None
    # leaf = the tallest green column cluster; static vine bits are short
    strong = cols >= max(min_rows, cols.max() * 0.5)
    xs = np.where(strong)[0]
    peak = int(np.argmax(cols))
    xs = xs[np.abs(xs - peak) < strip.shape[0]]  # keep the cluster around the peak
    return float(xs.mean())


def calibrate_from_point(img: np.ndarray, x: int, y: int):
    """Given a full screenshot and a point on the bar, find the bar's box."""
    if classify(img[y, x]) == NONE:
        raise ValueError(f"Point ({x},{y}) is not on the red/yellow/green bar (colour {img[y, x]}).")
    def extend(mask, i, step, gap=3):
        # walk while on bar colours, jumping over the 1-2px blended edges between zones
        last, j = i, i
        while 0 <= j + step < len(mask) and abs(j + step - last) <= gap:
            j += step
            if mask[j]:
                last = j
        return last

    row = classify(img[y]) != NONE
    col = classify(img[:, x]) != NONE
    l, r = extend(row, x, -1), extend(row, x, 1)
    t, btm = extend(col, y, -1, gap=1), extend(col, y, 1, gap=1)
    return {"left": int(l), "right": int(r + 1), "top": int(t), "bottom": int(btm + 1)}


def _runs(mask: np.ndarray, gap: int = 3):
    """[start, end) runs of True in a 1-D mask, bridging holes of up to `gap` px."""
    runs = segments(mask.astype(np.uint8), 1)
    out = []
    for a, b in runs:
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def find_bar(img: np.ndarray, cls: np.ndarray = None):
    """
    Look for the chopping bar anywhere in a screenshot: a long horizontal strip made only of the
    bar's red / yellow / green, with vertical colour bands. Returns the bar box (image coords) or None.
    """
    cls = classify(img) if cls is None else cls
    on = cls != NONE
    best = None
    for y in np.where(on.sum(1) >= 120)[0]:
        for a, b in _runs(on[y]):
            if b - a < 120 or (best and b - a <= best[0]):
                continue
            seg = cls[y, a:b]
            red, zone = (seg == RED).mean(), ((seg == YELLOW) | (seg == GREEN)).mean()
            if red < 0.03 or zone < 0.03 or (seg == NONE).mean() > 0.05:
                continue
            mid = a + int(np.argmax(seg[(b - a) // 2:] != NONE)) + (b - a) // 2
            best = (b - a, mid, y)
    if best is None:
        return None
    bar = calibrate_from_point(img, best[1], best[2])
    h, w = bar["bottom"] - bar["top"], bar["right"] - bar["left"]
    if not (6 <= h <= 100 and w >= 5 * h):
        return None
    # the zones are vertical bands: rows near the top and bottom must look like the centre row
    rows = [cls[y, bar["left"]:bar["right"]] for y in (bar["top"] + h // 4, (bar["top"] + bar["bottom"]) // 2,
                                                         bar["bottom"] - 1 - h // 4)]
    if min((rows[0] == rows[1]).mean(), (rows[2] == rows[1]).mean()) < 0.9:
        return None
    return bar


def find_chop_button(cls: np.ndarray, bar):
    """Centre of the big green CHOP button right of the bar (image coords), or None."""
    h, w = bar["bottom"] - bar["top"], bar["right"] - bar["left"]
    x0, x1 = bar["right"] + 3, min(cls.shape[1], bar["right"] + int(w * 0.4))
    y0, y1 = max(0, bar["top"] - 2 * h), min(cls.shape[0], bar["bottom"] + 2 * h)
    g = cls[y0:y1, x0:x1] == GREEN
    if g.size == 0:
        return None
    cols = g.sum(0)
    if cols.max() < h * 0.6:
        return None
    # the button is the first wide block of green columns (its text and outline cut the green into
    # slices, so the threshold is low; vines are short and only a few px wide)
    blocks = [(a, b) for a, b in _runs(cols >= cols.max() * 0.25, gap=4) if b - a >= h]
    if not blocks:
        return None
    a, b = blocks[0]
    rows = g[:, a:b].sum(1)
    ys = np.where(rows >= rows.max() * 0.5)[0]
    return int(x0 + (a + b) / 2), int(y0 + (ys.min() + ys.max()) / 2)


def button_from_offset(bar, cfg):
    """Fallback: put the button where it was relative to the bar last time (scaled to the bar size)."""
    w, h = bar["right"] - bar["left"], bar["bottom"] - bar["top"]
    old = cfg.get("bar")
    if old and cfg.get("click"):
        ow, oh = old["right"] - old["left"], old["bottom"] - old["top"]
        fx = (cfg["click"][0] - old["right"]) / ow
        fy = (cfg["click"][1] - (old["top"] + old["bottom"]) / 2) / oh
    else:
        fx, fy = 0.2, 0.0  # measured on earlier calibrations: 80 px right of a 400 px bar
    return int(bar["right"] + fx * w), int((bar["top"] + bar["bottom"]) / 2 + fy * h)


class Geometry:
    def __init__(self, bar):
        self.bar = bar
        bh = bar["bottom"] - bar["top"]
        self.bar_h = bh
        self.center_y = (bar["top"] + bar["bottom"]) // 2
        pad = bh  # leaf can hang a bit past the bar ends
        self.cap = {
            "left": bar["left"] - pad,
            "top": max(0, bar["top"] - int(bh * 2.2)),
            "width": (bar["right"] - bar["left"]) + 2 * pad,
            "height": 0,
        }
        self.cap["height"] = bar["bottom"] - self.cap["top"]
        self.strip_end = bar["top"] - self.cap["top"] - 4  # rows above the bar's frame
        self.row_y = self.center_y - self.cap["top"]
        self.row = None  # classified bar row of the last analysed frame
        self.bar_x0 = bar["left"] - self.cap["left"]
        self.bar_x1 = bar["right"] - self.cap["left"]

    def analyse(self, frame: np.ndarray):
        """frame: capture-area RGB. Returns (leaf_x, targets, label) in capture coords."""
        row = classify(frame[self.row_y, self.bar_x0:self.bar_x1])
        self.row = row
        if (row != NONE).mean() < 0.9:
            return None, [], "none"  # bar not on screen (game over / menu)
        yellow = [(a + self.bar_x0, b + self.bar_x0) for a, b in segments(row, YELLOW) if b - a >= 3]
        green = [(a + self.bar_x0, b + self.bar_x0) for a, b in segments(row, GREEN) if b - a >= 3]
        targets, label = (yellow, "yellow") if yellow else (green, "green")
        leaf = find_leaf(frame[: self.strip_end], min_rows=max(4, self.bar_h // 2))
        return leaf, targets, label


# ---------------------------------------------------------------- leaf motion model
class Track:
    """
    One fitted leaf motion: constant speed s, bouncing between walls L and L+W.
    Positions are kept "unfolded": u grows forever, folding u mod 2W back onto the bar gives x.
    """

    def __init__(self, u, t, s, L, W, rms=0.0, n=0):
        self.u, self.t, self.s, self.L, self.W, self.rms, self.n = u, t, s, L, W, rms, n

    def unf(self, T):
        return self.u + self.s * (T - self.t)

    def pos(self, T):
        m = self.unf(T) % (2 * self.W)
        return self.L + (m if m < self.W else 2 * self.W - m)

    def dir(self, T):
        return 1 if self.unf(T) % (2 * self.W) < self.W else -1

    def time_to(self, x, T0):
        """Seconds after T0 until the leaf is next at x."""
        c = min(max(x - self.L, 0.0), self.W)
        u0 = self.unf(T0)
        return min(((k - u0) % (2 * self.W)) / self.s for k in (c, 2 * self.W - c))


class BounceModel:
    """Fits a Track to the last WINDOW seconds of leaf positions, across bounces."""

    WINDOW, OUTLIER, GAP = 0.5, 30.0, 0.15

    def __init__(self, bar_w):
        self.bar_w = bar_w
        self.pts = deque()
        self.seen = deque(maxlen=3000)  # recent leaf x's -> the walls are their min/max
        self.track = None

    def reset(self):
        self.pts.clear()
        self.track = None

    @property
    def last(self):
        return self.pts[-1] if self.pts else None

    def add(self, t, x):
        if self.pts and t - self.pts[-1][0] > self.GAP:
            self.reset()
        self.pts.append((t, x))
        self.seen.append(x)
        while t - self.pts[0][0] > self.WINDOW:
            self.pts.popleft()
        L, R = min(self.seen), max(self.seen)
        if R - L < 0.8 * self.bar_w or len(self.pts) < 4:
            self.track = None  # walls not seen yet, or too little data
            return
        if self.track is None or self.track.L != L or self.track.W != R - L:
            self.track = self._bootstrap(L, R - L)
        if self.track is not None:
            self.track = self._fit(self.track)

    def _bootstrap(self, L, W):
        """Rough start from the points since the last turn (straight line)."""
        ts = np.array([p[0] for p in self.pts])
        xs = np.array([p[1] for p in self.pts])
        d = np.sign(np.diff(xs))
        i = len(xs) - 1
        while i > 0 and d[i - 1] == d[-1]:
            i -= 1
        if len(xs) - i < 3:
            return None
        v = float(np.polyfit(ts[i:] - ts[-1], xs[i:], 1)[0])
        if abs(v) < 50:
            return None
        c = xs[-1] - L
        return Track(c if v > 0 else 2 * W - c, ts[-1], abs(v), L, W)

    def _fit(self, tr):
        ts = np.array([p[0] for p in self.pts])
        xs = np.array([p[1] for p in self.pts])
        L, W = tr.L, tr.W
        c1 = np.clip(xs - L, 0, W)
        c2 = 2 * W - c1
        t_ref = ts[-1]
        for _ in range(2):
            pred = tr.u + tr.s * (ts - tr.t)
            n1 = c1 + 2 * W * np.round((pred - c1) / (2 * W))
            n2 = c2 + 2 * W * np.round((pred - c2) / (2 * W))
            um = np.where(np.abs(n1 - pred) <= np.abs(n2 - pred), n1, n2)
            keep = np.abs(um - pred) < self.OUTLIER
            if keep.sum() < 4:
                return None
            s, u = np.polyfit(ts[keep] - t_ref, um[keep], 1)
            if s <= 50:
                return None
            tr = Track(float(u), t_ref, float(s), L, W)
        res = um[keep] - (tr.u + tr.s * (ts[keep] - t_ref))
        tr.rms, tr.n = float(np.sqrt(np.mean(res ** 2))), int(keep.sum())
        return tr


# ---------------------------------------------------------------- test mode
def run_test(path, x=None, y=None):
    from PIL import Image, ImageDraw

    im = Image.open(path).convert("RGB")
    img = np.asarray(im)
    cls = classify(img)
    bar = calibrate_from_point(img, x, y) if x is not None else find_bar(img, cls)
    if bar is None:
        print("no chopping bar found in", path)
        return
    btn = find_chop_button(cls, bar)
    print("CHOP button:", btn if btn else "not found")
    if btn:
        ImageDraw.Draw(im).ellipse([btn[0] - 5, btn[1] - 5, btn[0] + 5, btn[1] + 5], outline=(0, 0, 255), width=3)
    geo = Geometry(bar)
    c = geo.cap
    frame = img[c["top"]: c["top"] + c["height"], max(0, c["left"]): c["left"] + c["width"]]
    if c["left"] < 0:  # pad if the bar is near the image edge
        frame = np.pad(frame, ((0, 0), (-c["left"], 0), (0, 0)))
    leaf, targets, label = geo.analyse(frame)
    print("bar box:", bar)
    print("leaf x (screen):", None if leaf is None else round(leaf + c["left"], 1))
    print(f"target ({label}):", [(int(a + c['left']), int(b + c['left'])) for a, b in targets])
    d = ImageDraw.Draw(im)
    d.rectangle([bar["left"], bar["top"], bar["right"], bar["bottom"]], outline=(255, 0, 255))
    for a, b in targets:
        d.rectangle([a + c["left"], bar["top"] - 3, b + c["left"], bar["bottom"] + 3], outline=(0, 0, 255), width=2)
    if leaf is not None:
        lx = leaf + c["left"]
        d.line([lx, c["top"], lx, bar["bottom"]], fill=(255, 0, 255), width=2)
    out = Path(path).with_name(Path(path).stem + "_detected.png")
    im.save(out)
    print("annotated:", out)


# ---------------------------------------------------------------- live mode
def wait_for_f8(prompt):
    from pynput import keyboard, mouse

    print(prompt)
    done = threading.Event()

    def on_press(k):
        if k == keyboard.Key.f8:
            done.set()
            return False
        if k == keyboard.Key.esc:
            sys.exit(0)

    with keyboard.Listener(on_press=on_press) as l:
        l.join()
    return mouse.Controller().position


def calibrate():
    import mss

    print("\nCALIBRATION - open the chopping minigame in Idleon first.")
    bx, by = wait_for_f8("1) Hover the mouse over the coloured part of the bar and press F8.")
    with mss.mss() as sct:
        mon = sct.monitors[0]
        shot = np.asarray(sct.grab(mon))[..., :3][..., ::-1]
        bar = calibrate_from_point(shot, int(bx - mon["left"]), int(by - mon["top"]))
        for k in ("left", "right"):
            bar[k] += mon["left"]
        for k in ("top", "bottom"):
            bar[k] += mon["top"]
    print("   bar found:", bar)
    cx, cy = wait_for_f8("2) Hover the mouse over the CHOP button and press F8.")
    cfg = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}  # keep the tuned lead_ms
    cfg.update(bar=bar, click=[int(cx), int(cy)])
    CONFIG.write_text(json.dumps(cfg, indent=2))
    print(f"   saved to {CONFIG}\n")
    return cfg


def auto_calibrate(timeout=20.0):
    """
    Find the bar and the CHOP button on screen by themselves. Screenshots every monitor; mss reports
    where the virtual desktop starts, so image pixels convert exactly to screen/mouse coordinates.
    Returns the updated config, or None if the minigame wasn't found within `timeout` seconds.
    """
    import mss

    cfg = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}
    print("Looking for the chopping minigame on screen...")
    end = time.time() + timeout
    with mss.mss() as sct:
        mon = sct.monitors[0]  # all monitors together
        while time.time() < end:
            shot = np.asarray(sct.grab(mon))[..., :3][..., ::-1]
            cls = classify(shot)
            bar = find_bar(shot, cls)
            if bar:
                btn = find_chop_button(cls, bar)
                how = "found"
                if btn is None:
                    btn, how = button_from_offset(bar, cfg), "guessed from the last position"
                dx, dy = mon["left"], mon["top"]
                bar = {k: v + (dx if k in ("left", "right") else dy) for k, v in bar.items()}
                cfg.update(bar=bar, click=[int(btn[0] + dx), int(btn[1] + dy)])
                CONFIG.write_text(json.dumps(cfg, indent=2))
                print(f"   bar {bar}")
                print(f"   CHOP button at {tuple(cfg['click'])} ({how})")
                return cfg
            time.sleep(0.5)
    return None


def run(cfg, lead_ms, cooldown, auto_lead):
    import mss
    from pynput import keyboard, mouse

    geo = Geometry(cfg["bar"])
    m = mouse.Controller()
    state = {"paused": False, "quit": False}

    def on_press(k):
        if k == keyboard.Key.f8:
            state["paused"] = not state["paused"]
            print("PAUSED" if state["paused"] else "RUNNING")
        elif k == keyboard.Key.esc:
            state["quit"] = True
            return False

    keyboard.Listener(on_press=on_press).start()
    log = Logger(geo, lead_ms)
    tracker = ClickTracker()
    model = BounceModel(geo.bar_x1 - geo.bar_x0)
    print(f"RUNNING  (F8 pause/resume, Esc quit)   log: {log.dir}")
    print(f"lead: {lead_ms:.1f}" + ("  (auto-tuning)" if auto_lead else ""))

    last_click = 0.0
    n_click = 0
    lead = lead_ms / 1000.0
    frame_dt = 0.0167  # running average of time between fresh frames
    with mss.mss() as sct:
        while not state["quit"]:
            if state["paused"]:
                time.sleep(0.05)
                model.reset()
                continue
            t = time.perf_counter()
            frame = np.asarray(sct.grab(geo.cap))[..., :3][..., ::-1]
            leaf, targets, label = geo.analyse(frame)
            log.frame(t, leaf, label, targets)
            tracker.frame(t, geo.row, leaf)
            for res in tracker.results():
                log.result(res, lead * 1000)
                if auto_lead and res["err_ms"] is not None and abs(res["err_ms"]) < 60:
                    # small damped steps: each measurement is only good to about +-half a frame
                    step = max(-5.0, min(5.0, 0.1 * res["err_ms"]))
                    lead = max(0.0, min(0.15, lead + step / 1000))
                    cfg["lead_ms"] = round(lead * 1000, 1)
                    CONFIG.write_text(json.dumps(cfg, indent=2))
                    print(f"lead: {lead * 1000:.1f}")
            if leaf is None:
                continue
            last = model.last
            if last is not None and abs(leaf - last[1]) < 0.5:
                continue  # stale frame: the game hasn't drawn a new one, its timestamp would lie
            if last is not None and t - last[0] < 0.1:
                frame_dt = 0.9 * frame_dt + 0.1 * (t - last[0])
            model.add(t, leaf)
            tr = model.track
            if tr is None or not targets or t - last_click < cooldown:
                continue

            # When does the leaf next reach each zone's centre, counting from when a click sent now
            # would land? Bounces included. Take the soonest; if it is before the next frame would
            # arrive, wait for it precisely and click, so a fast leaf can't skip a narrow zone.
            now = time.perf_counter()
            wait, a, b = min((tr.time_to((za + zb) / 2, now + lead), za, zb) for za, zb in targets)
            if wait <= frame_dt * 1.5:
                fire_at = now + wait
                while time.perf_counter() < fire_at:
                    pass  # busy-wait: sleep() is too coarse on Windows
            else:
                # centre just missed: still click if the leaf will be safely inside, heading away from
                # the centre, when the click lands (otherwise wait for the next pass)
                land, d = tr.pos(now + lead), tr.dir(now + lead)
                late = [(za, zb) for za, zb in targets
                        if za + max(3, (zb - za) * 0.2) <= land <= zb - max(3, (zb - za) * 0.2)
                        and (land - (za + zb) / 2) * d > 0]
                if not late:
                    continue
                (a, b), wait = late[0], 0.0
            old = m.position
            m.position = tuple(cfg["click"])
            t_click = time.perf_counter()
            m.click(mouse.Button.left)
            m.position = old
            last_click = time.perf_counter()
            n_click += 1
            x_pred = tr.pos(t_click + lead)  # where the leaf should be when the game sees the click
            v = tr.s * tr.dir(t_click + lead)
            info = dict(zone=label, leaf=round(leaf), zone_px=f"{a}-{b}", width=int(b - a), v=round(v),
                        pred=round(x_pred), waited_ms=round(wait * 1000, 1), fit_rms=round(tr.rms, 1),
                        fit_n=tr.n, frame_ms=round(frame_dt * 1000, 1), n_targets=len(targets))
            print(f"click #{n_click}", " ".join(f"{k}={v_}" for k, v_ in info.items()))
            log.click(n_click, t_click, info)
            tracker.click(n_click, t_click, lead * 1000, tr, v, (a, b), geo.bar_x0)
    log.close()


class ClickTracker:
    """
    Keeps the last few hundred ms of the bar (one classified row + leaf x per frame).
    After a click it watches for the zone layout to change: the first changed frame is when the
    game registered the chop. Comparing that moment with when we expected the click to land
    (click + lead) gives the timing error; the motion model gives where the leaf was.
    """

    PRE, POST, TIMEOUT = 30, 8, 0.4  # frames before the click / after landing to keep; s to wait

    def __init__(self):
        self.buf = deque(maxlen=120)  # (id, t, row, leaf)
        self.id = 0
        self.p = None
        self.out = []

    def frame(self, t, row, leaf):
        if row is None:
            return
        prev = self.buf[-1] if self.buf else None
        self.id += 1
        self.buf.append((self.id, t, row, leaf))
        p = self.p
        if p is None or prev is None:
            return
        if p["land"] is None:
            if t <= p["t"]:
                return
            if t - p["t"] > self.TIMEOUT:
                self._finish()
            elif int((row != prev[2]).sum()) >= p["thresh"]:
                p["land"] = (prev, self.buf[-1])
        elif self.id - p["land"][1][0] >= self.POST:
            self._finish()

    def click(self, n, t, lead_ms, track, v, zone, bar_x0):
        if self.p:
            self._finish()
        pre = list(self.buf)[-11:]
        # zones may wobble a pixel or two on their own; only a bigger change counts as "chopped"
        noise = max((int((b[2] != a[2]).sum()) for a, b in zip(pre, pre[1:])), default=0)
        self.p = dict(n=n, t=t, lead_ms=lead_ms, track=track, v=v, zone=zone, bar_x0=bar_x0,
                      id=self.id, thresh=max(2, noise + 2), land=None)

    def _finish(self):
        p, self.p = self.p, None
        frames = [e for e in self.buf if e[0] > p["id"] - self.PRE]
        res = dict(n=p["n"], v=p["v"], zone=p["zone"], frames=frames, track=p["track"],
                   click_id=p["id"], bar_x0=p["bar_x0"], land_id=None, lag_ms=None, hit_x=None,
                   err_ms=None, in_zone=None)
        if p["land"]:
            prev, land = p["land"]
            # the game saw the click somewhere between these two frames: take the midpoint
            t_hit = (prev[1] + land[1]) / 2
            a, b = p["zone"]
            res["land_id"] = land[0]
            res["lag_ms"] = (t_hit - p["t"]) * 1000
            res["err_ms"] = res["lag_ms"] - p["lead_ms"]  # > 0 = landed later than we planned
            res["hit_x"] = p["track"].pos(t_hit)
            res["in_zone"] = a <= res["hit_x"] <= b
        self.out.append(res)

    def results(self):
        out, self.out = self.out, []
        return out


ZONE_RGB = np.array([(45, 45, 45), (200, 55, 55), (235, 205, 45), (70, 175, 70)], np.uint8)


class Logger:
    """
    logs/<stamp>/chop_log.txt   one line per click + its measured result
    logs/<stamp>/frames.csv     every captured frame (t, leaf x, target zones) for offline replay
    logs/<stamp>/NNN_timeline.png  per click: one row per frame, time flows down
        bar colours = zones, magenta = leaf, white dots = motion model, blue lines = aimed zone,
        white tick = click,
        cyan tick = frame where the game reacted, cyan dot = estimated leaf position at that moment
    """

    def __init__(self, geo, lead_ms):
        from datetime import datetime

        self.geo = geo
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = Path(__file__).with_name("logs") / stamp
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "chop_log.txt"
        self.f = open(self.path, "a", encoding="utf-8", buffering=1)
        self.f.write(f"start {stamp} lead_ms={lead_ms} bar={geo.bar}\n")
        self.csv = open(self.dir / "frames.csv", "w", encoding="utf-8")
        self.csv.write("t_ms,leaf_x,label,targets,event\n")
        self.t0 = time.perf_counter()
        self.fps_t, self.fps_n = self.t0, 0
        self.stats = dict(clicks=0, landed=0, measured=0, in_zone=0, err=[])

    def frame(self, t, leaf, label, targets):
        lx = "" if leaf is None else f"{leaf:.1f}"
        tg = " ".join(f"{int(a)}-{int(b)}" for a, b in targets)
        self.csv.write(f"{(t - self.t0) * 1000:.1f},{lx},{label},{tg},\n")
        self.fps_n += 1
        if t - self.fps_t >= 5:
            self.f.write(f"{time.strftime('%H:%M:%S')} fps={self.fps_n / (t - self.fps_t):.0f}\n")
            self.fps_t, self.fps_n = t, 0

    def click(self, n, t, info):
        self.stats["clicks"] += 1
        self.csv.write(f"{(t - self.t0) * 1000:.1f},,,,click{n}\n")
        self.f.write(f"{time.strftime('%H:%M:%S')} #{n} " + " ".join(f"{k}={v}" for k, v in info.items()) + "\n")

    def result(self, res, lead_ms):
        s = self.stats
        n = res["n"]
        if res["land_id"] is None:
            line = f"result #{n} no reaction seen within {ClickTracker.TIMEOUT * 1000:.0f} ms"
        else:
            s["landed"] += 1
            line = f"result #{n} lag={res['lag_ms']:.0f}ms"
            if res["err_ms"] is not None:
                s["measured"] += 1
                s["in_zone"] += bool(res["in_zone"])
                s["err"].append(res["err_ms"])
                a, b = res["zone"]
                line += (f" hit~{res['hit_x']:.0f} zone={a}-{b} err={res['err_ms']:+.1f}ms"
                         f" {'IN' if res['in_zone'] else 'MISS'}")
        if s["err"]:
            recent = s["err"][-20:]
            line += (f"  | session {s['in_zone']}/{s['measured']} in zone,"
                     f" avg err {sum(recent) / len(recent):+.1f}ms (last {len(recent)}), lead={lead_ms:.1f}")
        print(line)
        self.f.write(f"{time.strftime('%H:%M:%S')} {line}\n")
        self.csv.flush()
        threading.Thread(target=self._timeline, args=(res, lead_ms), daemon=True).start()

    def _timeline(self, res, lead_ms):
        from PIL import Image, ImageDraw

        SX, SY, M, HEAD = 2, 3, 8, 12  # x scale, px per frame, left margin, header height
        frames = res["frames"]
        w = len(frames[0][2])
        im = Image.new("RGB", (M + w * SX, HEAD + len(frames) * SY), (20, 20, 20))
        d = ImageDraw.Draw(im)
        x0 = res["bar_x0"]
        bx = lambda x: M + (x - x0) * SX  # capture x -> image x
        for i, (fid, _, row, leaf) in enumerate(frames):
            y = HEAD + i * SY
            if len(row) == w:
                strip = Image.fromarray(ZONE_RGB[row][None]).resize((w * SX, SY), Image.NEAREST)
                im.paste(strip, (M, y))
            mx = res["track"].pos(frames[i][1])  # where the model (fitted at click time) puts the leaf
            if x0 <= mx < x0 + w:
                d.point([(bx(mx), y + SY // 2), (bx(mx) + 1, y + SY // 2)], fill=(255, 255, 255))
            if leaf is not None and x0 <= leaf < x0 + w:
                d.rectangle([bx(leaf) - 1, y, bx(leaf) + 1, y + SY - 1], fill=(255, 0, 255))
            if fid == res["click_id"]:
                d.rectangle([0, y, M - 2, y + SY - 1], fill=(255, 255, 255))
            if fid == res["land_id"]:
                d.rectangle([0, y, M - 2, y + SY - 1], fill=(0, 220, 255))
                if res["hit_x"] is not None:
                    hx = bx(res["hit_x"])
                    d.ellipse([hx - 3, y - 3, hx + 3, y + 3], outline=(0, 220, 255), width=2)
        a, b = res["zone"]
        for x in (bx(a), bx(b)):
            d.line([x, HEAD, x, im.size[1]], fill=(60, 110, 255))
        err = "" if res["err_ms"] is None else f" err {res['err_ms']:+.1f}ms"
        lag = "" if res["lag_ms"] is None else f" lag {res['lag_ms']:.0f}ms"
        d.text((M, 0), f"#{res['n']} v={res['v']:.0f}px/s lead {lead_ms:.0f}ms{lag}{err}", fill=(220, 220, 220))
        im.save(self.dir / f"{res['n']:03d}_timeline.png")

    def close(self):
        self.f.write("stop\n")
        self.f.close()
        self.csv.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument("--lead-ms", type=float, default=None,
                   help="starting lead to cancel input lag (default: last tuned value in chop_config.json, or 40)")
    p.add_argument("--no-auto-lead", action="store_true", help="keep lead fixed instead of tuning it from results")
    p.add_argument("--cooldown", type=float, default=0.6, help="seconds to wait after each click")
    p.add_argument("--test", nargs="+", metavar="IMAGE [X Y]",
                   help="check detection on a screenshot (X Y = a point on the bar; omit to auto-detect)")
    a = p.parse_args()
    if a.test:
        run_test(a.test[0], *(int(v) for v in a.test[1:3]))
        return
    if a.recalibrate:
        cfg = calibrate()
    else:
        cfg = auto_calibrate()
        if cfg is None and CONFIG.exists():
            print("   not found - using the saved position (open the minigame, or Recalibrate if it moved)")
            cfg = json.loads(CONFIG.read_text())
        elif cfg is None:
            print("   not found - falling back to manual calibration")
            cfg = calibrate()
    lead = a.lead_ms if a.lead_ms is not None else cfg.get("lead_ms", 40.0)
    run(cfg, lead, a.cooldown, auto_lead=not a.no_auto_lead)


if __name__ == "__main__":
    main()
