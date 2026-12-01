"""
Idleon fishing minigame - calibration and auto-fishing.

    python fish_bot.py --calibrate      (launcher: Fishing > Calibrate)
    python fish_bot.py --play           (launcher: Fishing > Start) - see Fisher below

1. Screenshots the screen and finds the minigame: power bar, lane, throw spot (fish_detect.py).
   Saves them to fish_config.json.
2. Test throws, each one: hold the mouse on the throw spot, watch the power bar, release at a target
   fill, then follow the bobber until it lands. Records hold time, power (bar fill), landing spot and
   flight time.
     - "full": the most force (hold until the bar stops rising) - also measures how long it takes to fill;
       every other throw's power is measured as a fraction of this
     - "tap": the least force (press and release at once)
     - then fills from 10% to 90% in between
   A throw whose expected landing spot has a bomb near it is skipped and retried on a later layout
   (each throw brings a new layout).
3. Fits the formulas and writes fish_calibration.json (the previous one is kept as a dated backup).
   Every throw is also in logs/fish_<stamp>/throws.csv, with a picture of each landing.

Hotkeys: F8 pause / resume, Esc stop.
"""
import argparse
import csv
import ctypes
import json
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import fish_detect as fd
import fish_motion as fm

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "fish_config.json"
CALIB = HERE / "fish_calibration.json"
STATE = HERE / "fish_state.json"  # the release delay measured most recently (carried into the next session)

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def mss_instance():
    import mss

    return mss.MSS() if hasattr(mss, "MSS") else mss.mss()


# ---------------------------------------------------------------- UI detection
def detect_ui(timeout=20.0):
    """Find the minigame on any monitor. Returns screen-coordinate UI dict or None."""
    end = time.time() + timeout
    with mss_instance() as sct:
        mon = sct.monitors[0]
        while time.time() < end:
            shot = np.asarray(sct.grab(mon))[..., :3][..., ::-1]
            ui = fd.find_fishing(shot)
            if ui:
                dx, dy = mon["left"], mon["top"]
                for k in ("lane", "bar"):
                    ui[k] = {n: v + (dx if n in ("left", "right") else dy) for n, v in ui[k].items()}
                ui["throw"] = [ui["throw"][0] + dx, ui["throw"][1] + dy]
                return ui
            time.sleep(0.5)
    return None


class View:
    """Grabs just the minigame area and reads it (all results in screen coordinates)."""

    def __init__(self, ui, sct):
        self.ui, self.sct = ui, sct
        lane, bar = ui["lane"], ui["bar"]
        lane_w = lane["right"] - lane["left"]
        self.cap = {
            "left": bar["left"] - 10,
            "top": min(bar["top"], lane["top"] - int(lane_w * 0.45)) - 10,  # room for a high throw arc
        }
        self.cap["width"] = lane["right"] + 20 - self.cap["left"]
        self.cap["height"] = lane["bottom"] + 15 - self.cap["top"]
        ox, oy = self.cap["left"], self.cap["top"]
        self.bar = {k: v - (ox if k in ("left", "right") else oy) for k, v in bar.items()}
        self.lane = {k: v - (ox if k in ("left", "right") else oy) for k, v in lane.items()}
        self.base = None  # red pixels that belong to the scenery (umbrella, bombs) right now
        bw = bar["right"] - bar["left"]
        self.bobber_min_px = max(20, int(bw * bw * 0.35))

    def grab(self):
        t = time.perf_counter()
        return t, np.asarray(self.sct.grab(self.cap))[..., :3][..., ::-1]

    def fill(self, img):
        return fd.bar_fill(img, self.bar)

    def visible(self, img):
        """Is the minigame still on screen (lane band present)?"""
        lane = self.lane
        band = fd.lane_mask(img[lane["top"]:lane["bottom"], lane["left"]:lane["right"]])
        return band.mean() > 0.6

    def set_base(self, imgs):
        """Scenery = red pixels in at least 75% of the frames (umbrella...). Not a union: a bobber
        still being reeled in, or a swinging bomb, would otherwise hide the next bobber."""
        count = np.zeros(imgs[0].shape[:2], np.int16)
        for im in imgs:
            count += fd.red_mask(im)
        self.base = count >= 0.75 * len(imgs)

    def bobber(self, img):
        """(x, y) of the bobber's red cap in screen coords, or None."""
        m = fd.red_mask(img)
        if self.base is not None:
            m &= ~self.base
        m[:, : self.lane["left"]] = False  # power bar, umbrella, sand spot
        # keep only red that has the bobber's cream-white underside within a cap-height below it:
        # swinging bombs have red outlines too, but sea / lane / grey under them, never cream
        a = img.astype(np.int16)
        cream = (a[..., 0] > 230) & (a[..., 1] > 230)
        k = max(6, (self.bar["right"] - self.bar["left"]))
        cs = np.vstack([np.zeros((1, cream.shape[1]), np.int32), np.cumsum(cream, 0, dtype=np.int32)])
        rows = np.arange(m.shape[0])
        below = cs[np.minimum(rows + k + 1, m.shape[0])] - cs[rows + 1]
        m &= below > 0
        ys, xs = np.nonzero(m)
        if len(xs) < self.bobber_min_px // 3:
            return None
        # densest window of columns = the cap (stray red bits from moving bombs are smaller)
        w = max(8, (self.bar["right"] - self.bar["left"]) * 2)
        hist = np.bincount(xs, minlength=m.shape[1])
        win = np.convolve(hist, np.ones(w, int), "same")
        cx = int(np.argmax(win))
        sel = np.abs(xs - cx) <= w // 2
        if sel.sum() < self.bobber_min_px // 3:
            return None
        x, y = float(xs[sel].mean()), float(ys[sel].mean())
        # the bobber is red on top and cream-white underneath (bombs are grey)
        y0, y1 = int(y), min(img.shape[0], int(y) + w)
        under = img[y0:y1, max(0, int(x) - w // 2): int(x) + w // 2].astype(np.int16)
        if ((under[..., 0] > 230) & (under[..., 1] > 230)).sum() < 6:
            return None
        return x + self.cap["left"], y + self.cap["top"]

    def objects(self, img):
        """(creatures, bomb blobs) as screen-x intervals; creatures are (left, right, kind)."""
        ox = self.cap["left"]
        creatures = [(a + ox, b + ox, kind) for kind, mask in fd.CREATURES.items()
                     for a, b in fd.lane_objects(img, self.lane, mask, fd.MIN_WIDTH.get(kind, 8), 3,
                                                 fd.MIN_DENSITY.get(kind, 0.0))]
        bombs = [(a + ox, b + ox) for a, b in fd.lane_objects(img, self.lane, fd.bomb_mask, 12, 4)]
        return creatures, bombs

    def bombs(self, imgs):
        """Screen-x intervals the bombs occupy across these frames (red spikes on/above the lane)."""
        lane = self.lane
        h = lane["bottom"] - lane["top"]
        y0 = max(0, lane["top"] - 4 * h)
        occ = np.zeros(self.cap["width"], bool)
        for im in imgs:
            m = fd.red_mask(im[y0:lane["bottom"]])
            m[:, : lane["left"] + h] = False  # umbrella / sand spot
            occ |= m.sum(0) > 0
        return [(a + self.cap["left"], b + self.cap["left"]) for a, b in fd._runs(occ, gap=12)]


# ---------------------------------------------------------------- calibration
class Stop(Exception):
    pass


class Tee:
    """Print to the console (the launcher reads it) and into the run's log folder."""

    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a", encoding="utf-8")

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)
        self.stream.flush()
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


# bar fill while held vs seconds since it started moving - fitted on ~400 frames of 2026-11-21/22 throws
BAR_CURVE = (-0.3323, 1.4189, 0.4423, 0.0018)
_TAUS = np.linspace(0.0, 1.2, 2401)


def bar_at(curve, tau):
    return float(np.polyval(curve, tau))


def bar_tau(curve, fill):
    """Seconds after the bar starts moving at which it shows `fill` (inverse of the curve)."""
    fs = np.maximum.accumulate(np.polyval(curve, _TAUS))
    return float(np.interp(fill, fs, _TAUS))


def power_of(target):
    return 0.0 if target == "tap" else 1.0 if target == "full" else float(target)


class Calibrator:
    LOG_PREFIX = "fish"

    def __init__(self, ui):
        from pynput import keyboard, mouse

        self.ui = ui
        self.mouse = mouse
        self.m = mouse.Controller()
        self.state = {"paused": False, "quit": False}
        keyboard.Listener(on_press=self._key).start()
        lane = ui["lane"]
        self.lane_l, self.lane_w = lane["left"], lane["right"] - lane["left"]
        # POWER = the raw bar reading after release (0..~0.95 of the bar's height) - the same unit in
        # calibration and play (no rescaling by a "full" level, which varies from throw to throw).
        # where a power lands (landing fraction = polyval(fit, power)) - from the 2026-11-22 throws
        self.fit = (0.3276, 0.5057, 0.0849)
        # the bar's fill while held: fill = polyval(bar_curve, tau), tau = s since the bar started moving.
        # It speeds up (0.85/s at 10%, 1.95/s at 90%), so a straight-line guess undershoots the overshoot.
        self.bar_curve = BAR_CURVE
        # the bar ends where the curve is `lag` s after the moment we let go (input + game delay; ~45 ms)
        self.lag = 0.045
        # how much the release delay varies throw to throw (1 sigma, s) - random, measured ~15 ms;
        # sets how much a throw spreads (most for long throws, where the bar moves fastest)
        self.lag_sd = 0.015
        self.start_delay = 0.168  # s from pressing until the bar starts moving
        # the bar goes up AND back down while held: it reaches the top this long after it starts moving
        # (0.757 s on every throw measured, +-2 ms), then drains at the same speed. "full" = let go so
        # it stops right at the top; holding on past it only loses power. Letting go 0.708-0.726 s after
        # the bar started gave 1.000 (0.705-0.709 gave 0.973), so aim the middle: 0.770 - lag ~ 0.723 s.
        self.tau_top = 0.770
        self.max_power = 0.89  # highest bar reading to aim at: a full bar settles at 0.92-0.96, not repeatable
        self.flight_fit = (0.648, 0.634)  # flight seconds = polyval(flight_fit, landing fraction)
        self.margin = 0.065 * self.lane_w  # bomb safety margin: bobber half-width + aim + prediction error
        self.load_calibration()
        self.lag_prior = self.lag
        stamp =datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = HERE / "logs" / f"{self.LOG_PREFIX}_{stamp}"
        self.dir.mkdir(parents=True, exist_ok=True)
        if not isinstance(sys.stdout, Tee):
            sys.stdout = Tee(sys.stdout, self.dir / "console.txt")
        self.rows = []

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
            raise Stop

    def frac(self, x):
        return (x - self.lane_l) / self.lane_w

    def load_calibration(self):
        """Start from the last saved calibration (if any): landing curve, overshoot, hold, flight."""
        if not CALIB.exists():
            return
        c = json.loads(CALIB.read_text(encoding="utf-8"))
        q = c.get("landing_from_power", {}).get("quadratic")
        if c.get("version", 1) >= 2:
            if q:
                self.fit = (q["a"], q["b"], q["c"])
            if c.get("bar_curve"):
                self.bar_curve = tuple(c["bar_curve"])
            if c.get("lag_s") is not None:
                self.lag = c["lag_s"]
            if c.get("start_delay_s") is not None:
                self.start_delay = c["start_delay_s"]
            if c.get("max_aim_power"):
                self.max_power = c["max_aim_power"]
            if c.get("tau_top_s"):
                self.tau_top = c["tau_top_s"]
        else:
            # old file: its "power" was rescaled by a full level - refit the landing on the raw bar reading
            pts = [(r["raw_fill"], r["land_frac"]) for r in c.get("throws", [])
                   if r.get("landed") and r.get("target") != "full" and r.get("raw_fill") is not None]
            if len(pts) >= 6:
                p, l = np.array(pts).T
                self.fit = tuple(np.polyfit(p, l, 2))
        fl = c.get("flight_time")
        if fl:
            self.flight_fit = (fl["slope"], fl["offset"])
        # the most recent session's release delay beats the calibration's (it drifts between sessions)
        try:
            st = json.loads(STATE.read_text())
            if st.get("lag_s") is not None:
                self.lag = float(st["lag_s"])
            if st.get("lag_sd_s") is not None:
                self.lag_sd = float(st["lag_sd_s"])
        except (OSError, ValueError):
            pass

    def landing_plan(self, power, t_press):
        """(screen x, time) where/when a throw of `power` pressed at t_press should land.
        power "full" = let go so the bar stops right at the top (lands within full_landing[1] of that x)."""
        if power == "full":
            frac = self.full_landing[0]
            hold = max(0.03, self.start_delay + self.tau_top - self.lag)
        else:
            frac = float(np.polyval(self.fit, power))
            hold = 0.03 if power <= 0.0 else self.hold_for(power)
        return self.lane_l + frac * self.lane_w, t_press + hold + float(np.polyval(self.flight_fit, frac))

    @property
    def full_landing(self):
        """(mean landing fraction, half-spread in px) of full-power throws timed to the top of the bar
        ("peak" throws in the calibration). Before any were measured: the landing curve at 0.97."""
        if not hasattr(self, "_full"):
            self._full = (float(np.polyval(self.fit, 0.97)), 15.0)
            if CALIB.exists():
                rows = [r for r in json.loads(CALIB.read_text(encoding="utf-8")).get("throws", [])
                        if r.get("target") == "full" and r.get("full_mode") == "peak" and r.get("landed")
                        and (r.get("raw_fill") or 0) >= 0.5]
                if len(rows) >= 2:
                    fr = [r["land_frac"] for r in rows]
                    half = (max(fr) - min(fr)) / 2 * self.lane_w + 3.0
                    self._full = (float(np.mean(fr)), max(8.0, half))
        return self._full

    def observe(self, view, seconds=1.2):
        """Watch the new layout: fish + bomb motion, and the scenery's red pixels (for the bobber)."""
        motion = fm.Motion(self.lane_w)
        frames = []
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            self.check()
            t, img = view.grab()
            frames.append(img)
            creatures, bombs = view.objects(img)
            motion.observe(t, [(a, b) for a, b, _ in creatures], bombs)
        view.set_base(frames[:: max(1, len(frames) // 12)])
        motion.solve()
        return motion

    def safe(self, motion, x, t_land):
        return not any(a <= x <= b for a, b in motion.hazards_at(t_land, self.margin))

    def predict(self, power):
        return self.lane_l + float(np.polyval(self.fit, power)) * self.lane_w

    def hold_for(self, power):
        """Seconds from pressing to letting go for a throw of `power` (bar reading)."""
        return max(0.03, self.start_delay + bar_tau(self.bar_curve, power) - self.lag)

    # -- waiting for the game ------------------------------------------------
    READY_AFTER_RELEASE = 3.6  # s: the hook rests, is reeled in and the new layout appears ~3.5 s after release

    def wait_ready(self, view, timeout=12.0):
        """Wait for a fresh layout: empty bar, no bobber, minigame visible. False if the round ended."""
        last = getattr(self, "last_release", None)
        if last is not None:
            while time.perf_counter() < last + self.READY_AFTER_RELEASE:
                self.check()
                time.sleep(0.02)
        end = time.perf_counter() + timeout
        calm = 0
        while time.perf_counter() < end:
            self.check()
            _, img = view.grab()
            if not view.visible(img):
                return False
            if view.fill(img) == 0 and view.bobber(img) is None:
                calm += 1
                if calm >= 15:  # ~0.25 s of calm
                    return True
            else:
                calm = 0
            time.sleep(0.02)
        return False

    def wait_for_minigame(self):
        print("Round over (or the minigame closed). Reopen the fishing minigame - calibration continues.")
        while True:
            self.check()
            ui = detect_ui(timeout=5.0)
            if ui:
                print("   minigame found again")
                return ui
            print("   still waiting for the fishing minigame...")

    # -- one throw --------------------------------------------------------------
    def throw(self, view, target):
        """
        Hold, release at `target` fill ("tap" = at once, "full" = when full), follow the bobber.
        Returns a result dict.
        """
        mouse = self.mouse
        old = self.m.position
        self.m.position = tuple(self.ui["throw"])
        time.sleep(0.03)
        t_press = time.perf_counter()
        self.m.press(mouse.Button.left)
        released = False
        t_release = fill_at_release = None
        t_first_fill = t_full = None
        fills, track, misses = [], [], 0
        frame_dt = 1 / 60
        # when the bar started moving: a guess from the press, then from every frame of the rising bar
        # (each frame says "the curve shows f at tau(f)", so start = t - tau(f))
        t_start = t_press + self.start_delay
        starts = []
        last_zero = None
        tau_goal = (bar_tau(self.bar_curve, target) if isinstance(target, float)
                    else self.tau_top if target == "full" else None)
        lane = self.ui["lane"]
        low_y = lane["top"] - 3 * (lane["bottom"] - lane["top"])  # a landed bobber sits just above the lane
        try:
            while True:
                self.check()
                t, img = view.grab()
                f = view.fill(img)
                fills.append((t - t_press, f))
                if f > 0 and t_first_fill is None:
                    t_first_fill = t - t_press
                if f >= 0.995 and t_full is None:
                    t_full = t - t_press
                if len(fills) >= 2:
                    frame_dt = 0.8 * frame_dt + 0.2 * (fills[-1][0] - fills[-2][0])
                if not released:
                    if f <= 0:
                        last_zero = t
                    elif 0.015 < f < 0.9:
                        starts.append(t - bar_tau(self.bar_curve, f))
                        t_start = float(np.median(starts[-8:]))
                    elif last_zero is not None and not starts:
                        t_start = (last_zero + t) / 2  # just started, between the last empty and this frame
                    fire = None
                    if tau_goal is not None:
                        # the bar ends up where the curve is `lag` s after we let go: let go that much earlier
                        fire = t_start + tau_goal - self.lag
                    go = (target == "tap" or (fire is not None and time.perf_counter() >= fire)
                          or t - t_press > 3.0)
                    if not go and fire is not None and time.perf_counter() + frame_dt * 1.3 >= fire:
                        # due before the next frame: let go exactly then
                        while time.perf_counter() < fire:
                            pass
                        go = True
                    if go:
                        self.m.release(mouse.Button.left)
                        released, t_release, fill_at_release = True, time.perf_counter(), f
                        self.last_release = t_release
                        self.m.position = old
                    continue
                b = view.bobber(img)
                if b is not None:
                    track.append((t - t_release, b[0], b[1], img))
                    misses = 0
                elif track:
                    misses += 1
                    if misses >= 3:
                        break  # bobber reeled in / gone
                # landed = seen moving, then still for 4 frames, down at the lane (a game / capture hitch
                # can freeze the bobber mid-air for a few frames)
                if (len(track) >= 6 and track[-1][2] >= low_y
                        and all(abs(track[-1][1] - p[1]) < 1.0 and abs(track[-1][2] - p[2]) < 1.5
                                for p in track[-5:-1])):
                    break
                if t - t_release > 4.0:
                    break
        finally:
            if not released:
                self.m.release(mouse.Button.left)
                self.m.position = old
        # power = the level the bar holds after release (it stops rising shortly after you let go).
        # Not the max: when it tops out the bar briefly reads 100%, then drops back a little and
        # holds there for the rest of the throw.
        settled = [f for ts, f in fills if ts > (t_release - t_press) + 0.25]
        raw = float(np.median(settled[-15:])) if settled else fills[-1][1]
        peak = max(f for _, f in fills)
        if target == "full":
            t_full = next(ts for ts, f in fills if f >= raw - 0.005)  # first time it reached that level
        (self.dir / f"{len(self.rows) + 1:03d}_fill.json").write_text(json.dumps(
            {"target": target, "release_s": round(t_release - t_press, 4), "start_s": round(t_start - t_press, 4),
             "fill": [[round(ts, 4), round(f, 4)] for ts, f in fills]}))
        power = raw
        lag = None
        if t_first_fill is not None and 0.04 < raw < 0.9 and target != "full":
            # how far past the release moment the curve had to run to reach where the bar ended
            lag = bar_tau(self.bar_curve, raw) - (t_release - t_start)
        res = dict(target=target, hold_s=round(t_release - t_press, 3), fill_at_release=round(fill_at_release, 3),
                   release_lag_s=lag if lag is None else round(lag, 4),
                   full_mode="peak" if target == "full" else None,
                   start_s=round(t_start - t_press, 4), power_error=round(raw - target, 3) if isinstance(target, float) else None,
                   raw_fill=round(raw, 3), peak_fill=round(peak, 3), power=round(power, 3),
                   first_fill_s=t_first_fill and round(t_first_fill, 3),
                   full_s=t_full and round(t_full, 3) if target == "full" else None, launched=bool(track))
        if len(track) >= 6 and track[-1][2] >= low_y:
            moving = [p for p in track if not (abs(p[1] - track[-1][1]) < 1.0 and abs(p[2] - track[-1][2]) < 1.5)]
            land = moving[-1] if moving else track[0]
            idx = track.index(land) + 1 if moving else 0
            land = track[min(idx, len(track) - 1)]  # first frame at rest
            res.update(landed=True, land_x=round(land[1], 1), land_y=round(land[2], 1),
                       land_frac=round(self.frac(land[1]), 4),
                       flight_s=round(land[0], 3), launch_s=round(track[0][0], 3))
            self._save_landing(view, land, len(self.rows) + 1)
        else:
            res.update(landed=False, track_len=len(track),
                       last_seen=track and [round(track[-1][1]), round(track[-1][2]), round(track[-1][0], 2)])
            if track:
                self._save_landing(view, track[-1], len(self.rows) + 1, "_notlanded")
            else:
                from PIL import Image
                Image.fromarray(view.grab()[1]).save(self.dir / f"{len(self.rows) + 1:03d}_nobobber.png")
        return res

    def _save_landing(self, view, land, n, tag="_landing"):
        from PIL import Image, ImageDraw

        im = Image.fromarray(land[3])
        x, y = land[1] - view.cap["left"], land[2] - view.cap["top"]
        ImageDraw.Draw(im).ellipse([x - 8, y - 8, x + 8, y + 8], outline=(255, 0, 255), width=2)
        im.save(self.dir / f"{n:03d}{tag}.png")

    # -- the session --------------------------------------------------------------
    # Phase 1: powers (bar readings) - full x4 (how far / how repeatable the max is), tap x2 (min),
    # 0.3 / 0.6 / 0.85 x3 each (how repeatable the release is: short, middle, long), the rest spread
    # out for the landing curve, mixed so a drift over the session shows up.
    # Phase 2 ("x<frac>"): aim at spots on the lane with the fitted model - the real accuracy check.
    PLAN = ["full", "tap", 0.85, 0.3, 0.6, 0.1, 0.7, 0.45, 0.9, 0.2, "full", 0.8, 0.55, 0.35, 0.05,
            0.3, 0.6, 0.85, 0.75, 0.15, 0.65, "full", 0.5, 0.25, 0.4, 0.9, 0.3, 0.6, 0.85, "tap", "full"]
    VERIFY = ["x0.15", "x0.3", "x0.45", "x0.55", "x0.65", "x0.72", "x0.78", "x0.8"]

    def power_for_frac(self, frac):
        """Bar reading that lands at `frac` of the lane (inverse of the landing fit)."""
        ps = np.linspace(0.0, 0.92, 921)
        return float(ps[np.argmin(np.abs(np.polyval(self.fit, ps) - frac))])

    def resolve(self, target):
        """Planned target -> what throw() gets: "tap", "full" or a bar reading."""
        if isinstance(target, str) and target.startswith("x"):
            return round(self.power_for_frac(float(target[1:])), 4)
        return target

    def run(self):
        plan = list(self.PLAN) + list(self.VERIFY)
        skips = {}
        print(f"{len(plan)} throws planned: {plan}")
        with mss_instance() as sct:
            view = View(self.ui, sct)
            while plan:
                self.check()
                if not self.wait_ready(view):
                    self.ui = self.wait_for_minigame()
                    view = View(self.ui, sct)
                    continue
                # watch the layout ~1.2 s: the bombs swing, so check where they will be when the hook lands
                motion = self.observe(view)
                t_press = time.perf_counter() + 0.05
                pick = None
                for i, target in enumerate(plan):
                    p = self.resolve(target)
                    if self.safe(motion, *self.landing_plan(0.0 if p == "tap" else p, t_press)):
                        pick = i
                        break
                    skips[str(target)] = skips.get(str(target), 0) + 1
                if pick is None:
                    # nothing planned is safe on this layout: throw something safe so the layout changes
                    filler = next((float(p) for p in np.linspace(0, 0.9, 91)
                                   if self.safe(motion, *self.landing_plan(float(p), t_press))), None)
                    if filler is None:
                        print("   no safe landing spot on this layout - throw once yourself, then I continue")
                        self.wait_ready(view, timeout=60)
                        continue
                    plan.insert(0, round(filler, 3))
                    pick = 0
                bombs = motion.hazards_at(t_press, 0)
                target = plan.pop(pick)
                aim = float(target[1:]) if isinstance(target, str) and target.startswith("x") else None
                pred = self.landing_plan(self.resolve(target) if target != "tap" else 0.0, t_press)[0]
                res = self.throw(view, self.resolve(target))
                res["bombs"] = " ".join(f"{int(a)}-{int(b)}" for a, b in bombs)
                res["skipped_before"] = skips.get(str(target), 0)
                res["pred_x"] = round(pred, 1)
                if aim is not None:
                    res["aim_frac"] = aim
                    if res["landed"]:
                        res["miss_px"] = round(res["land_x"] - (self.lane_l + aim * self.lane_w), 1)
                self.rows.append(res)
                self._log(res)
                if not res["landed"] and target != "tap":
                    plan.append(target)  # didn't see a landing: try again later
                if aim is None:
                    self._refit()  # the check throws must not tune the model they are checking
                self.finish(verbose=False)  # keep results even if the run stops early
        self.finish()

    def _log(self, r):
        n = len(self.rows)
        tgt = f"aim {r['aim_frac'] * 100:.0f}% (power {r['target']})" if r.get("aim_frac") is not None else f"target={r['target']}"
        err = f" (off by {r['power_error']:+.3f})" if r.get("power_error") is not None else ""
        if r["landed"]:
            print(f"throw #{n} {tgt} hold={r['hold_s']:.3f}s power={r['power']:.3f}{err} "
                  f"-> landed x={r['land_x']:.0f} ({r['land_frac'] * 100:.1f}% of lane) flight={r['flight_s']:.2f}s"
                  + (f" | MISS {r['miss_px']:+.0f}px" if r.get("miss_px") is not None else "")
                  + (f" | bar full after {r['full_s']:.3f}s" if r.get("full_s") else ""))
        else:
            print(f"throw #{n} {tgt} hold={r['hold_s']:.3f}s power={r['power']:.3f}{err} -> "
                  + ("no throw happened" if not r["launched"] else "landing not seen"))
        path = self.dir / "throws.csv"
        keys = ["target", "aim_frac", "hold_s", "start_s", "fill_at_release", "raw_fill", "peak_fill", "power", "power_error",
                "release_lag_s", "first_fill_s", "full_s", "launched", "landed", "land_x", "land_y", "land_frac", "pred_x",
                "miss_px", "flight_s", "launch_s", "bombs", "skipped_before"]
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(r)

    def _refit(self):
        # the release delay, from the last throws (it is what sets how early to let go). It changes from
        # session to session (47 ms in calibration, 25-30 ms in some play sessions), so start learning on
        # the first throw: average with the known value (one vote) until there are 5 measurements, then
        # the median of the last 10 (robust to the odd 15-ms / 80-ms hiccup).
        lags = [r["release_lag_s"] for r in self.rows[-10:] if r.get("release_lag_s") is not None]
        if lags:
            lag = np.median(lags) if len(lags) >= 5 else np.mean(lags + [self.lag_prior])
            self.lag = float(min(0.09, max(0.0, lag)))
            more = [r["release_lag_s"] for r in self.rows[-20:] if r.get("release_lag_s") is not None]
            if len(more) >= 6:  # robust spread: 1.48 * median absolute deviation, kept 8-30 ms
                mad = 1.48 * float(np.median(np.abs(np.array(more) - np.median(more))))
                self.lag_sd = float(min(0.03, max(0.008, mad)))
            try:
                STATE.write_text(json.dumps({"lag_s": round(self.lag, 4), "lag_sd_s": round(self.lag_sd, 4), "lags": lags,
                                             "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}))
            except OSError:
                pass
        pts = [(r["power"], r["land_frac"]) for r in self.rows if r["landed"] and r["target"] != "full"]
        if len(pts) >= 6:
            p, l = np.array(pts).T
            if np.ptp(p) > 0.4:
                self.fit = tuple(np.polyfit(p, l, 2))

    def _fit_bar_curve(self):
        """Refit the held-bar curve from this run's fill traces. Start = between the last empty frame
        and the first frame with any fill (independent of the old curve)."""
        pts, starts = [], []
        for fn in sorted(self.dir.glob("*_fill.json")):
            d = json.loads(fn.read_text())
            tr = np.array(d["fill"])
            if len(tr) < 3:
                continue
            nz = np.where(tr[:, 1] > 0)[0]
            if not len(nz) or nz[0] == 0:
                continue
            t0 = (tr[nz[0] - 1, 0] + tr[nz[0], 0]) / 2
            starts.append(t0)
            for t, f in tr[(tr[:, 0] <= d["release_s"]) & (tr[:, 1] > 0) & (tr[:, 1] < 0.9)]:
                pts.append((t - t0, f))
        if len(pts) < 60:
            return None, None, None
        x, y = np.array(pts).T
        c = np.polyfit(x, y, 3)
        return c, float(np.std(y - np.polyval(c, x))), float(np.median(starts))

    @staticmethod
    def _valid(r):
        """A "full" throw whose bar never filled = the game missed the click (the landing seen is
        the previous bobber) - useless for every fit."""
        return not (r["target"] == "full" and (r.get("raw_fill") or 0) < 0.5)

    def finish(self, verbose=True):
        bad = [r for r in self.rows if not self._valid(r)]
        all_rows, self.rows = self.rows, [r for r in self.rows if self._valid(r)]
        try:
            self._finish(verbose, all_rows, len(bad))
        finally:
            self.rows = all_rows

    def _finish(self, verbose, all_rows, n_bad):
        rows = [r for r in self.rows if r["landed"]]
        out = {"version": 2, "ignored_bad_throws": n_bad, "measured": datetime.now().strftime("%Y-%m-%d %H:%M"),
               "power_unit": "raw bar reading after release (0 = empty, ~0.92-0.96 = a full bar)",
               "ui": self.ui, "lane_px": [self.lane_l, self.lane_l + self.lane_w], "log": str(self.dir)}
        fit_rows = [r for r in rows if r["target"] != "full"]
        if len(fit_rows) < 6:
            if verbose:
                print("Not enough landed throws to fit anything.")
            return
        # drop throws far off the curve (e.g. a "landing" caught mid-air during a hitch)
        dropped = []
        pp = np.array([r["power"] for r in fit_rows])
        ll = np.array([r["land_frac"] for r in fit_rows])
        for _ in range(3):
            keep = np.array([r not in dropped for r in fit_rows])
            c = np.polyfit(pp[keep], ll[keep], 2)
            res = np.abs(np.polyval(c, pp) - ll)
            worst = int(np.argmax(np.where(keep, res, -1)))
            if res[worst] <= 0.05:
                break
            dropped.append(fit_rows[worst])
        fit_rows = [r for r in fit_rows if r not in dropped]
        out["throws_used"] = len(fit_rows)
        out["dropped_as_outliers"] = [{k: r.get(k) for k in ("target", "power", "land_frac", "flight_s")} for r in dropped]
        p = np.array([r["power"] for r in fit_rows])
        l = np.array([r["land_frac"] for r in fit_rows])
        quad = np.polyfit(p, l, 2)
        e_quad = np.abs(np.polyval(quad, p) - l)
        out["power_range_measured"] = [round(float(p.min()), 3), round(float(p.max()), 3)]
        out["landing_from_power"] = {
            "formula": "landing = a*power^2 + b*power + c  (power = raw bar reading, landing 0..1 of the lane)",
            "quadratic": {"a": round(float(quad[0]), 4), "b": round(float(quad[1]), 4), "c": round(float(quad[2]), 4),
                          "typical_error": round(float(np.median(e_quad)), 4), "max_error": round(float(e_quad.max()), 4),
                          "typical_error_px": round(float(np.median(e_quad)) * self.lane_w, 1),
                          "max_error_px": round(float(e_quad.max()) * self.lane_w, 1)},
        }
        la = np.array([r["land_frac"] for r in rows if r not in dropped])
        ft = np.array([r["flight_s"] for r in rows if r not in dropped])
        fl = np.polyfit(la, ft, 1)
        out["flight_time"] = {"formula": "seconds from release to landing = slope * landing + offset",
                              "slope": round(float(fl[0]), 4), "offset": round(float(fl[1]), 4),
                              "max_error_s": round(float(np.abs(np.polyval(fl, la) - ft).max()), 3)}
        curve, curve_sd, start = self._fit_bar_curve()
        out["bar_curve"] = [round(float(v), 4) for v in (curve if curve is not None else self.bar_curve)]
        out["bar_curve_note"] = "fill while held = polyval(bar_curve, seconds since the bar started moving)"
        if curve_sd is not None:
            out["bar_curve_error_sd"] = round(curve_sd, 4)
        out["start_delay_s"] = round(start, 4) if start is not None else self.start_delay
        lags = [r["release_lag_s"] for r in self.rows if r.get("release_lag_s") is not None]
        out["lag_s"] = round(float(np.median(lags)), 4) if lags else self.lag
        if lags:
            out["lag_spread_s"] = [round(float(np.percentile(lags, 10)), 4), round(float(np.percentile(lags, 90)), 4)]
        # how well the release hit the asked-for power
        ctl = [r for r in self.rows if r.get("power_error") is not None and 0.04 < r["target"] < 0.92]
        if ctl:
            e = np.array([r["power_error"] for r in ctl])
            out["release_accuracy"] = {"mean_error": round(float(e.mean()), 4), "sd": round(float(e.std()), 4),
                                       "worst": round(float(np.abs(e).max()), 4), "throws": len(e)}
            by = {}
            for r in ctl:
                if r.get("aim_frac") is None:
                    by.setdefault(r["target"], []).append(r["power"])
            out["release_accuracy"]["repeats"] = {str(k): v for k, v in sorted(by.items()) if len(v) >= 2}
        fulls = [r for r in self.rows if r["target"] == "full"]
        if any(r.get("full_mode") == "peak" for r in fulls):  # timed to the top: the old style no longer applies
            fulls = [r for r in fulls if r.get("full_mode") == "peak"]
        out["full"] = {"bar_levels": [r["raw_fill"] for r in fulls],
                       "landings": [r.get("land_frac") for r in fulls if r["landed"]],
                       "hold_s": [r["hold_s"] for r in fulls]}
        if fulls:
            out["max_aim_power"] = round(min(0.93, min(r["raw_fill"] for r in fulls) - 0.02), 3)  # above ~0.93 the bar is too fast to aim (one 0.96 got 0.884); use "full"
        taps = [r for r in self.rows if r["target"] == "tap"]
        out["min_force"] = [{k: r.get(k) for k in ("hold_s", "power", "landed", "land_frac", "flight_s")} for r in taps]
        ver = [r for r in self.rows if r.get("aim_frac") is not None and r.get("miss_px") is not None]
        if ver:
            m = np.array([r["miss_px"] for r in ver])
            out["aim_check"] = {"misses_px": [float(v) for v in m], "median_abs_px": round(float(np.median(np.abs(m))), 1),
                                "worst_px": round(float(np.abs(m).max()), 1)}
        out["throws"] = all_rows
        if CALIB.exists():
            old = json.loads(CALIB.read_text(encoding="utf-8"))
            if old.get("log") != out["log"]:  # back up the previous run's file, not this run's partial saves
                stamp = old.get("measured", "old").replace(":", "").replace(" ", "_")
                backup = CALIB.with_name(f"fish_calibration_{stamp}.json")
                if not backup.exists():
                    shutil.copy(CALIB, backup)
                    print(f"previous calibration kept as {backup.name}")
        CALIB.write_text(json.dumps(out, indent=2), encoding="utf-8")
        if not verbose:
            return
        q = out["landing_from_power"]["quadratic"]
        print("\nRESULTS")
        print(f"  landing = {q['a']:.3f}*p^2 + {q['b']:.3f}*p + {q['c']:.3f}   (typical error {q['typical_error_px']:.1f}px, "
              f"max {q['max_error_px']:.1f}px; {len(dropped)} dropped)")
        print(f"  release delay {out['lag_s'] * 1000:.0f} ms"
              + (f" (10-90%: {out['lag_spread_s'][0] * 1000:.0f}-{out['lag_spread_s'][1] * 1000:.0f} ms)" if lags else ""))
        if ctl:
            ra = out["release_accuracy"]
            print(f"  power off target by {ra['mean_error']:+.3f} on average, spread {ra['sd']:.3f}, worst {ra['worst']:.3f}")
            for k, v in ra["repeats"].items():
                print(f"    target {k}: got {', '.join(f'{x:.3f}' for x in v)}")
        if fulls:
            print(f"  full bar: levels {out['full']['bar_levels']}, landings {out['full']['landings']}"
                  f" -> aim at most power {out['max_aim_power']}")
        if ver:
            print(f"  AIM CHECK: misses {', '.join(f'{v:+.0f}' for v in out['aim_check']['misses_px'])} px "
                  f"(median {out['aim_check']['median_abs_px']:.0f}px, worst {out['aim_check']['worst_px']:.0f}px)")
        print(f"  saved to {CALIB.name}, throws + landing pictures in {self.dir}")


class Fisher(Calibrator):
    """
    Plays the minigame. On each new layout it first watches one whole movement cycle (~5.5 s, plus a
    bit to measure the cycle exactly) and records where every fish and bomb is at every moment: the
    map (fish_motion.CycleMap). Everything repeats each cycle, so the map says where things will be
    at any later moment. It then picks the earliest press time + power that puts the hook on a fish
    when it lands - a hook on a fish is safe even on a bomb, so it only has to make sure that every
    spot within its measured aim error is on the fish or clear of bombs. No fish possible in a whole
    cycle: a safe throw to get a new layout ("Safe throws" on), or it waits for you.
    Learns the release overshoot and its own aim error from its throws as it goes.
    """

    LOG_PREFIX = "fishplay"
    allow_filler = True  # "safe throws": throw somewhere safe when no fish can be hit this cycle
    BOBBER_HALF = 8.0  # px

    def map_cycle(self, view):
        """Watch one whole movement cycle (+0.7 s to measure its exact length) and record every
        fish and bomb position. That recording is the map used for all predictions."""
        cm = fm.CycleMap()
        frames = []
        end = time.perf_counter() + fm.PERIOD_S + 0.7
        while time.perf_counter() < end:
            self.check()
            t, img = view.grab()
            if not view.visible(img):
                return None
            cm.add(t, *view.objects(img))
            frames.append(img)
        view.set_base(frames[:: max(1, len(frames) // 40)])
        period, diff = cm.fit_period(self.lane_l, self.lane_l + self.lane_w)
        cm.build()
        kinds = {k: max(sum(1 for c in f[1] if c[2] == k) for f in cm.frames) for k in fd.CREATURES}
        n_bomb_px = max(sum(b - a for a, b in f[2]) for f in cm.frames)
        seen = ", ".join(f"{n} {k}" for k, n in kinds.items() if n) or "no creatures"
        print(f"   mapped {cm.span:.1f}s: cycle {period:.2f}s (repeat mismatch {0 if diff is None else diff * 100:.1f}%),"
              f" {seen}, bombs cover up to {n_bomb_px / self.lane_w * 100:.0f}% of the lane")
        return cm

    # Whale rule (2026-11-23): catching a whale "resets" the run (fish -> snake -> squid -> whale). Catch it
    # WHALES_BEFORE_MEGALODON times; after that avoid it (never land on it) and keep catching the others
    # until the megalodon appears.
    WHALES_BEFORE_MEGALODON = 2
    whales_caught = 0
    stop_on_third_whale = True  # --no-whale: never catch / land on a whale instead (and don't stop)
    _remaps = 0
    plan_lead = 0.3  # s from starting to plan to the earliest press (planning + the map check take this long)

    @property
    def avoid_whale(self):
        return self.whales_caught >= self.WHALES_BEFORE_MEGALODON

    GOOD_CHANCE = 0.30  # take the highest-priority creature whose best shot has at least this chance
    MIN_CHANCE = 0.12   # below this no creature is worth a throw (a filler throw instead)

    def plan_best(self, cm, now):
        """Highest-priority creature (whale > squid > snake > fish) whose best shot this cycle has a
        good chance; if none does, the best chance of any. Returns (shot, kind, filler)."""
        filler, fallback = None, None
        for kind in fd.PRIORITY:
            if kind not in fd.CREATURES:
                continue
            if kind == "whale" and self.avoid_whale:
                if any(k == "whale" for _, cs, _ in cm.frames for _, _, k in cs):
                    if self.stop_on_third_whale:
                        # the third whale: stop here - restarted from the chat with --no-whale
                        print(f"THIRD WHALE: {self.whales_caught} whales caught this round - stopping the bot. "
                              "Restart it when you're ready.")
                        raise Stop
                    print("   whale seen - not catching it (no-whale mode), keeping clear of it")
                continue
            best, f = self.plan_cycle(cm, now, kind)
            filler = filler or f
            if best and best[5] >= self.GOOD_CHANCE:
                return best, kind, filler
            if best and (fallback is None or best[5] > fallback[0][5]):
                fallback = (best, kind)
            if best:
                print(f"   {kind}: best shot only {best[5] * 100:.0f}% likely to hit")
            else:
                self._why_not(cm, kind)
        if fallback and fallback[0][5] >= self.MIN_CHANCE:
            return fallback[0], fallback[1], filler
        return None, None, filler

    def spread_px(self, p):
        """1-sigma landing spread (px) of a throw of power p: the release delay's jitter times how
        fast the bar moves there times how far a bit more power carries. Long throws spread most."""
        if p == "full":
            return max(6.0, self.full_landing[1] * 0.6)
        if p <= 0.02:
            return 3.0
        a, b, _ = self.fit
        slope = 2 * a * p + b  # lane fraction per unit of power
        rate = float(np.polyval(np.polyder(self.bar_curve), bar_tau(self.bar_curve, p)))  # power per s
        return max(3.0, self.lane_w * slope * rate * self.lag_sd)

    def _why_not(self, cm, kind):
        """Log why a creature on screen was passed over (so a skipped squid can be explained later)."""
        xs = [(a + b) / 2 for _, fish, _ in cm.frames for a, b, k in fish if k == kind]
        if not xs:
            return
        reach = self.lane_l + float(np.polyval(self.fit, self.max_power)) * self.lane_w
        full_x = self.lane_l + self.full_landing[0] * self.lane_w
        lo, hi = min(xs), max(xs)
        if lo > max(reach, full_x + self.full_landing[1]):
            why = f"out of reach (it stays at x {lo:.0f}-{hi:.0f}; aimed throws reach x {reach:.0f}, full bar lands ~{full_x:.0f})"
        else:
            why = f"no safe shot this cycle (it moves x {lo:.0f}-{hi:.0f}; aim error {self.aim_error():.0f}px, bombs / timing)"
        print(f"   {kind} seen but skipped: {why}")

    def plan_cycle(self, cm, now, kind="fish"):
        """
        Over the next whole cycle, find the press time + power with the best chance of putting the
        hook on a creature of `kind` - not just the earliest: a long throw at a small squid spreads
        +-19 px, the same squid a bit closer later in the cycle may be a far surer shot. Safe = every
        spot within 2 sigma is on a creature or clear of bombs (a hook on any creature counts as a
        catch even on top of a bomb). Slightly prefers earlier shots when chances are equal.
        Returns (t_press, power, target_x, x_land, err, chance) or None; and a safe filler (t_press, power).
        """
        from math import erf, sqrt

        def cdf(z):
            return 0.5 * (1 + erf(z / sqrt(2)))

        filler = None
        best, best_score = None, -1.0
        powers = [float(v) for v in np.linspace(0.0, self.max_power, 96)] + ["full"]
        plans = [(p, *self.landing_plan(p, 0.0), self.spread_px(p)) for p in powers]  # x, flight time
        for t_press in np.arange(now, now + cm.period, 0.05):
            for p, x, dt, sig in plans:
                fish, bombs = cm.at(t_press + dt)
                # don't land on the whale either - not even on a creature in front of it (2026-11-23: a
                # squid overlapping the whale was "safe", the hook took the whale/megalodon instead)
                no_go = ([(a - self.BOBBER_HALF, b + self.BOBBER_HALF) for a, b, k in fish if k == "whale"]
                         if self.avoid_whale else [])
                if no_go:
                    fish = [c for c in fish if c[2] != "whale"]
                    if any(a - self.margin <= x <= b + self.margin for a, b in no_go):
                        continue
                bombs = [(a - self.BOBBER_HALF, b + self.BOBBER_HALF) for a, b in bombs]
                if filler is None and not any(a - self.margin <= x <= b + self.margin for a, b in bombs):
                    filler = (float(t_press), p)
                for a, b, k in fish:
                    if k != kind:
                        continue
                    lo, hi = a + 2, b - 2
                    if hi <= lo or x < lo - 2.5 * sig or x > hi + 2.5 * sig:
                        continue
                    chance = cdf((hi - x) / sig) - cdf((lo - x) / sig)
                    score = chance - 0.03 * (t_press - now) / cm.period
                    if score <= best_score:
                        continue
                    # every spot within 2 sigma must be clear of bombs - even where a creature covers the
                    # bomb: twice (2026-11-23) a fish next to a bomb had moved ~100 px by the time the
                    # hook landed, the hook took the bomb and the round ended
                    ee = max(6.0, 2 * sig)
                    spots = np.linspace(x - ee, x + ee, 25)
                    clear = np.ones(25, bool)
                    for ba, bb in bombs:
                        clear &= ~((spots >= ba) & (spots <= bb))
                    if np.all(clear):
                        best, best_score = (float(t_press), p, (a + b) / 2, x, abs(x - (a + b) / 2), chance), score
        return best, filler

    BOMB_SLACK = 12.0  # px a bomb may end up beyond its prediction (worst seen on recordings: 11)

    def aim_error(self):
        """How far (px) a fish throw may land from where we aim: measured, cautious until known."""
        miss = [abs(r["miss_px"]) for r in self.rows[-30:] if r.get("miss_px") is not None]
        if len(miss) < 5:
            return 15.0
        return float(min(30.0, max(6.0, np.percentile(miss, 90))))

    def plan(self, motion, t_press):
        """Best (power, fish_x_at_landing, x_land, t_land, err) or None; plus a safe filler power."""
        best, filler, filler_gap = None, None, -1.0
        e = self.aim_error()
        for p in np.linspace(0.0, self.max_power, 191):
            x, t_land = self.landing_plan(float(p), t_press)
            # filler throws (no fish): stay well clear of bombs
            hz = motion.hazards_at(t_land, self.margin)
            if not any(a <= x <= b for a, b in hz):
                gap = min((min(abs(x - a), abs(x - b)) for a, b in hz), default=1e9)
                if gap > filler_gap:
                    filler, filler_gap = float(p), gap
            # fish throws: a hook on a fish is safe even on top of a bomb, so the only risk is landing
            # BESIDE the fish. Every spot within our aim error must be on the fish or clear of bombs.
            bombs = motion.hazards_at(t_land, self.BOMB_SLACK)
            for fx, half, ok in motion.fish_at(t_land):
                err = abs(x - fx)
                if not ok or err > max(4.0, half * 0.6) or (best is not None and err >= best[4]):
                    continue
                spots = np.linspace(x - e, x + e, 25)
                on_fish = np.abs(spots - fx) <= half - 2
                clear = ~np.any([(spots >= a) & (spots <= b) for a, b in bombs] or [np.zeros(25, bool)], axis=0)
                if np.all(on_fish | clear):
                    best = (float(p), fx, x, t_land, err)
        return best, filler

    def caught(self, view, fish_x, kind="fish", seconds=0.6):
        """After landing: did the creature we aimed at disappear (= caught)?"""
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            _, img = view.grab()
            creatures, _ = view.objects(img)
            if not any(k == kind and abs((a + b) / 2 - fish_x) < 30 for a, b, k in creatures):
                return True
        return False

    def run(self):
        n_fish = n_throws = 0
        print("FISHING - F8 pause / resume, Esc stop")
        with mss_instance() as sct:
            view = View(self.ui, sct)
            while True:
                self.check()
                if not self.wait_ready(view):
                    # one round per start: stop when it ends (press Start again for the next one)
                    print(f"round over - {n_fish} fish from {n_throws} throws. Stopping (one round per start).")
                    raise Stop
                cm = self.map_cycle(view)
                if cm is None:
                    continue
                # plan from a moment far enough ahead that planning + the map check are done by then
                t0 = time.perf_counter()
                best, kind, filler = self.plan_best(cm, t0 + self.plan_lead)
                self.plan_lead = min(1.5, max(0.15, 1.5 * (time.perf_counter() - t0) + 0.05))
                # the map must still match the screen (a layout that wasn't fully there yet when mapping
                # started gave a fish 80 px off on 2026-11-23 and the hook landed beside a bomb)
                bad = self._map_mismatch(view, cm)
                if bad and self._remaps < 2:  # twice in a row: probably detection flicker - go ahead
                    print(f"   the screen doesn't match the map ({bad}) - mapping again")
                    self._remaps += 1
                    self.last_release = None
                    continue
                self._remaps = 0
                if best is None and (filler is None or not self.allow_filler):
                    why = "no safe spot at all" if filler is None else "no fish can be hit safely this cycle"
                    print(f"   {why} - throw once yourself (or tick 'Safe throws'), I'll continue after")
                    self.last_release = None
                    while self.wait_ready(view, timeout=1.0) and not self._layout_changed(view, cm):
                        pass
                    continue
                t_press, power = (best[0], best[1]) if best else filler
                wait = t_press - 0.03 - time.perf_counter()  # throw() moves the mouse, then presses
                if best:
                    pw = "FULL" if power == "full" else f"{power:.3f}"
                    print(f"   {kind} shot in {max(0.0, wait):.1f}s: power {pw} -> x {best[3]:.0f}, {kind} there {best[2]:.0f} ({best[5] * 100:.0f}% chance)")
                while time.perf_counter() < t_press - 0.03:
                    self.check()
                    time.sleep(0.005)
                res = self.throw(view, power if power == "full" else round(power, 4))
                n_throws += 1
                res.update(planned=power if power == "full" else round(power, 4), aim=kind if best else "filler",
                           fish_x=best and round(best[2], 1), pred_x=round(best[3] if best else self.landing_plan(power, t_press)[0], 1))
                if best and res["landed"]:
                    res["miss_px"] = round(res["land_x"] - best[2], 1)
                    res["caught"] = self.caught(view, best[2], kind)
                    n_fish += bool(res["caught"])
                    if kind == "whale" and res["caught"]:
                        self.whales_caught += 1
                        print(f"   WHALE #{self.whales_caught} caught this round"
                              + (" - from now on the whale is avoided until the megalodon shows up"
                                 if self.whales_caught >= self.WHALES_BEFORE_MEGALODON else ""))
                self.rows.append(res)
                self._play_log(res, n_fish, n_throws)
                self._refit()

    def _map_mismatch(self, view, cm):
        """Why the creatures on screen now don't match where the map puts them ('' if they do)."""
        t, img = view.grab()
        live, _ = view.objects(img)
        pred, _ = cm.at(t)
        for a, b, k in pred:
            if not any(k == lk and abs((a + b) / 2 - (la + lb) / 2) <= 20 for la, lb, lk in live):
                return f"no {k} at x {(a + b) / 2:.0f}"
        for la, lb, lk in live:
            if not any(k == lk and abs((a + b) / 2 - (la + lb) / 2) <= 20 for a, b, k in pred):
                return f"unexpected {lk} at x {(la + lb) / 2:.0f}"
        return ""

    def _layout_changed(self, view, cm):
        """True once the fish/bombs on screen no longer match the mapped cycle (someone threw)."""
        t, img = view.grab()
        fish, bombs = view.objects(img)
        pf, pb = cm.at(t, spread=0.06)
        occ = lambda bl: {int(x) // 6 for a, b, *_ in bl for x in range(int(a), int(b))}
        now, then = occ(fish) | occ(bombs), occ(pf) | occ(pb)
        return len(now ^ then) > 0.3 * max(1, len(now | then))

    def finish(self, verbose=True):
        """Playing never overwrites the calibration - just sum up."""
        aimed = [r for r in self.rows if r.get("aim") not in (None, "filler") and r.get("landed")]
        caught = sum(bool(r.get("caught")) for r in aimed)
        miss = [abs(r["miss_px"]) for r in aimed if r.get("miss_px") is not None]
        print(f"{caught} fish caught from {len(aimed)} aimed throws ({len(self.rows)} throws in all)"
              + (f", median landing {np.median(miss):.0f}px from the fish" if miss else "")
              + f". Log: {self.dir}")

    def _play_log(self, r, n_fish, n_throws):
        n = len(self.rows)
        if r["aim"] != "filler" and r["landed"] and r.get("miss_px") is not None:
            print(f"#{n} {r['aim']} at {r['fish_x']:.0f} -> power {r['power']:.3f} (planned {r['planned'] if r['planned'] == 'full' else format(r['planned'], '.3f')}) landed {r['land_x']:.0f}"
                  f" ({r['miss_px']:+.0f}px) {'CAUGHT' if r['caught'] else 'missed'}   | {n_fish}/{n_throws} fish")
        elif r["landed"]:
            print(f"#{n} no reachable creature - safe throw to {r['land_x']:.0f}   | {n_fish}/{n_throws} fish")
        else:
            print(f"#{n} landing not seen   | {n_fish}/{n_throws} fish")
        path = self.dir / "throws.csv"
        keys = ["aim", "planned", "power", "hold_s", "fill_at_release", "fish_x", "pred_x", "land_x", "miss_px",
                "caught", "flight_s", "landed", "track_len", "last_seen", "release_lag_s"]
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(r)


def rebuild_from_log(folder):
    """Fit fish_calibration.json from a previous run's throws.csv (e.g. one that ended early)."""
    def num(v):
        if v in ("", "None"):
            return None
        if v in ("True", "False"):
            return v == "True"
        try:
            return float(v)
        except ValueError:
            return v

    rows = [{k: num(v) for k, v in r.items()} for r in csv.DictReader(open(folder / "throws.csv", encoding="utf-8"))]
    for r in rows:
        r["skipped_before"] = int(r.get("skipped_before") or 0)
    cal = Calibrator.__new__(Calibrator)  # no mouse / keyboard needed just to fit
    ui = json.loads(CONFIG.read_text()) if CONFIG.exists() else {"lane": {"left": 0, "right": 1}}
    cal.ui, cal.rows, cal.dir = ui, rows, folder
    cal.lane_l, cal.lane_w = ui["lane"]["left"], ui["lane"]["right"] - ui["lane"]["left"]
    cal.bar_curve, cal.lag, cal.start_delay, cal.max_power = BAR_CURVE, 0.045, 0.168, 0.89
    print(f"{len(rows)} throws from {folder}")
    cal.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calibrate", action="store_true", help="find the UI, then run the test throws")
    p.add_argument("--play", action="store_true", help="fish: aim at where the fish will be, avoid bombs")
    p.add_argument("--no-whale", action="store_true",
                   help="play: never catch (or land on) a whale - only squid, snakes and fish")
    p.add_argument("--no-safe-throws", action="store_true",
                   help="never throw just to change the layout; wait for you instead")
    p.add_argument("--detect-only", action="store_true", help="just find the UI and save fish_config.json")
    p.add_argument("--from-log", metavar="DIR", help="rebuild fish_calibration.json from a logs/fish_* folder")
    p.add_argument("--full-check", type=int, metavar="N",
                   help="N full-power throws (timed to the top of the bar) mixed with 0.93 / 0.96 throws, "
                        "to measure the top end; doesn't change fish_calibration.json")
    a = p.parse_args()
    if a.full_check:
        a.calibrate = True
    if a.from_log:
        rebuild_from_log(Path(a.from_log))
        return
    if not (a.calibrate or a.detect_only or a.play):
        p.print_help()
        return
    print("Looking for the fishing minigame on screen...")
    ui = detect_ui()
    if ui is None:
        print("   not found - open the fishing minigame and try again")
        sys.exit(1)
    print(f"   lane x {ui['lane']['left']}-{ui['lane']['right']} (y {ui['lane']['top']}-{ui['lane']['bottom']}), "
          f"power bar {ui['bar']}, throw spot {tuple(ui['throw'])}")
    if CONFIG.exists():
        old = json.loads(CONFIG.read_text())
        if "lane" not in old:  # the old hand-picked format - keep it
            backup = CONFIG.with_name("fish_config_2026-11-20.json")
            if not backup.exists():
                shutil.copy(CONFIG, backup)
    CONFIG.write_text(json.dumps(ui, indent=2))
    if a.detect_only:
        return
    print(("Fishing" if a.play else "Calibrating") + " - don't touch the mouse. F8 pause, Esc stop.")
    cal = Fisher(ui) if a.play else Calibrator(ui)
    if a.play:
        cal.allow_filler = not a.no_safe_throws
        if a.no_whale:
            cal.whales_caught = cal.WHALES_BEFORE_MEGALODON  # = whale avoided from the start
            cal.stop_on_third_whale = False
            print("no-whale mode: aiming at the megalodon, squid, snakes and fish; never landing on a whale")
    if a.full_check:
        cal.PLAN = [x for i in range(a.full_check) for x in ("full", (0.93, 0.96)[i % 2])][:-1]
        cal.VERIFY = []
        cal.finish = lambda verbose=True: None  # a check only - keep the calibration as it is
    try:
        cal.run()
    except Stop:
        print("stopped - results so far:")
        cal.finish()
    if a.full_check:
        ok = [r for r in cal.rows if (r.get("raw_fill") or 0) >= 0.5]
        print(f"\nFULL CHECK (full = let go to stop at the top): {len(ok)} good of {len(cal.rows)}")
        for r in cal.rows:
            print(f"  {str(r['target']):5} hold {r['hold_s']:.3f}s  bar {r['raw_fill']:.3f}  peak {r['peak_fill']:.3f}  "
                  + (f"landed {r['land_frac'] * 100:.1f}% (x {r['land_x']:.0f})" if r.get("landed") else "no landing"))


if __name__ == "__main__":
    main()
