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
                     for a, b in fd.lane_objects(img, self.lane, mask, 8, 3)]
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
        # where a power lands (landing = polyval(fit, power)) - starts from the 2026-11-21 throws,
        # refined after every throw
        self.fit = (0.2809, 0.4440, 0.0831)
        # the bar keeps filling briefly after release: power = k * fill_at_release + c
        self.release_fit = (1.0425, 0.049)
        self.fill_max = None  # what the fill reader shows for a full bar (set by the "full" throw)
        # the bar keeps rising this long after letting go (measured on every throw; 12 ms on 2026-11-21)
        self.release_lag = 0.012
        self.hold_fit = (0.2, 0.55, 0.3)  # hold seconds = polyval(hold_fit, power), rough until loaded
        self.flight_fit = (0.648, 0.634)  # flight seconds = polyval(flight_fit, landing fraction)
        self.margin = 0.065 * self.lane_w  # bomb safety margin: bobber half-width + aim + prediction error
        self.load_calibration()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = HERE / "logs" / f"{self.LOG_PREFIX}_{stamp}"
        self.dir.mkdir(parents=True, exist_ok=True)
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
        if q:
            self.fit = (q["a"], q["b"], q["c"])
        if c.get("release_fit"):
            self.release_fit = tuple(c["release_fit"])
        if c.get("fill_max"):
            self.fill_max = c["fill_max"]
        if c.get("release_lag_s") is not None:
            self.release_lag = c["release_lag_s"]
        h = c.get("hold_from_power")
        if h:
            self.hold_fit = (h["a"], h["b"], h["c"])
        fl = c.get("flight_time")
        if fl:
            self.flight_fit = (fl["slope"], fl["offset"])

    def landing_plan(self, power, t_press):
        """(screen x, time) where/when a throw of `power` pressed at t_press should land.
        power "full" = hold until the bar tops out (lands within full_spread of that x)."""
        if power == "full":
            frac, hold = self.full_landing[0], self.full_landing[2]
        else:
            frac = float(np.polyval(self.fit, power))
            hold = 0.03 if power <= 0.0 else float(np.polyval(self.hold_fit, power))
        return self.lane_l + frac * self.lane_w, t_press + hold + float(np.polyval(self.flight_fit, frac))

    @property
    def full_landing(self):
        """(mean landing fraction, half-spread in px, hold s) of full-power throws, from the calibration.
        The full bar settles at a slightly different level each time, so it lands less precisely."""
        if not hasattr(self, "_full"):
            self._full = (0.874, 12.0, 0.95)  # 2026-11-21: landed at 85.3% and 89.5% of the lane
            if CALIB.exists():
                rows = [r for r in json.loads(CALIB.read_text(encoding="utf-8")).get("throws", [])
                        if r.get("target") == "full" and r.get("landed")]
                if rows:
                    fr = [r["land_frac"] for r in rows]
                    half = (max(fr) - min(fr)) / 2 * self.lane_w + 3.0
                    self._full = (float(np.mean(fr)), max(8.0, half), float(np.mean([r["hold_s"] for r in rows])))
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

    def release_at(self, power):
        """Bar fill (0..1 of full) to let go at, so the bar ends up at `power` after the overshoot."""
        k, c = self.release_fit
        return (power - c) / k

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
        level_at_release = rate_at_release = None
        t_first_fill = t_full = None
        fills, track, misses = [], [], 0
        frame_dt = 1 / 60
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
                    # "full": the bar has stopped rising while still held
                    plateau = (len(fills) >= 6 and f > 0.5 and f <= fills[-6][1] + 0.002)
                    rate = 0.0
                    if len(fills) >= 3:
                        (t0, f0), (t1, f1) = fills[-3], fills[-1]
                        rate = max(0.0, (f1 - f0) / max(1e-3, t1 - t0))
                    thr = None
                    if isinstance(target, float):
                        # the bar keeps rising for ~release_lag s after letting go: let go that much earlier
                        thr = target * (self.fill_max or 1.0) - rate * self.release_lag
                    go = (target == "tap" or (target == "full" and (f >= 0.995 or plateau))
                          or (thr is not None and f > 0 and f >= thr) or t - t_press > 3.0)
                    if not go and thr is not None and rate > 0 and f > 0 and (thr - f) / rate <= frame_dt * 1.2:
                        # it reaches the release level before the next frame: let go exactly then
                        fire = t + (thr - f) / rate
                        while time.perf_counter() < fire:
                            pass
                        go = True
                    if go:
                        self.m.release(mouse.Button.left)
                        released, t_release, fill_at_release = True, time.perf_counter(), f
                        # where the bar was at the moment of release (extrapolated from the last frame)
                        level_at_release = f + rate * max(0.0, t_release - t)
                        rate_at_release = rate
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
            self.fill_max = max(self.fill_max or 0.0, raw)
            t_full = next(ts for ts, f in fills if f >= raw - 0.005)  # first time it reached that level
        (self.dir / f"{len(self.rows) + 1:03d}_fill.json").write_text(json.dumps(
            {"target": target, "release_s": round(t_release - t_press, 4),
             "fill": [[round(ts, 4), round(f, 4)] for ts, f in fills]}))
        power = min(1.0, raw / (self.fill_max or 1.0))
        lag = None
        if isinstance(target, float) and rate_at_release and rate_at_release > 0.2 and 0 < raw < 0.99 * (self.fill_max or 1):
            lag = (raw - level_at_release) / rate_at_release  # how long the bar kept rising after release
        res = dict(target=target, hold_s=round(t_release - t_press, 3), fill_at_release=round(fill_at_release, 3),
                   release_lag_s=lag if lag is None else round(lag, 4),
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
    def run(self):
        plan = ["full", "tap"] + [round(p, 2) for p in np.arange(0.1, 0.91, 0.1)] \
            + [round(p, 2) for p in np.arange(0.15, 0.86, 0.1)] + ["full", "tap"]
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
                    if self.safe(motion, *self.landing_plan(power_of(target), t_press)):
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
                res = self.throw(view, target)
                res["bombs"] = " ".join(f"{int(a)}-{int(b)}" for a, b in bombs)
                res["skipped_before"] = skips.get(str(target), 0)
                self.rows.append(res)
                self._log(res)
                if not res["landed"] and target != "tap":
                    plan.append(target)  # didn't see a landing: try again later
                self._refit()
                self.finish(verbose=False)  # keep results even if the run stops early
        self.finish()

    def _log(self, r):
        n = len(self.rows)
        if r["landed"]:
            print(f"throw #{n} target={r['target']} hold={r['hold_s']:.3f}s power={r['power']:.3f} "
                  f"-> landed x={r['land_x']:.0f} ({r['land_frac'] * 100:.1f}% of lane) flight={r['flight_s']:.2f}s"
                  + (f" | bar full after {r['full_s']:.3f}s" if r.get("full_s") else ""))
        else:
            print(f"throw #{n} target={r['target']} hold={r['hold_s']:.3f}s power={r['power']:.3f} -> "
                  + ("no throw happened" if not r["launched"] else "landing not seen"))
        path = self.dir / "throws.csv"
        keys = ["target", "hold_s", "fill_at_release", "raw_fill", "peak_fill", "power", "first_fill_s", "full_s", "launched", "landed",
                "land_x", "land_y", "land_frac", "flight_s", "launch_s", "bombs", "skipped_before"]
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(r)

    def _refit(self):
        lags = [r["release_lag_s"] for r in self.rows[-15:] if r.get("release_lag_s") is not None]
        if lags:
            self.release_lag = float(min(0.08, max(0.0, np.median(lags))))
        pts = [(r["power"], r["land_frac"]) for r in self.rows if r["landed"]]
        if len(pts) >= 5:
            p, l = np.array(pts).T
            if np.ptp(p) > 0.3:
                self.fit = tuple(np.polyfit(p, l, 2))
        rel = [(r["fill_at_release"] / (self.fill_max or 1.0), r["power"]) for r in self.rows
               if isinstance(r["target"], float) and 0 < r["power"] < 0.99]
        if len(rel) >= 3:
            x, y = np.array(rel).T
            if np.ptp(x) > 0.2:
                self.release_fit = tuple(np.polyfit(x, y, 1))

    def finish(self, verbose=True):
        rows = [r for r in self.rows if r["landed"]]
        out = {"measured": datetime.now().strftime("%Y-%m-%d %H:%M"), "throws_used": len(rows),
               "ui": self.ui, "lane_px": [self.lane_l, self.lane_l + self.lane_w], "log": str(self.dir)}
        if len(rows) < 3:
            if verbose:
                print("Not enough landed throws to fit anything.")
            return
        # drop throws far off the curve (e.g. a "landing" caught mid-air during a hitch)
        dropped = []
        if len(rows) >= 6:
            pp = np.array([r["power"] for r in rows])
            ll = np.array([r["land_frac"] for r in rows])
            for _ in range(3):
                keep = np.ones(len(rows), bool)
                keep[[i for i, r in enumerate(rows) if r in dropped]] = False
                c = np.polyfit(pp[keep], ll[keep], 2)
                res = np.abs(np.polyval(c, pp) - ll)
                worst = int(np.argmax(np.where(keep, res, -1)))
                if res[worst] <= 0.08:
                    break
                dropped.append(rows[worst])
            rows = [r for r in rows if r not in dropped]
        out["throws_used"] = len(rows)
        out["dropped_as_outliers"] = [{k: r.get(k) for k in ("target", "power", "land_frac", "flight_s")}
                                      for r in dropped]
        if dropped and verbose:
            print(f"dropped {len(dropped)} throw(s) far off the curve: "
                  + ", ".join(f"target {r['target']} (landing {r['land_frac'] * 100:.0f}%, flight {r['flight_s']:.2f}s)"
                              for r in dropped))
        p = np.array([r["power"] for r in rows])
        l = np.array([r["land_frac"] for r in rows])
        ft = np.array([r["flight_s"] for r in rows])
        hold = np.array([r["hold_s"] for r in rows])
        lin = np.polyfit(p, l, 1)
        quad = np.polyfit(p, l, 2)
        e_lin, e_quad = np.abs(np.polyval(lin, p) - l), np.abs(np.polyval(quad, p) - l)
        out["power_range_measured"] = [round(float(p.min()), 3), round(float(p.max()), 3)]
        out["landing_from_power"] = {
            "formula": "landing = slope * power + offset  (power 0..1 of the bar, landing 0..1 of the lane)",
            "slope": round(float(lin[0]), 4), "offset": round(float(lin[1]), 4),
            "typical_error": round(float(np.median(e_lin)), 4), "max_error": round(float(e_lin.max()), 4),
            "quadratic": {"a": round(float(quad[0]), 4), "b": round(float(quad[1]), 4), "c": round(float(quad[2]), 4),
                          "typical_error": round(float(np.median(e_quad)), 4), "max_error": round(float(e_quad.max()), 4)},
        }
        fl = np.polyfit(l, ft, 1)
        out["flight_time"] = {"formula": "seconds from release to landing = slope * landing + offset",
                              "slope": round(float(fl[0]), 4), "offset": round(float(fl[1]), 4),
                              "max_error_s": round(float(np.abs(np.polyval(fl, l) - ft).max()), 3)}
        sel = (p > 0.02) & (p < 0.99)
        if sel.sum() >= 3:
            ph = np.polyfit(hold[sel], p[sel], 2)
            out["power_from_hold"] = {"formula": "power = a*hold^2 + b*hold + c (hold in seconds)",
                                      "a": round(float(ph[0]), 4), "b": round(float(ph[1]), 4),
                                      "c": round(float(ph[2]), 4),
                                      "max_error": round(float(np.abs(np.polyval(ph, hold[sel]) - p[sel]).max()), 4)}
        full = [r["full_s"] for r in self.rows if r.get("full_s")]
        first = [r["first_fill_s"] for r in self.rows if r.get("first_fill_s")]
        out["bar_timing"] = {
            "full_after_s": [round(v, 3) for v in full],
            "fill_starts_after_s": round(float(np.median(first)), 3) if first else None,
            "previous_estimate_s": 0.969,
        }
        taps = [r for r in self.rows if r["target"] == "tap"]
        out["min_force"] = [{k: r.get(k) for k in ("hold_s", "power", "landed", "land_frac", "flight_s")} for r in taps]
        lags = [r["release_lag_s"] for r in self.rows if r.get("release_lag_s") is not None]
        if lags:
            out["release_lag_s"] = round(float(np.median(lags)), 4)
        fulls = [r["raw_fill"] for r in self.rows if r["target"] == "full" and r.get("raw_fill")]
        out["fill_max"] = round(float(max(fulls)), 4) if fulls else self.fill_max
        fmax = out["fill_max"] or 1.0
        rel = [(r["fill_at_release"] / fmax, r["power"]) for r in rows
               if isinstance(r["target"], float) and 0 < r["power"] < 0.99]
        if len(rel) >= 3:
            x, y = np.array(rel).T
            out["release_fit"] = [round(float(v), 4) for v in np.polyfit(x, y, 1)]
        if sel.sum() >= 3:
            hp = np.polyfit(p[sel], hold[sel], 2)
            out["hold_from_power"] = {"formula": "hold seconds = a*power^2 + b*power + c",
                                      "a": round(float(hp[0]), 4), "b": round(float(hp[1]), 4),
                                      "c": round(float(hp[2]), 4)}
        out["throws"] = self.rows
        if CALIB.exists():
            old = json.loads(CALIB.read_text(encoding="utf-8")).get("measured", "old").replace(":", "")
            backup = CALIB.with_name(f"fish_calibration_{old.replace(' ', '_')}.json")
            if not backup.exists():
                shutil.copy(CALIB, backup)
                print(f"previous calibration kept as {backup.name}")
        CALIB.write_text(json.dumps(out, indent=2), encoding="utf-8")
        if not verbose:
            return
        lf = out["landing_from_power"]
        print("\nRESULTS")
        q = lf["quadratic"]
        print(f"  landing = {q['a']:.3f}*power^2 + {q['b']:.3f}*power + {q['c']:.3f}   "
              f"(typical error {q['typical_error'] * 100:.1f}% of lane, max {q['max_error'] * 100:.1f}%)")
        print(f"  flight  = {out['flight_time']['slope']:.3f} * landing + {out['flight_time']['offset']:.3f} s")
        if full:
            print(f"  bar full after {', '.join(f'{v:.3f}' for v in full)} s (previous estimate 0.969 s)")
        if first:
            print(f"  bar starts filling {out['bar_timing']['fill_starts_after_s']:.3f} s after pressing")
        for r in taps:
            print(f"  min force (tap {r['hold_s']:.3f}s): " + (
                f"power {r['power']:.3f}, lands at {r['land_frac'] * 100:.1f}% of lane" if r["landed"]
                else "no throw" if not r["launched"] else "landing not seen"))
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
    MAX_POWER = 0.95  # a full bar holds at 95-98% and isn't repeatable - stay below it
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

    def plan_best(self, cm, now):
        """Highest-priority creature that can be hit safely within the next cycle (whale > squid >
        snake > fish). Returns (shot, kind, filler)."""
        filler = None
        for kind in fd.PRIORITY:
            if kind not in fd.CREATURES:
                continue
            best, filler = self.plan_cycle(cm, now, kind)
            if best:
                return best, kind, filler
        return None, None, filler

    def plan_cycle(self, cm, now, kind="fish"):
        """
        Over the next whole cycle, find the earliest press time + power that puts the hook on a
        creature of `kind` (safely: every spot within our aim error is on a creature or clear of bombs -
        a hook on any creature counts as a catch even on top of a bomb).
        Returns (t_press, power, target_x, x_land, err) or None; and a safe filler (t_press, power).
        """
        e = self.aim_error()
        filler = None
        for t_press in np.arange(now + 0.15, now + 0.15 + cm.period, 0.05):
            best = None
            for p in [float(v) for v in np.linspace(0.0, self.MAX_POWER, 96)] + ["full"]:
                x, t_land = self.landing_plan(p, t_press)
                fish, bombs = cm.at(t_land)
                bombs = [(a - self.BOBBER_HALF, b + self.BOBBER_HALF) for a, b in bombs]
                if filler is None and not any(a - self.margin <= x <= b + self.margin for a, b in bombs):
                    filler = (float(t_press), p if p == "full" else float(p))
                for a, b, k in fish:
                    if k != kind:
                        continue
                    fx, half = (a + b) / 2, (b - a) / 2
                    err = abs(x - fx)
                    if err > max(4.0, half * 0.6) or (best is not None and err >= best[4]):
                        continue
                    ee = max(e, self.full_landing[1]) if p == "full" else e
                    if p == "full" and abs(x - fx) + ee > half + 6:
                        continue  # the whole full-power landing band must fit on the creature
                    spots = np.linspace(x - ee, x + ee, 25)
                    on_fish = np.zeros(25, bool)
                    for ca, cb, _ in fish:  # landing on any creature is safe
                        on_fish |= (spots >= ca + 2) & (spots <= cb - 2)
                    clear = np.ones(25, bool)
                    for ba, bb in bombs:
                        clear &= ~((spots >= ba) & (spots <= bb))
                    if np.all(on_fish | clear):
                        best = (float(t_press), p, fx, x, err)
            if best:
                return best, filler
        return None, filler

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
        for p in np.linspace(0.0, self.MAX_POWER, 191):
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
                    print(f"round over - {n_fish} fish from {n_throws} throws. Reopen the minigame to keep going.")
                    self.ui = self.wait_for_minigame()
                    view = View(self.ui, sct)
                    continue
                cm = self.map_cycle(view)
                if cm is None:
                    continue
                best, kind, filler = self.plan_best(cm, time.perf_counter())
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
                    print(f"   {kind} shot in {max(0.0, wait):.1f}s: power {pw} -> x {best[3]:.0f}, {kind} there {best[2]:.0f}")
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
                self.rows.append(res)
                self._play_log(res, n_fish, n_throws)
                self._refit()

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
    print(f"{len(rows)} throws from {folder}")
    cal.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calibrate", action="store_true", help="find the UI, then run the test throws")
    p.add_argument("--play", action="store_true", help="fish: aim at where the fish will be, avoid bombs")
    p.add_argument("--no-safe-throws", action="store_true",
                   help="never throw just to change the layout; wait for you instead")
    p.add_argument("--detect-only", action="store_true", help="just find the UI and save fish_config.json")
    p.add_argument("--from-log", metavar="DIR", help="rebuild fish_calibration.json from a logs/fish_* folder")
    a = p.parse_args()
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
    try:
        cal.run()
    except Stop:
        print("stopped - results so far:")
        cal.finish()


if __name__ == "__main__":
    main()
