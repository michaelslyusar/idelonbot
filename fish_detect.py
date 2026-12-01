"""
Find the parts of the Idleon fishing minigame in a screenshot (RGB numpy array, image coords).

    lane   the long blue strip the bobber lands on (its dark-blue lower band is unique on screen)
    bar    the vertical power bar left of the lane (brown frame, fills red from the bottom)
    throw  where to hold the mouse to throw: the sand spot between the bar and the lane

Also: power-bar fill, bobber, fish and bomb detection for the calibration / bot.
"""
import numpy as np


def _runs(mask, gap=3):
    """[start, end) runs of True in a 1-D mask, bridging holes of up to `gap`."""
    m = np.concatenate([[False], mask.astype(bool), [False]]).astype(np.int8)
    d = np.diff(m)
    out = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _rgb(img):
    a = img.astype(np.int16)
    return a[..., 0], a[..., 1], a[..., 2]


def lane_mask(img):
    r, g, b = _rgb(img)
    return (r < 75) & (g < 125) & (b > 120) & (b - r > 70)


def brown_mask(img):
    r, g, b = _rgb(img)
    return (r >= 60) & (r <= 160) & (r - b >= 25) & (r - b <= 80) & (g > b) & (g < r)


def red_mask(img):
    r, g, b = _rgb(img)
    return (r > 150) & (r - g > 80) & (r - b > 80)  # fill is (233,0,0) with a (255,112,119) highlight


def fish_mask(img):
    r, g, b = _rgb(img)
    return (g > 170) & (r < 170) & (g - r > 50) & (g - b > 15)  # mint-green fish, e.g. (120,220,170)


def snake_mask(img):
    r, g, b = _rgb(img)
    # gold coiled snake, (232,208,120) shading to (144,104,56); green well above blue (bombs: g == b)
    return (r > 130) & (r >= g) & (r - g < 70) & (g - b > 40) & (r - b > 60)


def squid_mask(img):
    r, g, b = _rgb(img)
    # lavender / purple squid, (232,200,240) .. (144,88,160): red AND blue above green
    return (r - g >= 15) & (b - g >= 20) & (r >= 100)


def whale_mask(img):
    r, g, b = _rgb(img)
    # slate-blue whale body, (100,107,145) .. (81,89,123) / (109,119,156): blue well above red and green,
    # green close to red. Not the lane (37,72,136: green far above red), sea (151,219,227), bombs
    # (red above blue) or squid (red above green). Seen 2026-11-22 (logs/fishplay_20261122_195312/012).
    return ((r >= 60) & (r <= 135) & (g - r >= -5) & (g - r <= 25)
            & (b - r >= 28) & (b - r <= 60) & (b - g >= 22) & (b - g <= 50))


def megalodon_mask(img):
    r, g, b = _rgb(img)
    # big salmon-pink shark head: body (198,113,91) .. (163,90,72), peach belly (255,202,174) / (229,161,136).
    # Seen 2026-11-23 (logs/megalodon). Not bomb outlines (r-g > 100), bobber (pure red), snake gold (r-g ~25).
    body = (r >= 140) & (r <= 235) & (r - g >= 60) & (r - g <= 100) & (g - b >= 10) & (g - b <= 35)
    belly = (r >= 225) & (r - g >= 40) & (r - g <= 70) & (g - b >= 20) & (g - b <= 40)
    return body | belly


# creatures the hook can catch, best first
CREATURES = {"megalodon": megalodon_mask, "whale": whale_mask, "squid": squid_mask, "snake": snake_mask, "fish": fish_mask}
# megalodon: appears after the whale has been caught twice in a round - no detector yet (needs a
# screenshot of it); it is first here so it is chased as soon as it gets one
PRIORITY = ["megalodon", "whale", "squid", "snake", "fish"]
# narrowest blob that counts, px, and how solid it must be (matching px per column): the whale is
# ~61 px wide and solid (~15 px/column); a game popup panel over the lane has a similar slate colour
# but only thin streaks (28-39 px wide, 3-4 px/column)
MIN_WIDTH = {"whale": 35, "megalodon": 35}
MIN_DENSITY = {"whale": 8.0, "megalodon": 8.0}


def bomb_mask(img):
    r, g, b = _rgb(img)
    # the mines' body is a reddish grey, e.g. (170,150,152) / (125,93,93); sea, fish and lane aren't
    return (r - g >= 10) & (r - g <= 45) & (np.abs(g - b) <= 8) & (r >= 95) & (r <= 215)


def lane_objects(img, lane, mask_fn, min_w, min_rows=4, min_density=0.0):
    """[start, end) x-runs of an object type sitting on / just above the lane (image coords).
    min_density: matching pixels per column of the run (a solid sprite vs thin look-alike streaks)."""
    h = lane["bottom"] - lane["top"]
    y0 = max(0, lane["top"] - 4 * h)
    m = mask_fn(img[y0:lane["bottom"]])
    m[:, : lane["left"]] = False
    col = m.sum(0)
    # creatures sit ON the lane: their lowest pixels are at its top edge (a fish bouncing as it is
    # hooked: up to ~15 px above). Scenery above the lane - the brown planks of a dock read as a
    # snake - ends ~42 px above it, so require pixels within 20 px of the lane.
    low = m[max(0, lane["top"] - 20 - y0):].sum(0)
    return [(a, b) for a, b in _runs(col >= min_rows, gap=4)
            if b - a >= min_w and col[a:b].sum() >= min_density * (b - a) and low[a:b].sum() >= 3]


def find_lane(img):
    """Lane box {left, right, top, bottom} of the dark-blue band, or None."""
    m = lane_mask(img)
    cands = []
    for y in np.where(m.sum(1) >= 150)[0]:
        cands += [(b - a, a, b, y) for a, b in _runs(m[y]) if b - a >= 150]
    tried = set()
    # widest first, but it must be a solid band several rows tall (the HP/MP bars and thin UI
    # lines elsewhere on screen are also dark blue)
    for _, a, b, y in sorted(cands, reverse=True):
        key = (a // 8, b // 8)
        if key in tried:
            continue
        tried.add(key)
        rows = m[:, a + (b - a) // 4: b - (b - a) // 4].mean(1) > 0.8  # middle half of the lane
        if not rows[y]:
            continue
        top = bot = y
        while top > 0 and rows[top - 1]:
            top -= 1
        while bot + 1 < len(rows) and rows[bot + 1]:
            bot += 1
        h = bot + 1 - top
        if 6 <= h <= 60 and (b - a) >= 8 * h:
            return {"left": int(a), "right": int(b), "top": int(top), "bottom": int(bot + 1)}
    return None


def find_power_bar(img, lane):
    """Power bar box (outer frame) left of the lane, or None."""
    w = lane["right"] - lane["left"]
    x0, x1 = max(0, lane["left"] - int(w * 0.25)), lane["left"]
    y0, y1 = max(0, lane["bottom"] - int(w * 0.45)), min(img.shape[0], lane["bottom"] + 15)
    sub = img[y0:y1, x0:x1]
    m = brown_mask(sub) | red_mask(sub)
    cols = m.sum(0)
    if cols.max() < (lane["bottom"] - lane["top"]) * 2:
        return None
    # the bar = the block of tall columns (the umbrella / dock are short)
    blocks = [(a, b) for a, b in _runs(cols >= cols.max() * 0.6, gap=2)]
    a, b = max(blocks, key=lambda ab: cols[ab[0]:ab[1]].sum())
    rows = np.where(m[:, a:b].mean(1) > 0.5)[0]
    runs = _runs(np.isin(np.arange(m.shape[0]), rows), gap=3)
    top, bot = max(runs, key=lambda r: r[1] - r[0])
    return {"left": int(x0 + a), "right": int(x0 + b), "top": int(y0 + top), "bottom": int(y0 + bot)}


def find_fishing(img):
    """All UI parts, or None if the minigame isn't on screen."""
    lane = find_lane(img)
    if lane is None:
        return None
    bar = find_power_bar(img, lane)
    if bar is None:
        return None
    lane_y = (lane["top"] + lane["bottom"]) // 2
    throw = [int((bar["right"] + lane["left"]) / 2), int(lane_y)]
    return {"lane": lane, "bar": bar, "throw": throw}


def bar_fill(img, bar):
    """0..1: how much of the power bar is red, measured up from the bottom."""
    cx0 = bar["left"] + (bar["right"] - bar["left"]) // 4
    cx1 = bar["right"] - (bar["right"] - bar["left"]) // 4
    col = red_mask(img[bar["top"]:bar["bottom"], cx0:cx1]).mean(1) > 0.5
    h = len(col)
    if not col[-max(2, h // 20):].any():  # fill grows from the bottom; nothing there = empty
        return 0.0
    filled = np.where(~col[::-1])[0]
    n = filled[0] if len(filled) else h
    return n / h
