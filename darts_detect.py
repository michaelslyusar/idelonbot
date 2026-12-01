"""
Find the parts of the Idleon darts minigame (Throwy Darts) in a screenshot (RGB numpy array).

    board      the scoring column on the right: blue +1, gold +2, green +3, red +5 segments
               separated by white pegs (the order / sizes may change between rounds)
    character  the thrower on its wooden plank, left part of the screen (white body, black outlines)
    tip        the aimed dart's tip: the rightmost black-outlined pixel next to the character
               (the dart sweeps its angle up and down; the tip runs on a circle around the hand)
    wind       the "Wind:" panel in the top bar (kept as a picture: its format is learned from samples)

Coordinates are image coordinates; callers add the region offset.
"""
import numpy as np

POINTS = {"blue": 1, "gold": 2, "green": 3, "red": 5}


def _rgb(img):
    a = img.astype(np.int16)
    return a[..., 0], a[..., 1], a[..., 2]


def _runs(mask, gap=2):
    m = np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(np.int8)
    d = np.diff(m)
    out = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((int(a), int(b)))
    return out


def board_colors(img):
    """Per-pixel board colour class: 0 none, 1 blue, 2 gold, 3 green, 4 red, 5 white peg."""
    r, g, b = _rgb(img)
    out = np.zeros(r.shape, np.int8)
    out[(b > 125) & (b - r > 18) & (b > g) & (r < 160)] = 1
    out[(r > 185) & (g > 150) & (b > 80) & (b < 150) & (r - b > 60)] = 2
    out[(g > 110) & (r < 70) & (b < 80) & (g - r > 70)] = 3
    out[(r > 175) & (g < 75) & (b < 80)] = 4
    out[(r > 200) & (g > 215) & (b > 215)] = 5
    return out


NAMES = {1: "blue", 2: "gold", 3: "green", 4: "red"}


def find_board(img, x_from=0.8):
    """{'left','right','top','bottom','x','segments':[{'y0','y1','color','points'}]} or None."""
    x0 = int(img.shape[1] * x_from)
    cls = board_colors(img[:, x0:])
    colored = (cls >= 1) & (cls <= 4)
    frac = colored.mean(0)
    cols = np.where(frac > 0.35)[0]
    if len(cols) < 8:
        return None
    runs = _runs(np.isin(np.arange(cls.shape[1]), cols), gap=3)
    a, b = max(runs, key=lambda ab: ab[1] - ab[0])
    if b - a < 8:
        return None
    mid = (a + b) // 2
    # majority class per row over the middle half of the column
    band = cls[:, a + (b - a) // 4: b - (b - a) // 4]
    segs = []
    rowcls = np.zeros(len(band), np.int8)
    for k in (1, 2, 3, 4):
        rowcls[(band == k).mean(1) > 0.5] = k
    y = 0
    while y < len(rowcls):
        k = rowcls[y]
        if k == 0:
            y += 1
            continue
        y1 = y
        while y1 < len(rowcls) and rowcls[y1] == k:
            y1 += 1
        if y1 - y >= 12:
            if segs and segs[-1]["color"] == NAMES[k] and y - segs[-1]["y1"] < 4:
                segs[-1]["y1"] = int(y1)
            else:
                segs.append({"y0": int(y), "y1": int(y1), "color": NAMES[k], "points": POINTS[NAMES[k]]})
        y = y1
    if len(segs) < 3:
        return None
    return {"left": int(a + x0), "right": int(b + x0), "x": int(mid + x0), "top": segs[0]["y0"],
            "bottom": segs[-1]["y1"], "segments": segs}


def segment_at(board, y):
    """Board segment at screen/image y (the nearest one if y lands on a peg), or None off the board."""
    if board is None or y < board["top"] - 4 or y > board["bottom"] + 4:
        return None
    return min(board["segments"], key=lambda s: 0 if s["y0"] <= y < s["y1"] else min(abs(y - s["y0"]), abs(y - s["y1"])))


def white_mask(img):
    r, g, b = _rgb(img)
    lo = np.minimum(np.minimum(r, g), b)
    hi = np.maximum(np.maximum(r, g), b)
    return (lo > 195) & (hi - lo < 70)


def dark_mask(img):
    """Black sprite outlines. The striped wall is never this dark (its darkest channel max is ~128)."""
    r, g, b = _rgb(img)
    return np.maximum(np.maximum(r, g), b) < 75


def plank_mask(img):
    r, g, b = _rgb(img)
    return (r >= 148) & (r <= 185) & (g >= 66) & (g <= 96) & (b < 44)


def find_character(img, x_to, y_from=200, y_to=None, win=(140, 220)):
    """{'left','right','top','bottom','plank_top','plank_left','plank_right'} of the thrower, or None.
    The densest window of white (body) pixels left of x_to between y_from and y_to (the play area:
    keep the taskbar / HUD out), then the plank under it."""
    m = white_mask(img[:, :x_to]).astype(np.int32)
    m[:y_from] = 0
    if y_to is not None:
        m[y_to:] = 0
    if m.sum() < 300:
        return None
    s = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int32)
    s[1:, 1:] = m.cumsum(0).cumsum(1)
    ww, wh = win
    if m.shape[0] <= wh or m.shape[1] <= ww:
        return None
    tot = s[wh:, ww:] - s[:-wh, ww:] - s[wh:, :-ww] + s[:-wh, :-ww]
    y, x = np.unravel_index(np.argmax(tot), tot.shape)
    if tot[y, x] < 300:
        return None
    sub = m[y: y + wh, x: x + ww]
    ys, xs = np.nonzero(sub)
    left, right, top, bottom = x + xs.min(), x + xs.max() + 1, y + ys.min(), y + ys.max() + 1
    # plank: the long run of plank colour just under the feet
    pm = plank_mask(img[bottom - 10: bottom + 60, max(0, left - 80): right + 80])
    plank = None
    for yy in range(pm.shape[0]):
        runs = [ab for ab in _runs(pm[yy], gap=4) if ab[1] - ab[0] >= 80]
        if runs:
            a, b = max(runs, key=lambda ab: ab[1] - ab[0])
            plank = (bottom - 10 + yy, max(0, left - 80) + a, max(0, left - 80) + b)
            break
    out = {"left": int(left), "right": int(right), "top": int(top), "bottom": int(bottom)}
    if plank:
        out.update(plank_top=int(plank[0]), plank_left=int(plank[1]), plank_right=int(plank[2]))
    return out


def aim_region(ch, img_w, img_h):
    """Where the aimed dart can be: around the upper body, reaching ~170 px right of it."""
    x0 = max(0, ch["left"] + (ch["right"] - ch["left"]) // 3)
    x1 = min(img_w, ch["right"] + 170)
    y0 = max(0, ch["top"] - 160)
    y1 = min(img_h, ch.get("plank_top", ch["bottom"]) - 25)
    return x0, y0, x1, y1


def find_tip(sub):
    """(x, y) of the dart tip in an aim-region crop: the rightmost column holding dark outline pixels
    (mean y of that column's pixels), or None."""
    m = dark_mask(sub) | white_mask(sub)
    cols = np.where(m.sum(0) >= 1)[0]
    if len(cols) == 0:
        return None
    # the tip is the rightmost thing; ignore isolated specks (need a few pixels within 6 columns)
    for c in cols[::-1]:
        blk = m[:, max(0, c - 6): c + 1]
        if blk.sum() >= 6:
            ys = np.nonzero(m[:, c])[0]
            if len(ys) == 0:
                continue
            return float(c), float(ys.mean())
    return None


def fit_circle(xs, ys):
    """Least-squares circle through points: (cx, cy, r, rms)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    A = np.c_[2 * xs, 2 * ys, np.ones_like(xs)]
    bvec = xs ** 2 + ys ** 2
    (cx, cy, c), *_ = np.linalg.lstsq(A, bvec, rcond=None)
    r = np.sqrt(max(c + cx ** 2 + cy ** 2, 0))
    rms = float(np.sqrt(np.mean((np.hypot(xs - cx, ys - cy) - r) ** 2)))
    return float(cx), float(cy), float(r), rms


def angle_deg(tip, pivot):
    """Aim angle in degrees above horizontal (screen y grows downward)."""
    return float(np.degrees(np.arctan2(pivot[1] - tip[1], tip[0] - pivot[0])))


# ------------------------------------------------------------------------------------------ wind
WIND_TEMPLATES = None


def _wind_parts(img):
    """Split a wind-panel picture into (text mask of the value row, arrow mask, value colour)."""
    r, g, b = _rgb(img)
    hi = np.maximum(np.maximum(r, g), b)
    lo = np.minimum(np.minimum(r, g), b)
    bright = hi > 150
    gold = (r > 160) & (g > 120) & (b < 140) & (r - b > 50)  # the "Wind:" label
    w = img.shape[1]
    split = int(w * 0.58)  # value text on the left, arrow icon on the right
    # the gold "Wind:" label is the top half of the left side; below it the value, in a colour that
    # depends on the wind's strength (white None, blue, pink, then red/orange - which can look gold)
    half = int(img.shape[0] * 0.5)
    rows = np.where(gold[:half, :split].sum(1) >= 2)[0]
    label_bottom = int(rows.max()) + 3 if len(rows) else img.shape[0] // 2 - 4
    text = bright.copy()
    text[: label_bottom] = False
    text[:, split:] = False
    arrow = (hi > 120) & (hi - lo > 60)  # no gold filter: the red-tier arrow is orange / red
    arrow[:, :split] = False
    white = text & (lo > 170)
    colour = "white" if text.sum() and white.sum() > 0.6 * text.sum() else "color"
    return text, arrow, colour


def wind_glyphs(img):
    """Binary glyph arrays of the value's first word (the number), left to right."""
    text, _, colour = _wind_parts(img)
    cols = np.where(text.any(0))[0]
    if len(cols) == 0:
        return [], colour
    runs = _runs(text.any(0), gap=1)
    # first word: runs until a gap wider than 7 px (the space before "mph")
    word = [runs[0]]
    for a, b in runs[1:]:
        if a - word[-1][1] > 7:
            break
        word.append((a, b))
    out = []
    for a, b in word:
        ys = np.where(text[:, a:b].any(1))[0]
        out.append(text[ys.min(): ys.max() + 1, a:b])
    return out, colour


def glyph_key(gl, size=(12, 16)):
    """Glyph -> fixed-size 0/1 grid (nearest-neighbour), as a flat list."""
    h, w = gl.shape
    yi = (np.arange(size[1]) * h / size[1]).astype(int)
    xi = (np.arange(size[0]) * w / size[0]).astype(int)
    g = gl[yi][:, xi]
    return [int(v) for v in g.ravel()] + [min(w, 40), min(h, 40)]


def _match_glyph(key, templates):
    best = None
    k = np.array(key[:-2])
    for label, keys in templates.items():
        for t in keys:
            t = np.array(t)
            d = float(np.mean(k != t[:-2])) + 0.03 * abs(key[-2] - t[-2]) + 0.03 * abs(key[-1] - t[-1])
            if best is None or d < best[0]:
                best = (d, label)
    return best


def _match_glyph_ranked(key, templates):
    """[(distance, label)] best per label, nearest first."""
    k = np.array(key[:-2])
    best = {}
    for label, keys in templates.items():
        for t in keys:
            t = np.array(t)
            d = float(np.mean(k != t[:-2])) + 0.03 * abs(key[-2] - t[-2]) + 0.03 * abs(key[-1] - t[-1])
            best[label] = min(best.get(label, 9.0), d)
    return sorted((d, l) for l, d in best.items())


def text_tint(img):
    """Colour of the wind value: 'white' (None), 'blue' (low), 'pink' (higher), 'red' (highest winds)."""
    text, _, colour = _wind_parts(img)
    if colour == "white" or not text.any():
        return "white"
    px = img[text].astype(int)
    r, g, b = px[:, 0].mean(), px[:, 1].mean(), px[:, 2].mean()
    if r > 200 and b < 175 and r > g + 40:
        return "red"
    return "pink" if r > b - 20 and r > g + 30 else "blue"


def arrow_angle(arrow_mask, template):
    """Direction the wind arrow points (deg, 0 = right, 90 = up) by matching the template rotated."""
    from PIL import Image

    ys, xs = np.nonzero(arrow_mask)
    if len(xs) < 80 or template is None:
        return None, None
    cy, cx = ys.mean(), xs.mean()
    tm = np.array(template["mask"], bool)
    size = 96
    def centred(m):
        yy, xx = np.nonzero(m)
        canvas = np.zeros((size, size), bool)
        oy, ox = size // 2 - int(round(yy.mean())), size // 2 - int(round(xx.mean()))
        yy2, xx2 = yy + oy, xx + ox
        ok = (yy2 >= 0) & (yy2 < size) & (xx2 >= 0) & (xx2 < size)
        canvas[yy2[ok], xx2[ok]] = True
        return canvas
    obs = centred(arrow_mask)
    base = Image.fromarray(centred(tm).astype(np.uint8) * 255)
    best = None
    for a in range(0, 360, 2):
        rot = np.array(base.rotate(a - template["angle"], resample=Image.NEAREST)) > 127
        inter = (rot & obs).sum()
        iou = inter / max(1, (rot | obs).sum())
        if best is None or iou > best[0]:
            best = (iou, a)
    # refine
    iou0, a0 = best
    for a in np.arange(a0 - 2, a0 + 2.01, 0.5):
        rot = np.array(base.rotate(a - template["angle"], resample=Image.NEAREST)) > 127
        iou = (rot & obs).sum() / max(1, (rot | obs).sum())
        if iou > best[0]:
            best = (iou, float(a))
    return float(best[1] % 360), round(float(best[0]), 3)


def read_wind(img, templates):
    """{'none', 'mph', 'dir_deg', 'arrow_iou', 'glyphs_unknown'} from a wind-panel picture.
    templates: {'digits': {label: [keys]}, 'arrow': {'mask', 'angle'}} (darts_wind_templates.json)."""
    glyphs, colour = wind_glyphs(img)
    _, arrow, _ = _wind_parts(img)
    if colour == "white" or not glyphs:
        return {"none": True, "mph": 0, "dir_deg": None, "arrow_iou": None, "colour": colour}
    digits, unknown = "", []
    tint = text_tint(img)
    pool = ((templates or {}).get("digits_by_colour") or {}).get(tint) or (templates or {}).get("digits", {})
    for i, gl in enumerate(glyphs):
        key = glyph_key(gl)
        m = _match_glyph_ranked(key, pool)
        # the game draws a digit identically in one colour (blue / pink): a near-exact match is safe; a
        # looser one only when it clearly beats every other digit
        if m and (m[0][0] <= 0.06 or (m[0][0] <= 0.12 and (len(m) < 2 or m[1][0] - m[0][0] >= 0.05))):
            digits += m[0][1]
        elif i == 0 and len(glyphs) == 2:
            digits += "1"  # two-digit winds are 10-19 mph
        else:
            unknown.append(key)
            digits += "?"
    mph = int(digits) if digits and "?" not in digits else None
    ang, iou = arrow_angle(arrow, (templates or {}).get("arrow"))
    return {"none": False, "mph": mph, "digits": digits, "dir_deg": ang, "arrow_iou": iou, "colour": colour, "tint": tint,
            "glyphs_unknown": unknown}
