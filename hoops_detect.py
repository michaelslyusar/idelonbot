"""
Find the parts of the Idleon basketball minigame (Swishy Hoops) in a screenshot (RGB numpy array).

    rim       the hoop's red-orange rim: a short horizontal bar, (240,48,0), right part of the screen
    platform  the floating platform the character stands on: golden dirt top, (160,112,32), left part

Coordinates are image coordinates; callers add the monitor offset.
"""
import numpy as np


def _rgb(img):
    a = img.astype(np.int16)
    return a[..., 0], a[..., 1], a[..., 2]


def _runs(mask, gap=2):
    m = np.concatenate([[False], mask.astype(bool), [False]]).astype(np.int8)
    d = np.diff(m)
    out = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def rim_mask(img):
    r, g, b = _rgb(img)
    # red-orange rim (240,48,0) with its lighter highlight (240,128,64) / (240,160,112)
    return (r > 200) & (r - b > 100) & (g < 195)


def dirt_mask(img):
    r, g, b = _rgb(img)
    return (r >= 140) & (r <= 205) & (g >= 95) & (g <= 160) & (b < 70) & (r - b > 100)


def _longest_row_run(mask, min_len):
    best = None
    for y in np.where(mask.sum(1) >= min_len)[0]:
        for a, b in _runs(mask[y]):
            if b - a >= min_len and (best is None or b - a > best[0]):
                best = (b - a, a, b, y)
    return best


def find_rim(img, x_from=0.45):
    """{'left','right','y'} of the rim (its longest red-orange row), or None."""
    x0 = int(img.shape[1] * x_from)
    sub = img[:, x0:]
    m = rim_mask(sub)
    r, g, b_ = _rgb(sub)
    white = (r > 200) & (g > 200) & (b_ > 200)
    cands = []
    for y in np.where(m.sum(1) >= 40)[0]:
        cands += [(b - a, a, b, y) for a, b in _runs(m[y]) if b - a >= 40]
    best = None
    for n, a, b, y in sorted(cands, reverse=True):
        # the rim has the white net hanging below it (the red EXIT button doesn't)
        below = slice(y + 6, y + 6 + max(20, (b - a) // 2))
        above = slice(max(0, y - 30), max(0, y - 12))
        net, red, red_above = white[below, a:b], m[below, a:b], m[above, a:b]
        # rim: white net below, sky above (the EXIT button's edges have red on one side)
        if net.size and net.any(0).mean() > 0.4 and red.mean() < 0.1 and red_above.size and red_above.mean() < 0.1:
            best = (n, a, b, y)
            break
    if best is None:
        return None
    _, a, b, y = best
    rows = np.where(m[:, a:b].mean(1) > 0.5)[0]
    rows = rows[np.abs(rows - y) < 20]
    return {"left": int(a + x0), "right": int(b + x0), "top": int(rows.min()), "bottom": int(rows.max() + 1),
            "y": int((rows.min() + rows.max() + 1) // 2)}


def find_platform(img, x_to=0.45):
    """{'left','right','top'} of the platform's dirt top, or None."""
    x1 = int(img.shape[1] * x_to)
    m = dirt_mask(img[:, :x1])
    best = _longest_row_run(m, 60)
    if best is None:
        return None
    _, a, b, y = best
    rows = np.where(m[:, a:b].mean(1) > 0.3)[0]
    rows = rows[np.abs(rows - y) < 40]
    return {"left": int(a), "right": int(b), "top": int(rows.min()), "y": int(y)}


def orange_mask(img):
    """The basketball (and other orange things: title, rim, the character - the caller masks those)."""
    r, g, b = _rgb(img)
    return (r > 180) & (g > 70) & (g < 170) & (b < 90)


def find_ball(img, static, x_min, min_px):
    """Centre (x, y) of the flying ball: orange pixels that aren't scenery (`static`), right of x_min."""
    m = orange_mask(img) & ~static
    m[:, :x_min] = False
    ys, xs = np.nonzero(m)
    if len(xs) < min_px:
        return None
    cx, cy = np.median(xs), np.median(ys)
    r = max(8, int(np.sqrt(min_px)))
    sel = (np.abs(xs - cx) < r * 1.3) & (np.abs(ys - cy) < r * 1.3)
    if sel.sum() < min_px:
        return None
    # middle of the ball's outline: steadier than the mean of its orange pixels (the seams rotate)
    return float(xs[sel].min() + xs[sel].max()) / 2, float(ys[sel].min() + ys[sel].max()) / 2


def find_balls(img, static, x_min, min_px, y_min=0, max_n=3):
    """Up to max_n orange blobs (centre x, y) that aren't scenery: the caller picks the one that
    continues the ball's path (other orange things - HUD icons, flickering text - also show up)."""
    m = orange_mask(img) & ~static
    m[:, :x_min] = False
    m[:y_min] = False
    ys, xs = np.nonzero(m)
    out = []
    r = max(8, int(np.sqrt(min_px)))
    keep = np.ones(len(xs), bool)
    for _ in range(max_n):
        if keep.sum() < min_px:
            break
        cx, cy = np.median(xs[keep]), np.median(ys[keep])
        sel = keep & (np.abs(xs - cx) < r * 1.3) & (np.abs(ys - cy) < r * 1.3)
        if sel.sum() >= min_px:
            out.append((float(xs[sel].min() + xs[sel].max()) / 2, float(ys[sel].min() + ys[sel].max()) / 2))
            keep &= ~((np.abs(xs - cx) < r * 2) & (np.abs(ys - cy) < r * 2))
        else:
            # the median fell between blobs: split by the widest gap in x and keep the bigger side
            order = np.sort(xs[keep])
            gaps = np.diff(order)
            if len(gaps) == 0:
                break
            cut = order[int(np.argmax(gaps))]
            left = keep & (xs <= cut)
            keep = left if left.sum() >= (keep.sum() - left.sum()) else keep & (xs > cut)
    return out


def heart_mask(img):
    r, g, b = _rgb(img)
    return (r > 180) & (g < 80) & (b < 90)


def find_hearts(img, rim=None):
    """
    Lives = red hearts under "Lives Left:" at the top of the screen. Returns (count, band) where band is
    (y0, y1, x0, x1) of the heart row, or None. The title "SWISHY HOOPS" above is red too, but its row is
    much wider than the hearts row.
    """
    top = img[: img.shape[0] // 5]
    m = heart_mask(top)
    rows = np.where(m.sum(1) >= 3)[0]
    if len(rows) == 0:
        return None
    bands = []
    for a, b in _runs(np.isin(np.arange(len(top)), rows), gap=2):
        cols = np.where(m[a:b].any(0))[0]
        bands.append((a, b, cols.min(), cols.max() + 1))
    if len(bands) < 2:
        return None
    title = max(bands, key=lambda bd: bd[3] - bd[2])
    below = [bd for bd in bands if bd[0] > title[1] and (bd[3] - bd[2]) < 0.8 * (title[3] - title[2])]
    if not below:
        return None
    y0, y1, x0, x1 = below[0]
    hearts = [ab for ab in _runs(m[y0:y1, x0:x1].any(0), gap=2) if ab[1] - ab[0] >= 3]
    return len(hearts), (int(y0), int(y1), int(x0), int(x1))


def count_hearts(img, band):
    y0, y1, x0, x1 = band
    m = heart_mask(img[y0:y1, max(0, x0 - 4): x1 + 4])
    return len([ab for ab in _runs(m.any(0), gap=2) if ab[1] - ab[0] >= 3])


def find_hoops(img):
    rim, plat = find_rim(img), find_platform(img)
    if rim is None or plat is None or plat["right"] >= rim["left"]:
        return None
    return {"rim": rim, "platform": plat}
