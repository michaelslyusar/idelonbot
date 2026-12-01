"""
Write web/data.js (stamps + alchemy + characters) from the newest export in save/.
Then open web/index.html in a browser.

    python export_save.py && python build_progress_page.py
"""
import json
import math
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "web" / "data.js"
ITEMS = HERE / "toolbox" / "items.json"
ICON_DIR = HERE / "web" / "icons"
ICON_URL = "https://raw.githubusercontent.com/Morta1/IdleonToolbox/main/public/data/{}.png"
BUBBLE_LETTER = "OGPY"  # icon letter per cauldron: Power (orange), Quicc (green), High-IQ (purple), Kazam (yellow)


LIQUID_NAMES = ["Water Drops", "Liquid N2", "Trench H2O", "Toxic Hg"]
CAULDRON_KEYS = ["power", "quicc", "high-iq", "kazam"]  # keys in toolbox/cauldrons.json


def load_bubble_cost():
    """(cost curve, bubble definitions) from download_toolbox.py, or ({}, {}) if not downloaded."""
    try:
        curve = json.loads((HERE / "toolbox" / "bubble_cost.json").read_text(encoding="utf-8"))
        defs = json.loads((HERE / "toolbox" / "cauldrons.json").read_text(encoding="utf-8"))
        return curve, defs
    except OSError:
        print("note: bubble costs need toolbox/bubble_cost.json + cauldrons.json - run download_toolbox.py")
        return {}, {}


def bubble_cost(t, raw, index, level, base, discount):
    """Material needed for a bubble's next level (Idleon Toolbox's getBubbleUpgradeCost).
    Only the cauldron's Cost-upgrade discount is applied; other discounts (vials, Bargain Tag...) are not."""
    if raw.startswith("Liquid"):
        return int(base + level // t["liquidStep"])
    if raw == "Bits":
        return int(base * t["bitsRate"] ** level)
    rate, decay, offset = ((t["highRate"], t["highDecay"], t["highOffset"]) if index > t["highAboveIndex"]
                           else (t["lowRate"], t["lowDecay"], t["lowOffset"]))
    cost = base * (rate - decay * level / (offset + level)) ** level * discount
    return int(round(min(t["max"], max(1, cost))))


def load_items():
    """item code -> display name, from Idleon Toolbox (download_toolbox.py)."""
    if not ITEMS.exists():
        print("note: toolbox/items.json not found - run download_toolbox.py for item names and icons")
        return {}
    raw = json.loads(ITEMS.read_text(encoding="utf-8"))
    return {code: clean(v.get("displayName", code)).replace("|", " ") for code, v in raw.items()
            if isinstance(v, dict)}


class Icons:
    """Collects the icon codes the pages use, then downloads only the missing ones into web/icons/."""

    def __init__(self):
        self.wanted = set()
        self.missing_file = ICON_DIR / "_missing.json"
        try:
            self.missing = set(json.loads(self.missing_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            self.missing = set()

    def __call__(self, code):
        if not code or not re.fullmatch(r"[A-Za-z0-9_]+", code):
            return None
        self.wanted.add(code)
        return code

    def _fetch(self, code):
        dest = ICON_DIR / f"{code}.png"
        try:
            req = urllib.request.Request(ICON_URL.format(code), headers={"User-Agent": "idleon-progress-script"})
            with urllib.request.urlopen(req, timeout=30) as r:
                dest.write_bytes(r.read())
            return code, True
        except urllib.error.HTTPError as e:
            return code, False if e.code == 404 else None
        except OSError:
            return code, None  # network trouble: try again next build

    def download(self):
        ICON_DIR.mkdir(parents=True, exist_ok=True)
        todo = sorted(c for c in self.wanted if c not in self.missing and not (ICON_DIR / f"{c}.png").exists())
        if todo:
            print(f"downloading {len(todo)} icons...")
            with ThreadPoolExecutor(max_workers=12) as pool:
                for code, ok in pool.map(self._fetch, todo):
                    if ok is False:
                        self.missing.add(code)
            self.missing_file.write_text(json.dumps(sorted(self.missing)), encoding="utf-8")
        have = {c for c in self.wanted if (ICON_DIR / f"{c}.png").exists()}
        print(f"icons: {len(have)} available, {len(self.wanted - have)} without an image")
        return have


def strip_missing_icons(obj, have):
    """Drop "icon" fields whose image couldn't be downloaded, so the page shows no broken images."""
    if isinstance(obj, dict):
        if "icon" in obj and obj["icon"] not in have:
            del obj["icon"]
        for v in obj.values():
            strip_missing_icons(v, have)
    elif isinstance(obj, list):
        for v in obj:
            strip_missing_icons(v, have)


def growth(func, x1, x2, lv):
    """Idleon's bonus curves (base value, before any multipliers). None = unknown curve."""
    if lv <= 0:
        return 0
    try:
        if func == "add":
            return ((x1 + x2) / x2 + 0.5 * (lv - 1)) / (x1 / x2) * lv * x1 if x2 else x1 * lv
        if func == "decay":
            return lv * x1 / (lv + x2)
        if func == "decayMulti":
            return 1 + lv * x1 / (lv + x2)
        if func == "bigBase":
            return x1 + x2 * lv
        if func == "intervalAdd":
            return x1 + math.floor(lv / x2)
        if func == "reduce":
            return x1 - x2 * lv
        if func == "decayLog":
            return x1 * math.log(lv) / (math.log(lv) + x2)
        if func == "addDECAY" and lv < 50001:
            return x1 * lv
    except ZeroDivisionError:
        pass
    return None


def clean(text):
    text = text.replace("_", " ").replace("''", '"').strip()
    return re.sub(r"\s+", " ", text)


def title(s):
    return clean(s).title().replace("'S", "'s").replace("Iq", "IQ")


def fmt(v):
    if v is None:
        return None
    if abs(v) >= 100:
        return f"{v:,.0f}"
    return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) < 10 else f"{v:.1f}".rstrip("0").rstrip(".")


def describe(desc, value):
    d = clean(desc)
    if value is None:
        return d.replace("{", "?").replace("}", "?")
    return d.replace("{", fmt(value)).replace("}", fmt(1 + value / 100))


INSIGHT = HERE / "insight" / "insight_bonuses.json"
# same stamp, worded differently in Insight vs the game's own text
BONUS_ALIASES = {"newmobchance": "newpetchance"}


def match_stamp_names(d):
    """Map (category, index) -> stamp name using Idleon Insight's stamp list (download_insight.py).

    Insight lists stamps in game order, so walk both lists together and pair entries whose bonus
    text matches. Stamps newer than Insight's list stay unnamed.
    """
    if not INSIGHT.exists():
        print("note: insight/insight_bonuses.json not found - run download_insight.py for stamp names")
        return {}
    ins = json.loads(INSIGHT.read_text(encoding="utf-8"))["categories"].get("Stamp", [])

    def norm(s):
        s = re.sub(r"[^a-z0-9%]", "", s.lower().replace("{", "").replace("_", " "))
        for a, b in BONUS_ALIASES.items():
            s = s.replace(a, b)
        return s

    names, i = {}, 0
    for ci, desc in enumerate(d["CustomLists"]["StampDescriptions"]):
        for j, text in enumerate(desc[:len(d["StampLevel"][ci])]):
            want = norm(text)
            for k in range(i, min(i + 6, len(ins))):
                have = norm(" ".join(ins[k]["bonuses"]))
                if have == want or have[:25] == want[:25]:
                    names[(ci, j)] = ins[k]["name"]
                    i = k + 1
                    break
    return names


def main():
    saves = sorted(p for p in (HERE / "save").glob("idleon_save_*.json") if "progress" not in p.name)
    src = saves[-1]
    d = json.loads(src.read_text(encoding="utf-8"))
    cl = d["CustomLists"]
    item_names = load_items()
    icon = Icons()
    chest = {}
    for code, qty in zip(d["ChestOrder"], d["ChestQuantity"]):
        if code != "Blank":
            chest[code] = chest.get(code, 0) + int(qty)

    class_names = cl["ClassNames"]
    names = d["GetPlayersUsernames"]
    chars = []
    for i, n in enumerate(names):
        c = d["PlayerDATABASE"][n]
        equipped = [b for b in d["CauldronBubbles"][i] if isinstance(b, str) and b]
        chars.append({"name": n, "cls": title(class_names[c["CharacterClass"]]), "lv": c["Lv0"][0],
                      "bubbles": equipped})

    # ---- stamps (account-wide)
    stamp_cats = ["Combat", "Skills", "Misc"]
    stamps = []
    stamp_names = match_stamp_names(d)
    for ci, cat in enumerate(stamp_cats):
        lv, mx, desc = d["StampLevel"][ci], d["StampLevelMAX"][ci], cl["StampDescriptions"][ci]
        items = []
        for j, text in enumerate(desc):
            if j >= len(lv):
                break
            raw = text.split("._")[0].rstrip(".")
            pct = raw.startswith("+{%")
            bonus = clean(re.sub(r"^\+\{%?", "", raw))
            items.append({"n": j + 1, "name": stamp_names.get((ci, j)), "bonus": bonus, "pct": pct,
                          "lv": int(lv[j]), "max": int(mx[j]), "icon": icon(f"Stamp{'ABC'[ci]}{j + 1}")})
        stamps.append({"cat": cat, "items": items})

    # ---- liquids (current amount + the liquid cauldron's capacity/regen upgrade levels)
    ci_raw = d["CauldronInfo"]
    liquids = []
    for i, lname in enumerate(LIQUID_NAMES):
        boosts = ci_raw[8][4 + i] if len(ci_raw) > 8 and len(ci_raw[8]) > 4 + i else []
        lvl = lambda k: int(boosts[k][1]) if len(boosts) > k else 0
        gem = d.get("CauldronP2W", [[], []])[1]
        unlocked = not (len(gem) > 2 * i and gem[2 * i] == -1)
        liquids.append({"name": lname, "code": f"Liquid{i + 1}", "amount": round(float(ci_raw[6][i]), 1),
                        "capLv": lvl(2), "regenLv": lvl(3), "unlocked": unlocked})
    liquid_amount = {l["code"]: l["amount"] for l in liquids}

    # ---- alchemy bubbles
    cost_curve, cauldron_defs = load_bubble_cost()
    cauldrons = []
    letters = "abcd"
    for ci, cname in enumerate(["Power", "Quicc", "High-IQ", "Kazam"]):
        levels = d["CauldronInfo"][ci]
        defs = {key(b.get("bubbleName")): b for b in cauldron_defs.get(CAULDRON_KEYS[ci], [])}
        cost_lv = int(ci_raw[8][ci][2][1]) if len(ci_raw) > 8 else 0
        # the cauldron's "Cost" upgrade: -90*lv/(lv+100) %, floored at 10% of the price (as Idleon Toolbox does)
        cut = round(10 * 90 * cost_lv / (cost_lv + 100)) / 10
        discount = max(0.1, 1 - cut / 100)
        bubbles = []
        for j, b in enumerate(cl["AlchemyDescription"][ci]):
            name = b[0]
            if name.upper() == "BUBBLE":
                continue
            lv = int(levels[j]) if j < len(levels) else 0
            val = growth(b[3], float(b[1]), float(b[2]), lv)
            code = f"{letters[ci]}{j}"
            reqs = []
            bdef = defs.get(key(name))
            if lv > 0 and bdef and cost_curve:
                for r in bdef.get("itemReq", []):
                    raw = r.get("rawName")
                    if not raw or raw == "Blank":
                        continue
                    liquid = raw.startswith("Liquid")
                    need = bubble_cost(cost_curve, raw, j, lv, float(r.get("baseCost") or 0), discount)
                    have = liquid_amount.get(raw, 0) if liquid else (None if raw == "Bits" else chest.get(raw, 0))
                    reqs.append({"code": raw, "liquid": liquid,
                                 "name": LIQUID_NAMES[int(raw[-1]) - 1] if liquid else item_names.get(raw, raw),
                                 "need": need, "have": have, "icon": None if liquid else icon(raw)})
            ready = bool(reqs) and all(r["have"] is not None and r["have"] >= r["need"] for r in reqs)
            bubbles.append({"code": code, "name": title(name), "lv": lv, "text": describe(b[9], val),
                            "by": [c["name"] for c in chars if code in c["bubbles"]],
                            "icon": icon(f"aUpgrades{BUBBLE_LETTER[ci]}{j}"), "reqs": reqs, "ready": ready})
        cauldrons.append({"name": cname, "bubbles": bubbles, "costLv": cost_lv, "costCut": cut})

    # ---- vials
    vials = []
    vlv = d["CauldronInfo"][4]
    qty_req = cl["AlchemyVialQTYreq"]  # material amount per vial level (index = current level)
    for j, v in enumerate(cl["AlchemyDescription"][4]):
        if v[0].upper() in ("VIAL", "BLANK") or v[0].startswith("FILLER"):
            continue
        lv = int(vlv[j]) if j < len(vlv) else 0
        val = growth(v[3], float(v[1]), float(v[2]), lv)
        mat = v[5]
        need = int(qty_req[lv]) if 1 <= lv < len(qty_req) - 1 else None
        vials.append({"name": title(v[0]), "lv": lv,
                      "text": describe(v[9], val if lv else None) if lv else
                      clean(v[9]).replace("+{", "").replace("{", "").replace("}", "").lstrip("% "),
                      "mat": item_names.get(mat, mat), "matCode": mat, "have": chest.get(mat, 0), "need": need,
                      "ready": bool(need and chest.get(mat, 0) >= need), "icon": icon(mat)})

    # names of each character's equipped bubbles
    lookup = {b["code"]: (cauldrons[i]["name"], b["name"]) for i, c in enumerate(cauldrons) for b in c["bubbles"]}
    for c in chars:
        c["bubbles"] = [{"code": code, "cauldron": lookup.get(code, ("?", code))[0],
                         "name": lookup.get(code, ("?", code))[1]} for code in c["bubbles"]]

    data = {"exported": datetime.fromtimestamp(src.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
            "chars": chars, "stamps": stamps, "cauldrons": cauldrons, "vials": vials, "liquids": liquids}
    bonuses = build_bonuses(d, data, item_names, chest, icon)
    cards = build_cards(d, chars, icon)

    have = icon.download()
    strip_missing_icons(data, have)
    strip_missing_icons(bonuses, have)
    strip_missing_icons(cards, have)
    if cards:
        cards["exported"] = data["exported"]
        CARDS_OUT.write_text("// Generated by build_progress_page.py - do not edit by hand.\n"
                             f"window.IDLEON_CARDS = {json.dumps(cards, ensure_ascii=False, indent=1)};\n",
                             encoding="utf-8")
        n_cards = sum(len(g["cards"]) for g in cards["groups"])
        print(f"built {CARDS_OUT}: {n_cards} cards in {len(cards['groups'])} groups")

    blob = json.dumps(data, ensure_ascii=False, indent=1)
    OUT.write_text("// Generated by build_progress_page.py - do not edit by hand.\n"
                   f"window.IDLEON_DATA = {blob};\n", encoding="utf-8")
    print(f"built {OUT} from {src.name}  ({len(blob) / 1000:.0f} KB data)")
    if bonuses:
        blob = json.dumps(bonuses, ensure_ascii=False, separators=(",", ":"))
        BONUS_OUT.write_text("// Generated by build_progress_page.py - do not edit by hand.\n"
                             f"window.IDLEON_BONUSES = {blob};\n", encoding="utf-8")
        print(f"built {BONUS_OUT}: {len(bonuses['rows'])} bonuses, your status known for {bonuses['known']}")
    return data


# ---------------------------------------------------------------- bonuses page (web/bonuses.js)
BONUS_OUT = HERE / "web" / "bonuses.js"


def key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


# ---------------------------------------------------------------- cards page (web/cards.js)
CARDS = HERE / "toolbox" / "cards.json"
CARDS_OUT = HERE / "web" / "cards.js"


def card_threshold(per_tier, i):
    """Cards needed (exclusive) to pass star step i. Same curve as Idleon Toolbox's calculateStars."""
    return per_tier * (i + 1 + i // 3 + 16 * (i // 4) + 100 * (i // 5)) ** 2


def card_stars(per_tier, amount, max_stars):
    calco = 0
    for i in range(max_stars):
        if amount > card_threshold(per_tier, i):
            calco = i + 2
    return calco - 1 if calco > 0 else 0


def build_cards(d, chars, icon):
    """All cards with your count, stars, bonus and who has them equipped."""
    if not CARDS.exists():
        print("skipped cards.js - run download_toolbox.py first")
        return None
    defs = json.loads(CARDS.read_text(encoding="utf-8"))
    have = d["Cards"][0] if isinstance(d["Cards"], list) else d["Cards"]
    P, names = d["PlayerDATABASE"], d["GetPlayersUsernames"]
    rift = int(d["Rift"][0] or 0) if d.get("Rift") else 0
    max_stars = 4 + (1 if rift >= 45 else 0)  # Rift 45 unlocks 5-star cards

    equipped_by = {}
    char_cards = []
    for n in names:
        eq = [c for c in P[n].get("CardEquip", []) if c and c != "B"]
        for c in eq:
            equipped_by.setdefault(c, []).append(n)
        sets = P[n].get("CSetEq") or {}
        set_text = [describe(k if k.startswith("+") else "+" + k, float(v)) for k, v in sets.items()] \
            if isinstance(sets, dict) else []
        char_cards.append({"name": n, "cls": next(c["cls"] for c in chars if c["name"] == n),
                           "cards": eq, "set": set_text})

    groups = {}
    for code, c in defs.items():
        name = clean(c.get("displayName", code))
        if not c.get("effect") or name.lower() in ("filler", "blank"):
            continue
        per = float(c.get("perTier") or 1)
        amount = int(have.get(code, 0) or 0)
        found = amount > 0
        stars = card_stars(per, amount, max_stars) if found else 0
        value = float(c.get("bonus") or 0) * (stars + 1) if found else None
        nxt = None
        if found and stars < max_stars:
            nxt = int(math.floor(card_threshold(per, stars))) + 1
        groups.setdefault(clean(c.get("category", "Other")), []).append({
            "code": code, "name": name, "amount": amount, "found": found, "stars": stars,
            "next": nxt, "max": found and stars >= max_stars,
            "text": describe(c["effect"], value) if found else clean(c["effect"]).replace("+{", "+").replace("{", ""),
            "base": c.get("bonus"), "by": equipped_by.get(code, []), "icon": icon(f"Cards{c.get('cardIndex', '')}"),
        })

    lookup = {card["code"]: card for g in groups.values() for card in g}
    for ch in char_cards:
        ch["cards"] = [{"code": c, "name": lookup[c]["name"] if c in lookup else c,
                        "stars": lookup[c]["stars"] if c in lookup else 0,
                        "icon": lookup[c]["icon"] if c in lookup else None} for c in ch["cards"]]
    return {"maxStars": max_stars, "rift": rift, "chars": char_cards,
            "groups": [{"name": k, "cards": v} for k, v in groups.items()]}


ITEM_CATEGORIES = {"Armor", "Tool", "Weapon", "Obol", "Food"}


def flat(o):
    if isinstance(o, list):
        for x in o:
            yield from flat(x)
    elif isinstance(o, str) and o not in ("Blank", "", "0") and not o.startswith("ObolLocked"):
        yield o


def build_bonuses(d, data, item_names, chest, icon):
    """Insight's bonus list + your status for each source where the save can tell."""
    if not INSIGHT.exists():
        print("skipped bonuses.js - run download_insight.py first")
        return None
    ins = json.loads(INSIGHT.read_text(encoding="utf-8"))
    cl = d["CustomLists"]
    P, names = d["PlayerDATABASE"], d["GetPlayersUsernames"]

    def who(lst):
        return ", ".join(lst)

    # items: display name -> codes, and where each code is
    codes_by_name = {}
    for code, nm in item_names.items():
        codes_by_name.setdefault(key(nm), []).append(code)
    worn, carried = {}, {}
    for n in names:
        eq = P[n]["EquipmentOrder"]
        for code in flat([eq[0], eq[1] if len(eq) > 1 else [], eq[2] if len(eq) > 2 else [],
                          P[n].get("ObolEquippedOrder", [])]):
            worn.setdefault(code, []).append(n)
        for code in flat(P[n].get("InventoryOrder", [])):
            carried.setdefault(code, []).append(n)
    family_obols = set(flat(d.get("ObolEquippedOrder", [])))
    obol_storage = set(flat(d.get("ObolInventoryOrder", [])))

    def item_status(codes):
        users = sorted({u for c in codes for u in worn.get(c, [])})
        if users:
            return {"t": f"Equipped by {who(users)}", "s": "have"}
        if any(c in family_obols for c in codes):
            return {"t": "Equipped as family obol", "s": "have"}
        holders = sorted({u for c in codes for u in carried.get(c, [])})
        in_chest = sum(chest.get(c, 0) for c in codes)
        if holders or in_chest or any(c in obol_storage for c in codes):
            where = ([f"inventory of {who(holders)}"] if holders else []) + \
                    (["storage chest"] if in_chest else []) + \
                    (["obol storage"] if any(c in obol_storage for c in codes) else [])
            return {"t": "Owned, not equipped (" + ", ".join(where) + ")", "s": "part"}
        return {"t": "Not on any character or in storage", "s": "none"}

    # lookups: normalized name -> status dict  {"t": text, "s": "have"|"part"|"none"}
    stamps = {key(s["name"]): s for g in data["stamps"] for s in g["items"] if s["name"]}
    bubbles = {key(b["name"]): b for c in data["cauldrons"] for b in c["bubbles"]}
    vials = {key(v["name"]): v for v in data["vials"]}
    signs = {key(s[0]): i for i, s in enumerate(cl["StarSigns"])}
    unlocked_signs = {key(k) for k in d["StarSignsUnlocked"]}
    sign_users = {}
    for n in names:
        for idx in str(P[n]["PersonalValuesMap"]["StarSign"]).split(","):
            if idx.strip().lstrip("-").isdigit():
                sign_users.setdefault(int(idx), []).append(n)
    talents = {}
    for tid, tname in enumerate(cl["TalentIconNames"]):
        talents.setdefault(key(tname), tid)
    post = {key(p[0]): i for i, p in enumerate(cl["PostOffUpgradeInfo"])}
    achieves = {}
    for i, a in enumerate(cl["RegAchieves"][:len(d["AchieveReg"])]):
        achieves.setdefault(key(a[0]), i)
    cards = d["Cards"][0] if isinstance(d["Cards"], list) else d["Cards"]
    card_keys = {key(k): k for k in cards}
    card_users = {}
    for n in names:
        for c in P[n]["CardEquip"]:
            card_users.setdefault(c, []).append(n)

    def lv_status(lv, extra=""):
        return {"t": (f"Lv {lv}" if lv else "Locked") + extra, "s": "have" if lv else "none"}

    def status(cat, name):
        k = key(name)
        if cat == "Stamp" and k in stamps:
            return lv_status(stamps[k]["lv"])
        if cat.endswith("Cauldron") and k in bubbles:
            b = bubbles[k]
            return lv_status(b["lv"], f" · equipped by {who(b['by'])}" if b["by"] else "")
        if cat == "Vials" and k in vials:
            return lv_status(vials[k]["lv"])
        if cat == "Star Sign" and k in signs:
            users = sign_users.get(signs[k], [])
            if users:
                return {"t": f"Equipped by {who(users)}", "s": "have"}
            if k in unlocked_signs:
                return {"t": "Unlocked, not equipped", "s": "part"}
            return {"t": "Not unlocked", "s": "none"}
        if cat.endswith("Talents") and k in talents:
            tid = talents[k]
            lvls = {n: P[n]["SkillLevels"][tid] for n in names if tid < len(P[n]["SkillLevels"]) and P[n]["SkillLevels"][tid] > 0}
            if not lvls:
                return {"t": "No character has it", "s": "none"}
            return {"t": " · ".join(f"{n} {v}" for n, v in lvls.items()), "s": "have"}
        if cat == "Post Office Box" and k in post:
            i = post[k]
            lvls = {n: P[n]["PostOfficeInfo"][i][0] for n in names if P[n]["PostOfficeInfo"][i][0]}
            if not lvls:
                return {"t": "0 on every character", "s": "none"}
            return {"t": " · ".join(f"{n} {v}" for n, v in lvls.items()), "s": "have"}
        if cat == "Achievement" and k in achieves:
            done = d["AchieveReg"][achieves[k]] == -1
            return {"t": "Done" if done else "Not done", "s": "have" if done else "none"}
        if cat == "Card":
            code = card_keys.get(k) or card_keys.get(k.replace("ore", ""))
            if code:
                users = card_users.get(code, [])
                return {"t": "Found" + (f" · equipped by {who(users)}" if users else ""), "s": "have"}
            return None  # can't tell "not found" from "name doesn't match the card code"
        if cat in ITEM_CATEGORIES and k in codes_by_name:
            return item_status(codes_by_name[k])
        return None

    def row_icon(cat, name):
        k = key(name)
        if cat.endswith("Cauldron") and k in bubbles:
            return bubbles[k].get("icon")
        if cat == "Vials" and k in vials:
            return vials[k].get("icon")
        if k in codes_by_name:  # stamps, gear, obols, food... are items
            return icon(codes_by_name[k][0])
        return None

    rows, known = [], 0
    for cat, items in ins["categories"].items():
        for it in items:
            st = status(cat, it["name"])
            known += st is not None
            ic = row_icon(cat, it["name"])
            rows.append({"c": cat, "n": it["name"], "b": it["bonuses"], **({"st": st} if st else {}),
                         **({"icon": ic} if ic else {})})

    return {"insightDownloaded": ins["downloaded"], "exported": data["exported"], "rows": rows, "known": known}


if __name__ == "__main__":
    main()
