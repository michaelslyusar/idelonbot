"""
Export the Legends of Idleon (Steam) local save to JSON. Read-only.

    python export_save.py            -> save/idleon_save_<date>.json

1. Copies Idleon's Local Storage LevelDB to a temp folder (the game's files are never opened for writing,
   and it works while the game is running).
2. Finds the save entry (Haxe-serialized) and decodes it.
3. Writes it as JSON. Login tokens stored next to the save are NOT exported.

Tip: the game writes its local copy as you play; for freshest data export after playing a bit,
or after closing the game.
"""
import json
import os
import shutil
import sys
import tempfile
import urllib.parse
from datetime import datetime
from pathlib import Path

from leveldb_read import read_db

SRC = Path(os.environ["APPDATA"]) / "legends-of-idleon" / "Local Storage" / "leveldb"
OUT_DIR = Path(__file__).with_name("save")


# ------------------------------------------------------------------ Haxe unserializer
class HaxeReader:
    def __init__(self, s: str):
        self.s, self.i = s, 0
        self.strings, self.cache = [], []

    def _num(self):
        j = self.i
        if self.s[j] in "+-":
            j += 1
        while j < len(self.s) and (self.s[j].isdigit() or self.s[j] in ".eE+-"):
            if self.s[j] in "+-" and self.s[j - 1] not in "eE":
                break
            j += 1
        tok, self.i = self.s[self.i:j], j
        return tok

    def _int(self):
        return int(self._num())

    def _str_body(self):
        n = self._int()
        assert self.s[self.i] == ":", f"bad string at {self.i}"
        self.i += 1
        raw = self.s[self.i:self.i + n]
        self.i += n
        return urllib.parse.unquote(raw)

    def _fields(self, obj, end):
        while self.s[self.i] != end:
            k = self.read()
            obj[str(k)] = self.read()
        self.i += 1
        return obj

    def read(self):
        c = self.s[self.i]
        self.i += 1
        if c == "n": return None
        if c == "t": return True
        if c == "f": return False
        if c == "z": return 0
        if c == "i": return self._int()
        if c == "d":
            v = float(self._num())
            return int(v) if v.is_integer() and abs(v) < 2**53 else v
        if c == "k": return "NaN"
        if c == "m": return "-Infinity"
        if c == "p": return "Infinity"
        if c == "y":
            s = self._str_body()
            self.strings.append(s)
            return s
        if c == "R": return self.strings[self._int()]
        if c == "r": return self.cache[self._int()]
        if c == "o":
            o = {}
            self.cache.append(o)
            return self._fields(o, "g")
        if c in "al":
            arr = []
            self.cache.append(arr)
            while self.s[self.i] != "h":
                if self.s[self.i] == "u":
                    self.i += 1
                    arr.extend([None] * self._int())
                else:
                    arr.append(self.read())
            self.i += 1
            return arr
        if c == "b":  # StringMap
            m = {}
            self.cache.append(m)
            return self._fields(m, "h")
        if c == "q":  # IntMap
            m = {}
            self.cache.append(m)
            while self.s[self.i] == ":":
                self.i += 1
                k = self._int()
                m[str(k)] = self.read()
            self.i += 1
            return m
        if c == "M":  # ObjectMap -> list of pairs
            pairs = []
            self.cache.append(pairs)
            while self.s[self.i] != "h":
                pairs.append([self.read(), self.read()])
            self.i += 1
            return pairs
        if c == "v":  # date
            if self.s[self.i:self.i + 4].isdigit() and self.s[self.i + 4] == "-":
                v = self.s[self.i:self.i + 19]
                self.i += 19
            else:
                v = float(self._num())
            self.cache.append(v)
            return v
        if c == "s":  # bytes (base64) - keep as string
            n = self._int()
            self.i += 1
            v = self.s[self.i:self.i + n]
            self.i += n
            self.cache.append(v)
            return v
        if c == "c":  # class instance
            name = self.read()
            o = {"__class__": name}
            self.cache.append(o)
            return self._fields(o, "g")
        if c in "wj":  # enum
            name = self.read()
            if c == "w":
                ctor = self.read()
            else:
                self.i += 1
                ctor = self._int()
            assert self.s[self.i] == ":"
            self.i += 1
            args = [self.read() for _ in range(self._int())]
            e = {"__enum__": name, "ctor": ctor, "args": args}
            self.cache.append(e)
            return e
        raise ValueError(f"unknown Haxe token {c!r} at {self.i - 1}")


def decode_value(v: bytes) -> str:
    # Chromium localStorage value: first byte 0 = UTF-16LE, 1 = Latin-1
    return v[1:].decode("utf-16-le") if v[0] == 0 else v[1:].decode("latin1")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "leveldb"
        copy.mkdir()
        for f in SRC.iterdir():
            if f.name != "LOCK":
                shutil.copy2(f, copy / f.name)
        db = read_db(copy)

    # the save is the large Haxe-serialized object stored under the game's file:// origin
    candidates = []
    for k, v in db.items():
        if len(v) > 10000:
            text = decode_value(v)
            if text[:1] == "o":
                candidates.append((len(v), k, text))
    if not candidates:
        sys.exit("No save found - log into the game at least once on this PC.")
    _, key, text = max(candidates)

    r = HaxeReader(text)
    save = r.read()
    if r.i != len(text):
        print(f"warning: {len(text) - r.i} trailing characters not decoded")

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"idleon_save_{datetime.now():%Y-%m-%d_%H%M}.json"
    out.write_text(json.dumps(save, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"top-level keys: {len(save)}")
    print(f"full save:      {out}  ({out.stat().st_size / 1e6:.1f} MB)")

    # smaller file without the game's static definition tables (item/monster/dialogue data)
    progress = {k: v for k, v in save.items() if k not in GAME_DATA_KEYS}
    out2 = out.with_name(out.stem + "_progress.json")
    out2.write_text(json.dumps(progress, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"progress only:  {out2}  ({out2.stat().st_size / 1e6:.1f} MB)")


GAME_DATA_KEYS = {"CustomLists", "CustomMaps", "Number2Letter", "NPCdialogue"}


if __name__ == "__main__":
    main()
