"""
Control panel for chop_bot.py and auto_click.py.

    python launcher.py      (or double-click launcher.pyw)
"""
import ctypes
import json
import queue
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk

HERE = Path(__file__).resolve().parent
PY = sys.executable.replace("pythonw.exe", "python.exe")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def saved_lead():
    """Last auto-tuned lead from chop_config.json, or 40 ms."""
    try:
        return round(json.loads((HERE / "chop_config.json").read_text()).get("lead_ms", 40))
    except (OSError, ValueError):
        return 40


class Script:
    """One child process with its output streamed into a queue."""

    def __init__(self, name, out: queue.Queue):
        self.name, self.out, self.proc = name, out, None

    @property
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, args):
        if self.running:
            return
        self.proc = subprocess.Popen(
            [PY, "-u", *args], cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, creationflags=NO_WINDOW,
        )
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    def _pump(self, proc):
        buf = ""
        while True:
            ch = proc.stdout.read(1)
            if not ch:
                break
            if ch in "\r\n":
                if buf:
                    self.out.put((self.name, buf))
                buf = ""
            else:
                buf += ch
        if buf:
            self.out.put((self.name, buf))
        self.out.put((self.name, None))  # exited

    def send(self, line):
        if self.running:
            try:
                self.proc.stdin.write(line + "\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def stop(self):
        if self.running:
            self.proc.terminate()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Idleon Bots")
        self.minsize(460, 420)
        self.q = queue.Queue()
        self.chop = Script("chop", self.q)
        self.click = Script("click", self.q)
        self.fish = Script("fish", self.q)
        self.hoops = Script("hoops", self.q)
        self.darts = Script("darts", self.q)
        pad = dict(padx=10, pady=6)

        # --- chop bot ---------------------------------------------------
        f = ttk.LabelFrame(self, text="Chopping bot")
        f.pack(fill="x", **pad)
        self.chop_btn = ttk.Button(f, text="Start", width=10, command=self.toggle_chop)
        self.chop_btn.grid(row=0, column=0, **pad)
        ttk.Button(f, text="Recalibrate", command=lambda: self.toggle_chop(recal=True)).grid(row=0, column=1, **pad)
        ttk.Label(f, text="Lead (ms):").grid(row=0, column=2, sticky="e")
        self.lead = tk.IntVar(value=saved_lead())
        ttk.Spinbox(f, from_=0, to=150, increment=5, width=5, textvariable=self.lead).grid(row=0, column=3, **pad)
        self.auto_lead = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Auto", variable=self.auto_lead).grid(row=0, column=4, padx=(0, 10))
        self.chop_status = ttk.Label(f, text="stopped", foreground="gray")
        self.chop_status.grid(row=1, column=0, columnspan=5, sticky="w", padx=10, pady=(0, 6))

        # --- fishing ----------------------------------------------------
        f = ttk.LabelFrame(self, text="Fishing minigame")
        f.pack(fill="x", **pad)
        self.fish_play_btn = ttk.Button(f, text="Start", width=10, command=lambda: self.toggle_fish(play=True))
        self.fish_play_btn.grid(row=0, column=0, **pad)
        self.fish_btn = ttk.Button(f, text="Calibrate", width=10, command=lambda: self.toggle_fish(play=False))
        self.fish_btn.grid(row=0, column=1, **pad)
        self.safe_throws = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Safe throws", variable=self.safe_throws).grid(row=0, column=2, padx=(0, 10))
        ttk.Label(f, text="(throw somewhere safe when no fish can be hit)",
                  foreground="gray").grid(row=0, column=3, sticky="w")
        self.fish_status = ttk.Label(f, text="stopped", foreground="gray")
        self.fish_status.grid(row=1, column=0, columnspan=4, sticky="w", padx=10, pady=(0, 6))

        # --- basketball ------------------------------------------------
        f = ttk.LabelFrame(self, text="Basketball minigame (Swishy Hoops)")
        f.pack(fill="x", **pad)
        self.hoops_btn = ttk.Button(f, text="Watch", width=10, command=lambda: self.toggle_hoops("--watch"))
        self.hoops_btn.grid(row=0, column=0, **pad)
        self.hoops_cal_btn = ttk.Button(f, text="Calibrate", width=10, command=lambda: self.toggle_hoops("--calibrate"))
        self.hoops_cal_btn.grid(row=0, column=1, **pad)
        self.hoops_play_btn = ttk.Button(f, text="Start", width=10, command=lambda: self.toggle_hoops("--play"))
        self.hoops_play_btn.grid(row=0, column=2, **pad)
        ttk.Button(f, text="Analyze last", width=12,
                   command=lambda: self.toggle_hoops("--analyze")).grid(row=0, column=3, **pad)
        self.hoops_free_btn = ttk.Button(f, text="Free-shot calibrate", width=18,
                                         command=lambda: self.toggle_hoops("--free"))
        self.hoops_free_btn.grid(row=0, column=4, **pad)
        ttk.Label(f, text="Calibrate = YOU shoot, it learns. Start = bot shoots, stops after a miss",
                  foreground="gray").grid(row=1, column=0, columnspan=4, sticky="w", padx=10)
        self.hoops_status = ttk.Label(f, text="stopped", foreground="gray")
        self.hoops_status.grid(row=2, column=0, columnspan=4, sticky="w", padx=10, pady=(0, 6))

        # --- darts ------------------------------------------------------
        f = ttk.LabelFrame(self, text="Darts minigame (Throwy Darts)")
        f.pack(fill="x", **pad)
        self.darts_btn = ttk.Button(f, text="Watch", width=10, command=lambda: self.toggle_darts("--watch"))
        self.darts_btn.grid(row=0, column=0, **pad)
        self.darts_cal_btn = ttk.Button(f, text="Calibrate", width=10, command=lambda: self.toggle_darts("--calibrate"))
        self.darts_cal_btn.grid(row=0, column=1, **pad)
        self.darts_play_btn = ttk.Button(f, text="Start", width=10, command=lambda: self.toggle_darts("--play"))
        self.darts_play_btn.grid(row=0, column=2, **pad)
        ttk.Button(f, text="Fit summary", width=12,
                   command=lambda: self.toggle_darts("--fit")).grid(row=0, column=3, **pad)
        ttk.Label(f, text="Calibrate = YOU throw. Start = bot throws for red; every throw (yours or its) trains the model",
                  foreground="gray").grid(row=1, column=0, columnspan=4, sticky="w", padx=10)
        self.darts_status = ttk.Label(f, text="stopped", foreground="gray")
        self.darts_status.grid(row=2, column=0, columnspan=4, sticky="w", padx=10, pady=(0, 6))

        # --- auto clicker -----------------------------------------------
        f = ttk.LabelFrame(self, text="Auto clicker (clicks where the mouse is)")
        f.pack(fill="x", **pad)
        self.click_btn = ttk.Button(f, text="Start", width=10, command=self.toggle_click)
        self.click_btn.grid(row=0, column=0, **pad)
        self.speed = tk.DoubleVar(value=2.2)  # clicks per second
        ttk.Button(f, text="−", width=3, command=lambda: self.nudge(-0.1)).grid(row=0, column=1, pady=6)
        ttk.Scale(f, from_=0.2, to=20, variable=self.speed, command=self.on_speed).grid(
            row=0, column=2, sticky="ew", padx=4, pady=6)
        ttk.Button(f, text="+", width=3, command=lambda: self.nudge(0.1)).grid(row=0, column=3, pady=6)
        f.columnconfigure(2, weight=1)
        self.speed_lbl = ttk.Label(f, width=22)
        self.speed_lbl.grid(row=0, column=4, **pad)
        self.click_status = ttk.Label(f, text="stopped", foreground="gray")
        self.click_status.grid(row=1, column=0, columnspan=5, sticky="w", padx=10, pady=(0, 6))
        self.on_speed()

        # --- progress page ------------------------------------------------
        f = ttk.LabelFrame(self, text="Progress page")
        f.pack(fill="x", **pad)
        ttk.Button(f, text="Open in browser", command=self.open_page).grid(row=0, column=0, **pad)
        ttk.Label(f, text="web/index.html", foreground="gray").grid(row=0, column=1, sticky="w")

        ttk.Label(self, text="Hotkeys while running:  F8 pause / resume   ·   Esc quit",
                  foreground="gray").pack(anchor="w", padx=10)

        # --- output log -------------------------------------------------
        self.log = tk.Text(self, height=12, state="disabled", wrap="word", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True, **pad)

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(50, self.poll)

    # ---------------------------------------------------------------- actions
    def toggle_chop(self, recal=False):
        if self.chop.running:
            self.chop.stop()
            if not recal:
                return
            self.chop.proc.wait()
        args = ["chop_bot.py", "--lead-ms", str(self.lead.get())]
        if not self.auto_lead.get():
            args.append("--no-auto-lead")
        if recal:
            args.append("--recalibrate")
        self.chop.start(args)
        self.chop_btn.config(text="Stop")
        self.chop_status.config(text="running", foreground="green")
        self.write("chop", "started" + (" (calibration)" if recal else ""))

    def toggle_fish(self, play):
        if self.fish.running:
            self.fish.stop()
            return
        args = ["fish_bot.py", "--play" if play else "--calibrate"]
        if play and not self.safe_throws.get():
            args.append("--no-safe-throws")
        self.fish.start(args)
        (self.fish_play_btn if play else self.fish_btn).config(text="Stop")
        self.fish_status.config(text=("fishing" if play else "calibrating") + " - keep the fishing minigame open",
                                foreground="green")
        self.write("fish", "fishing started" if play else "calibration started")

    def toggle_hoops(self, mode):
        if self.hoops.running:
            self.hoops.stop()
            return
        self.hoops.start(["hoops_bot.py", mode])
        btn = {"--watch": self.hoops_btn, "--calibrate": self.hoops_cal_btn, "--play": self.hoops_play_btn,
               "--free": self.hoops_free_btn}.get(mode)
        if btn:
            btn.config(text="Stop")
        text = {"--watch": "watching - don't shoot", "--calibrate": "calibrating - shoot normally, it records every shot",
                "--play": "playing - hands off the mouse", "--analyze": "analysing the last shot",
                "--free": "free-shot calibration - hands off the mouse"}[mode]
        self.hoops_status.config(text=text, foreground="green")
        self.write("hoops", text)

    def toggle_darts(self, mode):
        if self.darts.running:
            self.darts.stop()
            return
        self.darts.start(["darts_bot.py", mode])
        btn = {"--watch": self.darts_btn, "--calibrate": self.darts_cal_btn, "--play": self.darts_play_btn}.get(mode)
        if btn:
            btn.config(text="Stop")
        text = {"--watch": "watching - don't throw", "--calibrate": "calibrating - throw normally, it records every throw",
                "--fit": "summarising the recorded throws", "--play": "playing - hands off the mouse"}[mode]
        self.darts_status.config(text=text, foreground="green")
        self.write("darts", text)

    def toggle_click(self):
        if self.click.running:
            self.click.stop()
            return
        self.click.start(["auto_click.py", "--control", "--every", f"{self.interval():.3f}"])
        self.click_btn.config(text="Stop")
        self.click_status.config(text="starting in 3 s - move the mouse into place", foreground="orange")
        self.write("click", "started")

    def open_page(self):
        page = HERE / "web" / "index.html"
        if not page.exists():
            self.write("page", "web/index.html not found - run build_progress_page.py first")
            return
        webbrowser.open(page.as_uri())
        self.write("page", "opened web/index.html")

    def interval(self):
        return 1.0 / self.speed.get()

    def nudge(self, step):
        self.speed.set(round(min(20, max(0.2, self.speed.get() + step)), 1))
        self.on_speed()

    def on_speed(self, *_):
        cps = self.speed.get()
        self.speed_lbl.config(text=f"{cps:.1f} clicks/s  ({self.interval():.2f} s)")
        self.click.send(f"every {self.interval():.3f}")

    # ---------------------------------------------------------------- output
    def write(self, who, text):
        self.log.config(state="normal")
        self.log.insert("end", f"[{who}] {text}\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def poll(self):
        try:
            while True:
                who, line = self.q.get_nowait()
                status = {"chop": self.chop_status, "click": self.click_status, "fish": self.fish_status,
                          "hoops": self.hoops_status, "darts": self.darts_status}[who]
                btn = {"chop": self.chop_btn, "click": self.click_btn, "fish": self.fish_btn, "hoops": self.hoops_btn,
                       "darts": self.darts_btn}[who]
                if line is None:
                    btn.config(text={"fish": "Calibrate", "hoops": "Watch", "darts": "Watch"}.get(who, "Start"))
                    if who == "darts":
                        self.darts_cal_btn.config(text="Calibrate")
                        self.darts_play_btn.config(text="Start")
                    if who == "hoops":
                        self.hoops_cal_btn.config(text="Calibrate")
                        self.hoops_play_btn.config(text="Start")
                        self.hoops_free_btn.config(text="Free-shot calibrate")
                    if who == "fish":
                        self.fish_play_btn.config(text="Start")
                    status.config(text="stopped", foreground="gray")
                    self.write(who, "stopped")
                elif line.startswith("clicks:"):
                    status.config(text=f"running - {line}", foreground="green")
                elif line.startswith("speed:"):
                    pass
                elif who == "chop" and line.startswith("lead:"):
                    try:  # bot tuned its lead: mirror it so the next Start continues from there
                        self.lead.set(round(float(line.split()[1])))
                    except (IndexError, ValueError):
                        pass
                else:
                    if line.strip() in ("PAUSED", "RUNNING") or line.startswith("RUNNING"):
                        paused = line.strip() == "PAUSED"
                        status.config(text="paused (F8 to resume)" if paused else "running",
                                      foreground="orange" if paused else "green")
                    self.write(who, line)
        except queue.Empty:
            pass
        self.after(50, self.poll)

    def on_close(self):
        self.chop.stop()
        self.click.stop()
        self.fish.stop()
        self.hoops.stop()
        self.darts.stop()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
