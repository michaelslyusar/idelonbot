"""
Left-clicks at the current mouse position every second.

Usage
  python auto_click.py              click every 1 s
  python auto_click.py --every 0.5  click every 0.5 s

Hotkeys:  F8 = pause / resume,  Esc = quit
Starts after a 3 second countdown so you can move the mouse into place.
"""
import argparse
import ctypes
import sys
import threading
import time

from pynput import keyboard, mouse

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--every", type=float, default=1.0, help="seconds between clicks (default 1)")
    p.add_argument("--control", action="store_true",
                   help="read 'every <seconds>' lines from stdin to change speed live (used by the launcher UI)")
    a = p.parse_args()

    paused = threading.Event()
    quit_ = threading.Event()
    every = [max(0.01, a.every)]
    wake = threading.Event()  # interrupts the wait between clicks

    if a.control:
        def read_stdin():
            for line in sys.stdin:
                parts = line.split()
                if len(parts) == 2 and parts[0] == "every":
                    try:
                        every[0] = max(0.01, float(parts[1]))
                        print(f"speed: every {every[0]:.2f}s", flush=True)
                        wake.set()
                    except ValueError:
                        pass
            quit_.set()  # launcher closed the pipe
            wake.set()

        threading.Thread(target=read_stdin, daemon=True).start()

    def on_press(k):
        if k == keyboard.Key.f8:
            if paused.is_set():
                paused.clear()
                print("RUNNING")
            else:
                paused.set()
                print("PAUSED")
        elif k == keyboard.Key.esc:
            quit_.set()
            wake.set()
            return False

    keyboard.Listener(on_press=on_press).start()
    for i in (3, 2, 1):
        print(f"starting in {i}...  (F8 pause/resume, Esc quit)")
        if quit_.wait(1):
            return
    print(f"RUNNING - clicking every {every[0]}s", flush=True)

    m = mouse.Controller()
    n = 0
    next_t = last = time.perf_counter()
    while not quit_.is_set():
        now = time.perf_counter()
        if now < next_t:
            wake.wait(next_t - now)
            if wake.is_set():  # speed changed: reschedule from the last click
                wake.clear()
                next_t = last + every[0]
            continue
        if not paused.is_set():
            m.click(mouse.Button.left)
            n += 1
            print(f"\rclicks: {n}", end="", flush=True)
        last = now
        next_t += every[0]
        if next_t < now:
            next_t = now + every[0]  # fell behind: don't burst-click to catch up
    print("\nstopped")


if __name__ == "__main__":
    main()
