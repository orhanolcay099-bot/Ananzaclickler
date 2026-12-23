import ctypes
import threading
import time
import tkinter as tk
import cv2
import mss
import numpy as np
from pynput import keyboard

user32 = ctypes.windll.user32
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


def enable_dpi_awareness():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def win32_click(x: int, y: int, hold_s: float = 0.025):
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.015)
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    time.sleep(hold_s)
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


class RegionSelector:
    """F1 ile acilan tam ekran surukle-birak ROI secici."""

    def __init__(self):
        self.region = None

    def select(self):
        result = {"region": None}
        done = threading.Event()

        def run_tk():
            root = tk.Tk()
            root.attributes("-fullscreen", True)
            root.attributes("-topmost", True)
            root.attributes("-alpha", 0.25)
            root.configure(bg="black")

            canvas = tk.Canvas(root, cursor="cross", bg="black", highlightthickness=0)
            canvas.pack(fill=tk.BOTH, expand=True)

            start = {"x": 0, "y": 0}
            rect_id = None

            def on_press(event):
                nonlocal rect_id
                start["x"], start["y"] = event.x_root, event.y_root
                if rect_id:
                    canvas.delete(rect_id)
                rect_id = canvas.create_rectangle(
                    event.x, event.y, event.x, event.y, outline="#00FF00", width=2
                )

            def on_drag(event):
                if rect_id:
                    canvas.coords(rect_id, start["x"], start["y"], event.x_root, event.y_root)

            def on_release(event):
                x1, y1 = start["x"], start["y"]
                x2, y2 = event.x_root, event.y_root
                left, top = min(x1, x2), min(y1, y2)
                width, height = abs(x2 - x1), abs(y2 - y1)
                if width >= 20 and height >= 20:
                    result["region"] = {
                        "left": int(left),
                        "top": int(top),
                        "width": int(width),
                        "height": int(height),
                    }
                root.destroy()
                done.set()

            def on_escape(_event):
                root.destroy()
                done.set()

            canvas.bind("<ButtonPress-1>", on_press)
            canvas.bind("<B1-Motion>", on_drag)
            canvas.bind("<ButtonRelease-1>", on_release)
            root.bind("<Escape>", on_escape)
            root.mainloop()

        t = threading.Thread(target=run_tk, daemon=True)
        t.start()
        done.wait()
        self.region = result["region"]
        return self.region


class CircleClicker:
    def __init__(self):
        self.selector = RegionSelector()
        self.region = None
        self.running = False
        self.stop_event = threading.Event()
        self.lock = threading.Lock()

        # Hedef yaricap araligi (piksel)
        self.min_radius = 12
        self.max_radius = 48

        # Ayni hedefe spam engeli
        self.dedup_radius = 18
        self.stale_timeout = 0.25      # Bu sure gorunmezse kaybolup tekrar geldi sayilir
        self.min_reclick_gap = 0.35    # Ayni bolgeye minimum yeniden tiklama araligi (sn)
        self.hold_s = 0.025
        self.active_targets = {}

        self.loop_thread = threading.Thread(target=self._scan_loop, daemon=True)
        self.loop_thread.start()

    def pick_region(self):
        was_running = self.running
        self.running = False
        print("[F1] Bolge secme acildi (ESC ile iptal)...")
        reg = self.selector.select()
        if reg:
            with self.lock:
                self.region = reg
                self.active_targets.clear()
            print(f"[OK] Bolge secildi: {reg}")
        else:
            print("[!] Bolge secilmedi.")
        self.running = was_running

    def toggle_running(self):
        with self.lock:
            if not self.region:
                print("[!] Once F1 ile bir bolge sec.")
                return
            self.running = not self.running
            print(f"[F2] Tarama: {'ACIK' if self.running else 'KAPALI'}")

    def stop(self):
        self.running = False
        self.stop_event.set()

    def _detect_circles(self, bgr_frame):
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(20, self.min_radius * 2),
            param1=110,
            param2=28,
            minRadius=self.min_radius,
            maxRadius=self.max_radius,
        )

        candidates = []
        if circles is None:
            return candidates

        h, w = gray.shape
        for cx, cy, r in circles[0]:
            cx_i, cy_i, r_i = int(round(cx)), int(round(cy)), int(round(r))
            if r_i < self.min_radius or r_i > self.max_radius:
                continue

            x0, y0 = max(0, cx_i - r_i), max(0, cy_i - r_i)
            x1, y1 = min(w, cx_i + r_i), min(h, cy_i + r_i)
            if x1 - x0 < 10 or y1 - y0 < 10:
                continue

            patch = blurred[y0:y1, x0:x1]
            edges = cv2.Canny(patch, 60, 160)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            circular_ok = False
            for cnt in contours:
                area = cv2.contourArea(cnt)
                perim = cv2.arcLength(cnt, True)
                if perim <= 1e-5:
                    continue
                circularity = 4.0 * np.pi * area / (perim * perim)
                if area >= 60 and circularity >= 0.55:
                    circular_ok = True
                    break

            if circular_ok:
                candidates.append((cx_i, cy_i, r_i))

        return candidates

    def _find_matching_target(self, x: int, y: int):
        best_key = None
        best_dist = float("inf")
        for key, info in self.active_targets.items():
            dist = np.hypot(x - info["x"], y - info["y"])
            if dist <= self.dedup_radius and dist < best_dist:
                best_dist = dist
                best_key = key
        return best_key

    def _scan_loop(self):
        with mss.mss() as sct:
            while not self.stop_event.is_set():
                with self.lock:
                    running = self.running
                    region = dict(self.region) if self.region else None

                if not running or not region:
                    time.sleep(0.02)
                    continue

                now = time.monotonic()

                stale_keys = [
                    k
                    for k, v in self.active_targets.items()
                    if (now - v["last_seen"] > self.stale_timeout)
                    and (now - v["clicked_at"] > self.min_reclick_gap)
                ]
                for k in stale_keys:
                    del self.active_targets[k]

                raw = np.array(sct.grab(region))
                bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
                targets = self._detect_circles(bgr)

                for cx, cy, _r in targets:
                    screen_x = region["left"] + cx
                    screen_y = region["top"] + cy

                    match_key = self._find_matching_target(screen_x, screen_y)
                    if match_key is not None:
                        self.active_targets[match_key]["last_seen"] = now
                        self.active_targets[match_key]["x"] = screen_x
                        self.active_targets[match_key]["y"] = screen_y
                        continue

                    win32_click(screen_x, screen_y, hold_s=self.hold_s)

                    key = f"{screen_x // 8}_{screen_y // 8}_{int(now * 1000)}"
                    self.active_targets[key] = {
                        "x": screen_x,
                        "y": screen_y,
                        "last_seen": now,
                        "clicked_at": now,
                    }

                time.sleep(0.015)


def main():
    enable_dpi_awareness()
    app = CircleClicker()
    print("Kontroller: [F1] Bolge Sec | [F2] Baslat/Durdur | [F3] Cikis")

    def on_press(key):
        if key == keyboard.Key.f1:
            threading.Thread(target=app.pick_region, daemon=True).start()
        elif key == keyboard.Key.f2:
            app.toggle_running()
        elif key == keyboard.Key.f3:
            print("[F3] Cikiliyor...")
            app.stop()
            return False

    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()


if __name__ == "__main__":
    main()
