import math
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
import pyautogui
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# HAND CONTROL 7.0
# ==========================================

CAMERA_INDEX = 0
CAMERA_WIDTH, CAMERA_HEIGHT = 500, 500
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"MediaPipe model not found at: {MODEL_PATH}"
    )

if MODEL_PATH.stat().st_size < 1_000_000:
    raise RuntimeError("Model file is incomplete or corrupted.")

print(f"Model loaded from: {MODEL_PATH}")
print(f"Model size: {MODEL_PATH.stat().st_size:,} bytes")

# MOUSE
SENSITIVITY = 1.35
MIN_CUTOFF = 0.8      # lower = steadier when still
BETA = 0.004          # higher = less lag when moving fast
DEAD_ZONE = 3         # pixels
EDGE_MARGIN = 2       # keeps the hand from triggering PyAutoGUI's failsafe

# How long a pose must be held before it counts (seconds)
HOLD = {"mouse": 0.04, "palm": 0.35, "rock": 0.15, "pinky": 0.80, "up3": 0.20, "down4": 0.20,
        "vol_up": 0.40, "vol_down": 0.40, "none": 0.08}

LABELS = {"mouse": "INDEX - AIR MOUSE", "palm": "FULL PALM - RIGHT CLICK",
          "up3": "3 FINGERS - SCROLL UP", "down4": "4 FINGERS - SCROLL DOWN",
          "vol_up": "THUMBS UP - VOLUME +", "vol_down": "PEACE - VOLUME -",
          "rock": "ROCK SIGN - LEFT CLICK", "pinky": "PINKY - PAUSE/RESUME",
          "none": "GESTURE NOT ACTIVE"}

CLICK_COOLDOWN = 0.45
SCROLL_AMOUNT = 40
SCROLL_INTERVAL = 0.065
VOLUME_INTERVAL = 0.3
VOLUME_STEPS = 2

# WAVE TO QUIT
WAVE_WINDOW = 1.5     # seconds in which the wave must happen
WAVE_SWINGS = 4       # left/right strokes needed
WAVE_MOVE = 0.7       # minimum stroke, in palm widths
STILL_TIME = 0.3      # hand must be this still before a palm click

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0
SCREEN_W, SCREEN_H = pyautogui.size()
cv2.setNumThreads(1)

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
               (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class OneEuroFilter:
    """Heavy smoothing when the hand is still, light smoothing when it moves."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.pos = self.t = self.out = None
        self.vel = (0.0, 0.0)

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def update(self, x, y, t):
        if self.pos is None:
            self.pos, self.t, self.out = (x, y), t, (x, y)
            return self.out
        dt = max(t - self.t, 1e-3)
        self.t = t
        a_d = self._alpha(1.0, dt)
        self.vel = tuple(v + a_d * ((n - p) / dt - v)
                         for v, n, p in zip(self.vel, (x, y), self.pos))
        a = self._alpha(MIN_CUTOFF + BETA * math.hypot(*self.vel), dt)
        self.pos = tuple(p + a * (n - p) for p, n in zip(self.pos, (x, y)))
        if math.dist(self.pos, self.out) >= DEAD_ZONE:
            self.out = self.pos
        return self.out


class CameraStream:
    """Keeps only the newest frame and hands each frame out once."""

    def __init__(self, camera):
        self.camera = camera
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ok, frame = self.camera.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame
                self.frame_id += 1

    def read(self, last_id):
        with self.lock:
            if self.frame_id == last_id:
                return last_id, None
            return self.frame_id, self.frame.copy()

    def stop(self):
        self.running = False
        self.thread.join(timeout=2)
        if not self.thread.is_alive():
            self.camera.release()


class GestureReader:
    def __init__(self):
        self.reset()

    def reset(self):
        self.thumb_out = False
        self.candidate = self.active = "none"
        self.since = 0.0

    def classify(self, p):
        palm = math.dist(p[5], p[17])
        if palm < 1:
            return "none"

        # Distance from the wrist works even when the hand is tilted.
        index, middle, ring, pinky = (
            math.dist(p[0], p[tip]) > math.dist(p[0], p[tip - 2]) * 1.1
            for tip in (8, 12, 16, 20))

        # Two thresholds stop the thumb flickering between in and out.
        ratio = math.dist(p[4], p[5]) / palm
        self.thumb_out = ratio > (0.60 if self.thumb_out else 0.75)

        if index and middle and ring:
            if not pinky:
                return "up3"
            return "palm" if self.thumb_out else "down4"
        if index and middle and not ring and not pinky:
            return "vol_down"
        if index and pinky and not (middle or ring):
            return "rock"
        if pinky and not (index or middle or ring):
            return "pinky"
        if index and not (middle or ring or pinky):
            return "mouse"
        if not (index or middle or ring or pinky):
            thumb_high = (p[4][1] < p[3][1] < p[2][1]
                          and p[4][1] < p[5][1] - 0.5 * palm)
            if thumb_high and self.thumb_out:
                return "vol_up"
        return "none"

    def update(self, raw, now):
        if raw != self.candidate:
            self.candidate, self.since = raw, now
        changed = (self.candidate != self.active
                   and now - self.since >= HOLD[self.candidate])
        if changed:
            self.active = self.candidate
        # Act only while the pose on camera matches the confirmed one.
        return (self.active if raw == self.active else None), changed


def count_swings(xs, min_move):
    """Counts side-to-side strokes in a list of x positions."""
    pivot, direction, swings = xs[0], 0, 0
    for x in xs:
        d = x - pivot
        if direction * d > 0:
            pivot = x
        elif abs(d) >= min_move:
            direction, pivot = (1 if d > 0 else -1), x
            swings += 1
    return swings


def move_mouse(tip, width, height, mouse_filter, now):
    nx = (tip[0] / width - 0.5) * SENSITIVITY + 0.5
    ny = (tip[1] / height - 0.5) * SENSITIVITY + 0.5
    x = min(max(nx * SCREEN_W, EDGE_MARGIN), SCREEN_W - 1 - EDGE_MARGIN)
    y = min(max(ny * SCREEN_H, EDGE_MARGIN), SCREEN_H - 1 - EDGE_MARGIN)
    x, y = mouse_filter.update(x, y, now)
    pyautogui.moveTo(int(x), int(y))


def draw_hand(frame, points):
    pts = [(int(x), int(y)) for x, y in points]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 180, 0), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (0, 255, 100), -1)


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam!")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5)

    print("INDEX: mouse | ROCK: left click | PALM: right click | 3: scroll up | 4: scroll down")
    print("THUMBS UP: volume + | PEACE: volume -")
    print("PINKY (hold): pause/resume | WAVE: quit | Q: quit")

    with vision.HandLandmarker.create_from_options(options) as detector:
        camera = CameraStream(open_camera())
        try:
            run(detector, camera)
        except pyautogui.FailSafeException:
            print("Failsafe: pointer moved to a screen corner. Stopping.")
        finally:
            camera.stop()
            cv2.destroyAllWindows()


def run(detector, camera):
    mouse_filter, gestures = OneEuroFilter(), GestureReader()
    start = fps_time = last_frame = time.monotonic()
    frame_id, frames, fps, last_timestamp = 0, 0, 0.0, -1
    last_click = last_scroll = last_volume = last_mouse = 0.0
    paused = clicked = False
    wave = []  # (time, x) of the middle fingertip while the hand is open

    while True:
        frame_id, frame = camera.read(frame_id)
        now = time.monotonic()

        if frame is None:
            if now - last_frame > 3:
                print("Camera stopped sending frames.")
                return
            if cv2.waitKey(5) & 0xFF == ord("q"):
                return
            continue
        last_frame = now

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        last_timestamp = max(int((now - start) * 1000), last_timestamp + 1)
        result = detector.detect_for_video(image, last_timestamp)

        frames += 1
        if now - fps_time >= 1:
            fps, frames, fps_time = frames / (now - fps_time), 0, now

        label = "NO HAND DETECTED"
        wave = [(t, x) for t, x in wave if now - t <= WAVE_WINDOW]

        if result.hand_landmarks:
            points = [(lm.x * width, lm.y * height)
                      for lm in result.hand_landmarks[0]]
            draw_hand(frame, points)
            gesture, changed = gestures.update(gestures.classify(points), now)
            label = LABELS.get(gesture, "HOLD STILL...")

            palm = math.dist(points[5], points[17])
            if gestures.candidate in ("palm", "down4"):
                wave.append((now, points[12][0]))
            if wave and count_swings([x for _, x in wave],
                                     WAVE_MOVE * palm) >= WAVE_SWINGS:
                print("Wave detected. Goodbye!")
                return
            recent = [x for t, x in wave if now - t <= STILL_TIME]
            moving = bool(recent) and max(recent) - min(recent) > 0.3 * palm
            if gesture != "palm":
                clicked = False

            if gesture == "pinky":
                if changed:
                    paused = not paused
            elif moving and gesture in ("palm", "down4"):
                label = "WAVING..."
            elif paused:
                pass
            elif gesture == "mouse":
                if now - last_mouse > 0.15:
                    mouse_filter.reset()
                last_mouse = now
                move_mouse(points[8], width, height, mouse_filter, now)
            elif gesture == "palm":
                if not clicked and now - last_click >= CLICK_COOLDOWN:
                    pyautogui.rightClick()
                    last_click, clicked = now, True
            elif gesture == "rock":
                if changed and now - last_click >= CLICK_COOLDOWN:
                    pyautogui.click()
                    last_click = now
            elif gesture in ("up3", "down4"):
                if now - last_scroll >= SCROLL_INTERVAL:
                    pyautogui.scroll(SCROLL_AMOUNT if gesture == "up3"
                                     else -SCROLL_AMOUNT)
                    last_scroll = now
            elif gesture in ("vol_up", "vol_down"):
                if now - last_volume >= VOLUME_INTERVAL:
                    key = "volumeup" if gesture == "vol_up" else "volumedown"
                    pyautogui.press(key, presses=VOLUME_STEPS)
                    last_volume = now
        else:
            gestures.reset()

        if paused:
            label = "PAUSED"
        for text, y, color in ((label, 30, (0, 255, 0)),
                               (f"FPS: {fps:.1f}", 60, (255, 255, 0)),
                               ("P = PAUSE  Q = QUIT", height - 10, (255, 255, 255))):
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 1)
        cv2.imshow("HAND CONTROL 7.0", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return
        if key == ord("p"):
            paused = not paused


if __name__ == "__main__":
    main()