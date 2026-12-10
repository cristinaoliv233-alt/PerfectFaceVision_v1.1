import cv2

GREEN = (90, 225, 145)
CYAN = (220, 195, 90)
WHITE = (245, 248, 250)
MUTED = (165, 178, 190)
PANEL = (28, 34, 42)

class Visualizer:
    def __init__(self, config):
        self.config = config

    def draw_face(self, frame, landmarks, face_id, pose=None):
        h, w = frame.shape[:2]
        points = [(int(p.x*w), int(p.y*h)) for p in landmarks]
        if not points:
            return
        x1 = max(0, min(x for x, y in points))
        y1 = max(0, min(y for x, y in points))
        x2 = min(w-1, max(x for x, y in points))
        y2 = min(h-1, max(y for x, y in points))

        if self.config.draw_face_box:
            cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2, cv2.LINE_AA)
            label = f" FACE ID {face_id:02d} "
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .55, 2)
            ly = max(8, y1-th-14)
            cv2.rectangle(frame, (x1, ly), (x1+tw+12, ly+th+10), PANEL, -1)
            cv2.putText(frame, label, (x1+6, ly+th+3),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, GREEN, 2, cv2.LINE_AA)
            c = max(10, min(20, (x2-x1)//5, (y2-y1)//5))
            for px, py, sx, sy in ((x1,y1,1,1),(x2,y1,-1,1),
                                   (x1,y2,1,-1),(x2,y2,-1,-1)):
                cv2.line(frame, (px,py), (px+sx*c,py), WHITE, 3, cv2.LINE_AA)
                cv2.line(frame, (px,py), (px,py+sy*c), WHITE, 3, cv2.LINE_AA)

        if self.config.draw_landmarks:
            for x, y in points:
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(frame, (x,y), 1, CYAN, -1, cv2.LINE_AA)

        if pose:
            text = (f"YAW {pose['yaw']:+.1f}  PITCH {pose['pitch']:+.1f}  "
                    f"ROLL {pose['roll']:+.1f}")
            cv2.putText(frame, text, (x1, min(h-10, y2+22)),
                        cv2.FONT_HERSHEY_SIMPLEX, .43, WHITE, 1, cv2.LINE_AA)

    def draw_hud(self, frame, fps, face_count, track_count):
        if not self.config.draw_hud:
            return
        h, w = frame.shape[:2]
        # Translucent header
        overlay = frame.copy()
        cv2.rectangle(overlay, (14,14), (min(w-14, 440), 88), PANEL, -1)
        cv2.addWeighted(overlay, .84, frame, .16, 0, frame)
        cv2.putText(frame, "PERFECT", (30,47), cv2.FONT_HERSHEY_SIMPLEX,
                    .72, WHITE, 2, cv2.LINE_AA)
        cv2.putText(frame, "FACE VISION", (158,47), cv2.FONT_HERSHEY_SIMPLEX,
                    .72, GREEN, 2, cv2.LINE_AA)
        cv2.circle(frame, (34,69), 4, GREEN, -1, cv2.LINE_AA)
        cv2.putText(frame, "LIVE TRACKING  /  LOCAL PROCESSING", (47,74),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, MUTED, 1, cv2.LINE_AA)

        cards = [("FACES", str(face_count), GREEN),
                 ("FPS", f"{fps:.1f}", CYAN),
                 ("TRACK IDS", str(track_count), WHITE)]
        for i, (title, value, color) in enumerate(cards):
            x = 18 + i*137
            if x+126 >= w:
                break
            cv2.rectangle(frame, (x,102), (x+126,160), PANEL, -1, cv2.LINE_AA)
            cv2.putText(frame, title, (x+10,122), cv2.FONT_HERSHEY_SIMPLEX,
                        .36, MUTED, 1, cv2.LINE_AA)
            cv2.putText(frame, value, (x+10,149), cv2.FONT_HERSHEY_SIMPLEX,
                        .76, color, 2, cv2.LINE_AA)

        cv2.putText(frame,
                    "Q  QUIT   |   Face IDs are temporary tracking labels",
                    (18,h-18), cv2.FONT_HERSHEY_SIMPLEX, .42, WHITE, 1,
                    cv2.LINE_AA)
