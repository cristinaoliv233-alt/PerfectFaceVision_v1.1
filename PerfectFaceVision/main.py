import time
import cv2

from src.perfectfacevision.config import FaceVisionConfig
from src.perfectfacevision.face_detector import FaceDetector
from src.perfectfacevision.face_landmarks import FaceLandmarks
from src.perfectfacevision.face_tracker import FaceTracker
from src.perfectfacevision.fps_counter import FPSCounter
from src.perfectfacevision.head_pose import HeadPose
from src.perfectfacevision.visualizer import Visualizer


def main():
    config = FaceVisionConfig()
    camera = cv2.VideoCapture(config.camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError("Não foi possível abrir a webcam. Verifica a ligação.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera_height)

    detector = None
    try:
        detector = FaceDetector(config)
        visualizer = Visualizer(config)
        tracker = FaceTracker(config.max_missed_frames,
                              config.max_match_distance)
        fps_counter = FPSCounter()
        print("PerfectFaceVision v1.1 iniciado. Pressiona Q para sair.")

        while True:
            ok, frame = camera.read()
            if not ok:
                print("Falha ao capturar frame.")
                break
            if config.mirror_camera:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp = time.monotonic_ns() // 1_000_000
            result = detector.detect(rgb, timestamp)
            faces = result.face_landmarks
            matrices = result.facial_transformation_matrixes or []
            h, w = frame.shape[:2]

            valid_indices, boxes = [], []
            for i, landmarks in enumerate(faces):
                pts = FaceLandmarks.to_pixels(landmarks, w, h)
                box = FaceLandmarks.get_bounding_box(pts, w, h)
                if box is not None:
                    valid_indices.append(i)
                    boxes.append(box)

            ids = tracker.update(boxes, w, h)
            id_by_face = dict(zip(valid_indices, ids))

            for i, landmarks in enumerate(faces):
                pose = HeadPose.estimate(matrices[i] if i < len(matrices) else None)
                visualizer.draw_face(frame, landmarks, id_by_face[i], pose)

            fps = fps_counter.update()
            visualizer.draw_hud(frame, fps, len(faces), len(ids))
            cv2.imshow(config.window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if detector is not None:
            detector.close()
        camera.release()
        cv2.destroyAllWindows()
        print("PerfectFaceVision encerrado.")


if __name__ == "__main__":
    main()
