import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class FaceDetector:
    def __init__(self, config):
        if not config.model_path.is_file():
            raise FileNotFoundError(
                f"Modelo não encontrado: {config.model_path}. "
                "Coloca face_landmarker.task na pasta models/."
            )
        base = python.BaseOptions(model_asset_path=str(config.model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=config.max_faces,
            min_face_detection_confidence=config.detection_confidence,
            min_face_presence_confidence=config.presence_confidence,
            min_tracking_confidence=config.tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_rgb, timestamp_ms):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        return self.detector.detect_for_video(image, timestamp_ms)

    def close(self):
        self.detector.close()
