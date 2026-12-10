from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

@dataclass
class FaceVisionConfig:
    camera_index: int = 0
    model_path: Path = ROOT / "models" / "face_landmarker.task"
    max_faces: int = 5
    detection_confidence: float = 0.6
    presence_confidence: float = 0.6
    tracking_confidence: float = 0.6
    mirror_camera: bool = True
    draw_landmarks: bool = True
    draw_face_box: bool = True
    draw_hud: bool = True
    camera_width: int = 1280
    camera_height: int = 720
    window_name: str = "PerfectFaceVision | Live Face Tracking"
    max_missed_frames: int = 20
    max_match_distance: float = 0.18
