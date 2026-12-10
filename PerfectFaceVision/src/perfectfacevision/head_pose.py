import cv2
import numpy as np

class HeadPose:
    @staticmethod
    def estimate(matrix):
        if matrix is None:
            return None
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (4, 4):
            return None
        pitch, yaw, roll = cv2.RQDecomp3x3(matrix[:3, :3])[0]
        return {"pitch": float(pitch), "yaw": float(yaw), "roll": float(roll)}
