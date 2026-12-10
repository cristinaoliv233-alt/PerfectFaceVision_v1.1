from dataclasses import dataclass
from math import hypot

@dataclass
class Track:
    face_id: int
    box: tuple
    center: tuple
    missed: int = 0

class FaceTracker:
    """Temporary frame-to-frame IDs; this is not identity recognition."""
    def __init__(self, max_missed_frames=20, max_match_distance=0.18):
        self.max_missed_frames = max_missed_frames
        self.max_match_distance = max_match_distance
        self.tracks = {}
        self.next_id = 1

    @staticmethod
    def center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @staticmethod
    def iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        iw = max(0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0, min(ay2, by2) - max(ay1, by1))
        inter = iw * ih
        area_a = max(0, ax2-ax1) * max(0, ay2-ay1)
        area_b = max(0, bx2-bx1) * max(0, by2-by1)
        union = area_a + area_b - inter
        return inter / union if union else 0.0

    def update(self, boxes, width, height):
        boxes = [tuple(map(int, b)) for b in boxes]
        centers = [self.center(b) for b in boxes]
        diagonal = max(1.0, hypot(width, height))
        pairs = []
        for fid, track in self.tracks.items():
            for i, (box, center) in enumerate(zip(boxes, centers)):
                distance = hypot(center[0]-track.center[0],
                                 center[1]-track.center[1]) / diagonal
                overlap = self.iou(track.box, box)
                if overlap > 0.01 or distance <= self.max_match_distance:
                    pairs.append((distance + (1-overlap)*0.12, fid, i))
        pairs.sort()
        used_tracks, used_boxes = set(), set()
        ids = [None] * len(boxes)
        for _, fid, i in pairs:
            if fid not in used_tracks and i not in used_boxes:
                used_tracks.add(fid)
                used_boxes.add(i)
                ids[i] = fid

        for i, box in enumerate(boxes):
            if ids[i] is None:
                ids[i] = self.next_id
                self.next_id += 1
            self.tracks[ids[i]] = Track(ids[i], box, centers[i], 0)

        for fid in list(self.tracks):
            if fid not in ids:
                self.tracks[fid].missed += 1
                if self.tracks[fid].missed > self.max_missed_frames:
                    del self.tracks[fid]
        return ids
