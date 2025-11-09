import cv2
import json
import os
import numpy as np

class ZoneManager:
    def __init__(self, zone_file="restricted_zones.json"):
        self.zone_file = zone_file
        self.zones = []
        self.load()

    def load(self):
        if not os.path.exists(self.zone_file):
            self.zones = []
            return

        try:
            with open(self.zone_file, "r") as f:
                data = f.read().strip()
                if not data:
                    self.zones = []
                    return
                self.zones = json.loads(data)
        except Exception as e:
            self.zones = []

    def draw_zones(self, frame, color=(0, 0, 255), alpha=0.3):
        if not self.zones:
            return frame

        overlay = frame.copy()
        for poly in self.zones:
            pts = np.array(poly, np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [pts], True, color, 2)
            cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        return frame

    def bbox_center_in_zones(self, bbox):
        x1, y1, x2, y2 = bbox
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        for zone in self.zones:
            pts = np.array(zone, np.int32)
            inside = cv2.pointPolygonTest(pts, (cx, cy), False)
            if inside >= 0:
                return True
        return False
