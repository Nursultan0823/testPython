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
            print(f" Ошибка загрузки зон:"+e)
            self.zones = []

    def save(self):
        with open(self.zone_file, "w") as f:
            json.dump(self.zones, f, indent=2)
        print(f"Зоны сохранены в"+ self.zone_file)

    def edit_zones(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Не удалось открыть видео:", video_path)
            return

        ret, frame = cap.read()
        cap.release()
        if not ret:
            print("Не удалось прочитать первый кадр.")
            return

        temp_frame = frame.copy()
        current_points = []
        drawing = False

        def mouse_callback(event, x, y, flags, param):
            nonlocal current_points, drawing, temp_frame
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
                current_points.append((x, y))
                if len(current_points) > 1:
                    cv2.line(temp_frame, current_points[-2], current_points[-1], (0, 0, 255), 2)
                    cv2.imshow("Разметка зон", temp_frame)

            elif event == cv2.EVENT_RBUTTONDOWN:
                if len(current_points) >= 2:
                    self.zones.append(current_points.copy())
                    print(f"Добавлена линия с {len(current_points)} точками")
                current_points = []
                drawing = False
                self._draw_all_zones(temp_frame)
                cv2.imshow("Разметка зон", temp_frame)

        cv2.namedWindow("Разметка зон", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Разметка зон", 1280, 720)
        self._draw_all_zones(temp_frame)
        cv2.imshow("Разметка зон", temp_frame)
        cv2.setMouseCallback("Разметка зон", mouse_callback)

        print("ЛКМ — добавление точек линии, ПКМ — завершить линию, ESC — выход, S — сохранить, C — очистить всё")

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key in (ord('s'), ord('S')):
                self.save()
                print("[INFO] Зоны сохранены.")
            elif key == ord('c'):
                self.zones = []
                temp_frame = frame.copy()
                cv2.imshow("Разметка зон", temp_frame)
                print("Все зоны очищены.")

        cv2.destroyAllWindows()

    def _draw_all_zones(self, img):
        for zone in self.zones:
            pts = np.array(zone, np.int32)
            for i in range(1, len(pts)):
                cv2.line(img, tuple(pts[i-1]), tuple(pts[i]), (0, 0, 255), 2)

    def bbox_center_in_zones(self, bbox):
      
        x1, y1, x2, y2 = bbox
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        for zone in self.zones:
            pts = np.array(zone, np.int32)
            for i in range(1, len(pts)):
                p1 = pts[i-1]
                p2 = pts[i]
                dist = self._point_to_line_distance((cx, cy), p1, p2)
                if dist < 10: 
                    return True
        return False

    def _point_to_line_distance(self, point, p1, p2):
        x0, y0 = point
        x1, y1 = p1
        x2, y2 = p2
        num = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2*y1 - y2*x1)
        den = ((y2 - y1)**2 + (x2 - x1)**2)**0.5
        return num / den if den != 0 else float('inf')
