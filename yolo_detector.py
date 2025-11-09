import numpy as np
import cv2
import sys

class YoloDetector:
    def __init__(self, backend_preference=None):
      
        self.model = None
        self.backend = None
       
        try:
            from ultralytics import YOLO
            self.model = YOLO("yolov8n.pt")
            self.backend = "ultralytics"
            return
        except Exception as e:
            print(e)

        try:
            import torch
            self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
            self.backend = "yolov5"
            return
        except Exception as e:
            print(e)

        raise RuntimeError()

    def detect_people(self, frame):
       
        if self.backend == "ultralytics":
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.model.predict(source=rgb, imgsz=640, verbose=False)
            boxes = []
            for r in results:
                for det in r.boxes:
                    cls = int(det.cls.cpu().numpy())
                    conf = float(det.conf.cpu().numpy())
                    if cls == 0:  # person
                        xyxy = det.xyxy.cpu().numpy().reshape(-1)[:4].astype(int)
                        boxes.append([int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]), conf])
            return boxes

        elif self.backend == "yolov5":
            results = self.model(frame)
            preds = results.xyxy[0].cpu().numpy()
            boxes = []
            for *xyxy, conf, cls in preds:
                if int(cls) == 0:
                    x1,y1,x2,y2 = map(int, xyxy)
                    boxes.append([x1,y1,x2,y2,float(conf)])
            return boxes
        else:
            return []
