import cv2
import time
import numpy as np
from yolo_detector import YoloDetector
from zone_manager import ZoneManager
import argparse
import os

def draw_text_alarm(frame, text="ALARM!", pos=(20,50)):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0,0,255), thickness=4)

def main(video_path, zone_file="restricted_zones.json", show=True, save_out=False):
    if not os.path.exists(video_path):
        raise SystemExit("видео не найдено " + video_path)
    zm = ZoneManager(zone_file)
    detector = YoloDetector()

    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    out_writer = None
    if save_out:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter('out.mp4', fourcc, fps, (w,h))

    alarm_active = False
    last_inside_time = None  
    alarm_cooldown = 3.0     

    while True:
        ret, frame = cap.read()
        if not ret:
            break   
        boxes = detector.detect_people(frame) 
        for b in boxes:
            x1,y1,x2,y2,_ = b
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cx = int((x1+x2)/2)
            cy = int((y1+y2)/2)
            cv2.circle(frame, (cx,cy), 3, (255,0,0), -1)

        display = frame.copy()
        if len(zm.zones) > 0:
            overlay = display.copy()
            for poly in zm.zones:
                pts = np.array(poly, np.int32).reshape((-1,1,2))
                cv2.polylines(overlay, [pts], True, (0,0,255), 2)
                cv2.fillPoly(overlay, [pts], (0,0,255))
            alpha = 0.25
            cv2.addWeighted(overlay, alpha, display, 1-alpha, 0, display)

        any_inside = False
        for b in boxes:
            x1,y1,x2,y2,_ = b
            if zm.bbox_center_in_zones([x1,y1,x2,y2]):
                any_inside = True
                cv2.rectangle(display, (x1,y1), (x2,y2), (0,0,255), 3)
        now = time.time()
        if any_inside:
            alarm_active = True
            last_inside_time = now
        else:
            if alarm_active and last_inside_time is not None:
                if (now - last_inside_time) > alarm_cooldown:
                    alarm_active = False

        if alarm_active:
            draw_text_alarm(display, "ALARM!", pos=(30,50))

        cv2.putText(display, f"Zones: {len(zm.zones)}", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200),1)

        if show:
            cv2.imshow("Detection", display)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break

        if out_writer:
            out_writer.write(display)

    cap.release()
    if out_writer:
        out_writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("--zones", default="restricted_zones.json", help="zones json path")
    parser.add_argument("--save", action="store_true", help="save output to out_with_zones.mp4")
    args = parser.parse_args()
    main(args.video, args.zones, show=True, save_out=args.save)
