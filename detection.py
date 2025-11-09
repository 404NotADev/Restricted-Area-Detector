import cv2
import json
import time
import numpy as np
from ultralytics import YOLO

video_path = "ссылка на видео"
zones_file = "zones.json"

model = YOLO("yolov8n.pt")

with open(zones_file) as f:
    zones = [np.array(z["polygon"], np.int32) for z in json.load(f)]


cap = cv2.VideoCapture(video_path)


alarm = False
alarm_start = None


while True:
    ret, frame = cap.read()
    if not ret:
        break


    res = model(frame, verbose=False)[0]
    people = []

    for box in res.boxes:
        if int(box.cls[0]) == 0:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cx, cy = (x1+x2)//2, (y1+y2)//2
            people.append(((x1, y1, x2, y2),(cx, cy)))

    in_zone = False
    for bbox, center in people:
        person_in_zone = False
        for zone in zones:
            if cv2.pointPolygonTest(zone, center, False) >= 0:
                in_zone = True
                break
        color = (0,0,255) if in_zone else (0,255,0)

        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, center, 3, color, -1)

    now = time.time()
    if in_zone:
        alarm = True
        alarm_start = None
    else:
        if alarm and alarm_start is None:
            alarm_start = now
        if alarm_start and now - alarm_start >= 3:
            alarm = False
            alarm_start = None
    
    for zone in zones:
        overlay = frame.copy()
        cv2.polylines(frame, [zone], True, (0,255,255), 2)
        cv2.fillPoly(overlay, [zone], (0,255,255))
        cv2.addWeighted(overlay,0.2, frame, 0.8, 0, frame)
    if alarm:
        cv2.putText(frame, "ALARM!", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
    cv2.imshow("result", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()