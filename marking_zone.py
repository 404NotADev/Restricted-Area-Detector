import cv2
import json
import numpy as np


video = "ссылка на видео"
output_to = "zones.json"

mark = []
zones = []

def mouse(event, x,y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        mark.append((x,y))


cap = cv2.VideoCapture(video)
ok, frame = cap.read()
cap.release()

cv2.namedWindow("frame")
cv2.setMouseCallback("frame",mouse)


while True:
    img = frame.copy()
    
    for zone in zones:
        pts = np.array(zone, np.int32)
        cv2.polylines(img, [pts], True, (0,255,255), 2)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], (0,255,255))
        cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)

    if mark:
        for m in mark:
            cv2.circle(img, m, 3, (0,0,255), -1)
        if len(mark) > 1:
            cv2.polylines(img,[np.array(mark, np.int32)], False, (0,0,0,255), 1)
        
    cv2.putText(img,"LMB - point, Enter - done, S - save, Q - quit", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    cv2.imshow("frame", img)
    k = cv2.waitKey(20) & 0xFF


    if k == 13 and len(mark) >= 3:
        zones.append(mark.copy())
        mark.clear()
    elif k == ord('s'):
        with open(output_to, "w") as f:
            json.dump([{"polygon": z} for z in zones], f, indent=2)
        print("saved", output_to)
        break
    elif k == ord('q'):
        break


cv2.destroyAllWindows()


