import cv2
import time
import requests
import threading
from ultralytics import YOLO
# TELEGRAM CONFIG
BOT_TOKEN = "8296544591:AAE0CZyrqULeziyXYiDvBLQVE-W1wLuCvRs"
CHAT_ID = "5405279374"
TG_URL = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
# LOAD YOLO MODEL
model = YOLO("yolov8n.pt")  # lightweight, fast
# CAMERA
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,480)
prev_frame = None
last_alert_time = 0
ALERT_INTERVAL = 15  # seconds
print("Edge-AI Surveillance Started...")
def send_telegram_alert(image_path,alert_text):
    try:
        with open(image_path,"rb") as img:
            requests.post(
                TG_URL,
                data={"chat_id":CHAT_ID,"caption":alert_text},
                files={"photo":img},
                timeout=10
            )
            print("Telegram alert sent")
    except Exception as e:
            print("Telegram error:",e)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)
    if prev_frame is None:
        prev_frame = gray
        continue
    # MOTION DETECTION
    frame_diff = cv2.absdiff(prev_frame, gray)
    thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)[1]
    motion_pixels = cv2.countNonZero(thresh)
    prev_frame = gray
    # OBJECT DETECTION
    results = model(frame, verbose=False)
    detected_objects = []
    for r in results:
        for box in r.boxes:
            x1,y1,x2,y2=map(int,box.xyxy[0])
            cls = int(box.cls[0])
            conf=float(box.conf[0])
            label = model.names[cls]
            detected_objects.append(label)
            text=f"{label}{conf:.2f}"
            #draw bounding box
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            #label text
            text=f"{label}{conf:.2f}"
            cv2.putText(frame,text,(x1,y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
    # ALERT CONDITION
    if motion_pixels > 8000 or detected_objects:
        current_time = time.time()
        if current_time - last_alert_time > ALERT_INTERVAL:
            last_alert_time = current_time
            alert_text = f"🚨 ALERT!\nMotion detected\nObjects: {set(detected_objects)}"
            image_path = "alert.jpg"
            cv2.imwrite(image_path, frame)
            image_path="alert.jpg"
            cv2.imwrite(image_path,frame)
            threading.Thread(
                target=send_telegram_alert,
                args=(image_path,alert_text),
                daemon=True
            ).start()
            print("Alert sent!")
    cv2.imshow("Edge AI Surveillance", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()