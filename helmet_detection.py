import cv2
import re
import time
from pathlib import Path

import easyocr
from ultralytics import YOLO

from fine_system import add_fine
from sms_sender import send_sms
from vehicle_data import vehicle_db


BASE_DIR = Path(__file__).resolve().parent
FINE_AMOUNT = 500
last_sent = 0


def existing_model_path(*relative_paths):
    for relative_path in relative_paths:
        model_path = BASE_DIR / relative_path
        if model_path.exists() and model_path.stat().st_size > 0:
            return model_path
    return None


# =========================
# LOAD MODELS
# =========================

print("Loading YOLO model...")
yolo_model_path = existing_model_path("yolov8n.pt", "models/yolov8n.pt")

if yolo_model_path is None:
    raise FileNotFoundError(
        "Missing yolov8n.pt. Put yolov8n.pt in the project folder or models folder."
    )

model = YOLO(str(yolo_model_path))

helmet_model_path = existing_model_path("helmet_model.pt", "models/helmet_model.pt")
if helmet_model_path is None:
    helmet_model = None
    print(
        "WARNING: Valid helmet_model.pt not found. "
        "The file in models may be empty. Using brightness fallback for helmet detection."
    )
else:
    print("Loading Helmet model...")
    helmet_model = YOLO(str(helmet_model_path))

print("Loading OCR Reader...")
reader = easyocr.Reader(["en"])


# =========================
# CAMERA
# =========================

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

print("Helmet Detection System Started")


# =========================
# MAIN LOOP
# =========================

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)
    person_found = False
    no_helmet = False

    # =========================
    # PERSON DETECTION
    # =========================

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label == "person":
                person_found = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

                head_y2 = y1 + int((y2 - y1) * 0.3)
                head = frame[y1:head_y2, x1:x2]

                if head.size == 0:
                    continue

                # =========================
                # HELMET CHECK
                # =========================

                helmet_detected = False

                if helmet_model is None:
                    gray = cv2.cvtColor(head, cv2.COLOR_BGR2GRAY)
                    brightness = gray.mean()
                    helmet_detected = brightness < 120
                else:
                    helmet_results = helmet_model(head)

                    for hr in helmet_results:
                        for hbox in hr.boxes:
                            hcls = int(hbox.cls[0])
                            hlabel = helmet_model.names[hcls].lower()

                            if "helmet" in hlabel and "no" not in hlabel:
                                helmet_detected = True

                if helmet_detected:
                    cv2.putText(
                        frame,
                        "Helmet",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
                else:
                    no_helmet = True
                    cv2.putText(
                        frame,
                        "No Helmet",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

    # =========================
    # NUMBER PLATE BOX
    # =========================

    if person_found and no_helmet:
        h, w, _ = frame.shape

        x1 = int(w * 0.25)
        x2 = int(w * 0.75)
        y1 = int(h * 0.55)
        y2 = int(h * 0.75)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        plate = frame[y1:y2, x1:x2]

        # =========================
        # IMAGE PROCESSING
        # =========================

        gray_plate = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        gray_plate = cv2.bilateralFilter(gray_plate, 11, 17, 17)
        gray_plate = cv2.adaptiveThreshold(
            gray_plate,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2,
        )
        gray_plate = cv2.resize(gray_plate, None, fx=2, fy=2)

        cv2.imshow("Plate Region", gray_plate)

        # =========================
        # OCR
        # =========================

        ocr_results = reader.readtext(
            gray_plate,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        )

        plate_text = ""
        for res in ocr_results:
            text = res[1].replace(" ", "").upper()
            print("Detected Text:", text)
            plate_text += text

        # =========================
        # VALIDATE PLATE
        # =========================

        pattern = r"[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{3,4}"
        match = re.search(pattern, plate_text)

        if match:
            plate_number = match.group()
            print("\nPlate detected:", plate_number)

            cv2.putText(
                frame,
                plate_number,
                (40, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2,
            )

            # =========================
            # DATABASE MATCH
            # =========================

            phone = vehicle_db.get(plate_number)

            if phone and time.time() - last_sent > 5:
                print("\nVehicle Found")
                print("Owner Phone:", phone)

                # =========================
                # ADD FINE + SEND SMS
                # =========================

                add_fine(plate_number, phone, FINE_AMOUNT)
                send_sms(phone, FINE_AMOUNT)
                last_sent = time.time()

    # =========================
    # DISPLAY CAMERA
    # =========================

    cv2.imshow("Helmet Detection System", frame)

    key = cv2.waitKey(1)
    if key == ord("q") or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
