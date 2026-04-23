import cv2
import re
import time
import numpy as np
from ultralytics import YOLO
import easyocr

from fine_system import add_fine
from sms_sender import send_sms
from vehicle_data import vehicle_db


# ============================================================
#           LOAD AI MODELS
# ============================================================
print("\n🔧 Loading YOLO model...")
model = YOLO("yolov8n.pt")
print("✓ YOLO model loaded\n")

print("🔧 Loading OCR Reader...")
reader = easyocr.Reader(['en'])
print("✓ OCR Reader loaded\n")

FINE_AMOUNT = 500
last_sent = 0


# ============================================================
#           CAMERA SETUP
# ============================================================
print("=" * 70)
print("🚀 HELMET DETECTION SYSTEM STARTED")
print("=" * 70)
print("\n⚙️ Initializing Camera...")

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

print("✓ Camera Ready\n")
print("=" * 70)
print("\n")


# ============================================================
#           MAIN DETECTION LOOP
# ============================================================
frame_count = 0

while True:

    frame_count += 1
    
    # ============================================================
    # COLLECT DETECTION DATA (without printing)
    # ============================================================
    
    # Step 1: CAMERA
    ret, frame = cap.read()

    if not ret:
        print("❌ Camera Error - Unable to capture frame")
        break

    # Step 2-4: YOLO DETECTION -> PERSON + BIKE + HELMET
    results = model(frame)
    
    person_found = False
    bike_found = False
    no_helmet = False
    helmet_status = None
    bike_box = None

    for result in results:
        for box in result.boxes:

            cls = int(box.cls[0])
            label = model.names[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # PERSON DETECTION
            if label == "person":
                person_found = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

                # HELMET CHECK
                head = frame[y1:y1+80, x1:x2]

                if head.size == 0:
                    continue

                gray_head = cv2.cvtColor(head, cv2.COLOR_BGR2GRAY)

                if gray_head.mean() < 120:
                    helmet_status = "Helmet Detected ✓"
                    cv2.putText(frame, "Helmet Detected",
                                (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 0), 2)
                else:
                    no_helmet = True
                    helmet_status = "No Helmet ✗"
                    cv2.putText(frame, "No Helmet",
                                (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2)

            # BIKE DETECTION
            if label == "motorcycle":
                bike_found = True
                bike_box = (x1, y1, x2, y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                cv2.putText(frame, "Bike",
                            (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 0, 0), 2)


    # ============================================================
    # STEP 5-7: PLATE DETECTION & OCR & DATABASE
    # ============================================================
    plate_number = None
    phone = None
    plate_detected = False

    if person_found and bike_found and bike_box:
        
        bx1, by1, bx2, by2 = bike_box
        plate_area = frame[int(by1+(by2-by1)*0.5):by2, bx1:bx2]

        gray = cv2.cvtColor(plate_area, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 100, 200)

        contours, _ = cv2.findContours(edges,
                                       cv2.RETR_TREE,
                                       cv2.CHAIN_APPROX_SIMPLE)

        plate = None

        for cnt in contours:
            area = cv2.contourArea(cnt)

            if area > 1500:
                x, y, w, h = cv2.boundingRect(cnt)
                ratio = w / float(h)

                if 2 < ratio < 6:
                    plate = plate_area[y:y+h, x:x+w]
                    plate_detected = True

                    cv2.rectangle(frame,
                                  (bx1+x, int(by1+(by2-by1)*0.5)+y),
                                  (bx1+x+w, int(by1+(by2-by1)*0.5)+y+h),
                                  (0, 255, 0), 2)
                    break

        # STEP 6: OCR
        if plate is not None:

            gray_plate = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
            gray_plate = cv2.bilateralFilter(gray_plate, 11, 17, 17)
            gray_plate = cv2.adaptiveThreshold(
                gray_plate, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
            gray_plate = cv2.resize(gray_plate, None, fx=2, fy=2)

            cv2.imshow("Detected Plate", gray_plate)

            ocr_results = reader.readtext(gray_plate)

            for r in ocr_results:
                text = r[1].replace(" ", "").upper()
                pattern = r'[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}'
                match = re.search(pattern, text)

                if match:
                    plate_number = match.group()
                    cv2.putText(frame, plate_number,
                                (40, 80),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (255, 0, 0), 2)

                    # STEP 7: DATABASE
                    phone = vehicle_db.get(plate_number)
                    break


    # ============================================================
    # PRINT LINEAR WORKFLOW
    # ============================================================
    if person_found and bike_found:
        
        print("\n" + "=" * 70)
        print(f"FRAME #{frame_count} - COMPLETE WORKFLOW")
        print("=" * 70)

        # Step 1: CAMERA
        print("\n1️⃣  CAMERA")
        print("   └─ Frame Captured ✓")

        # Step 2: PERSON DETECTION
        print("\n2️⃣  PERSON DETECTION")
        print("   └─ Person Detected ✓")

        # Step 3: BIKE DETECTION
        print("\n3️⃣  BIKE DETECTION")
        print("   └─ Two Wheeler Found ✓")

        # Step 4: HELMET CHECK
        print("\n4️⃣  HELMET CHECK")
        print(f"   └─ Status: {helmet_status}")

        # Step 5: PLATE SHAPE DETECTION
        print("\n5️⃣  PLATE SHAPE DETECTION")
        if plate_detected:
            print("   └─ Plate Shape Matched ✓")
        else:
            print("   └─ Plate Shape Not Detected ✗")

        # Step 6: OCR NUMBER PLATE
        print("\n6️⃣  OCR NUMBER PLATE")
        if plate_number:
            print(f"   └─ Plate Number: {plate_number} ✓")
        else:
            print("   └─ Number Plate Not Detected ✗")

        # Step 7: VEHICLE DATABASE
        print("\n7️⃣  VEHICLE DATABASE")
        if phone:
            print(f"   └─ Vehicle Found ✓")
            print(f"   └─ Owner Phone: {phone}")
        else:
            if plate_number:
                print("   └─ Vehicle Not Found in Database ✗")
            else:
                print("   └─ Database Check Failed ✗")

        # Step 8-9: FINE & SMS (only if no helmet)
        if no_helmet and phone and plate_number and time.time() - last_sent > 5:
            
            print("\n8️⃣  ₹500 FINE")
            print("   └─ Recording violation...")
            add_fine(plate_number, phone, FINE_AMOUNT)
            print(f"   └─ Fine Recorded: ₹{FINE_AMOUNT} ✓")

            print("\n9️⃣  SMS SENT")
            print("   └─ Sending SMS notification...")
            send_sms(phone, FINE_AMOUNT)
            print(f"   └─ SMS Sent to {phone} ✓")

            last_sent = time.time()

            # FINAL SUMMARY
            print("\n" + "🔴" * 70)
            print("✅ COMPLETE VIOLATION WORKFLOW EXECUTED")
            print("🔴" * 70)
            
        elif helmet_status == "Helmet Detected ✓" and phone and plate_number:
            
            print("\n" + "🟢" * 70)
            print("✅ COMPLETE SAFE WORKFLOW - NO VIOLATION")
            print("🟢" * 70)
            
        print("\n" + "=" * 70 + "\n")


    cv2.imshow("Helmet Detection System", frame)

    key = cv2.waitKey(1)

    if key == ord('q') or key == 27:
        break


# ============================================================
#           CLEANUP
# ============================================================
print("\n" + "=" * 70)
print("🛑 HELMET DETECTION SYSTEM STOPPED")
print("=" * 70 + "\n")

cap.release()
cv2.destroyAllWindows()
