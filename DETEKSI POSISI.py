import cv2
import numpy as np
from ultralytics import YOLO

# ==============================
# LOAD MODEL YOLO
# ==============================
model = YOLO("yolov8n.pt")  # bisa diganti yolov8s.pt jika ingin lebih akurat

# ==============================
# DEFINISI ROI (Area Parkir Sah)
# Format: (x1, y1), (x2, y2)
# ==============================
ROI_TOP_LEFT = (200, 150)
ROI_BOTTOM_RIGHT = (800, 600)

THRESHOLD = 0.6  # minimal 60% motor harus masuk area parkir

# ==============================
# FUNGSI HITUNG PROPORSI AREA MOTOR DALAM ROI
# ==============================
def calculate_overlap_ratio(bbox, roi_tl, roi_br):
    x1, y1, x2, y2 = bbox

    # Koordinat intersection
    inter_x1 = max(x1, roi_tl[0])
    inter_y1 = max(y1, roi_tl[1])
    inter_x2 = min(x2, roi_br[0])
    inter_y2 = min(y2, roi_br[1])

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    intersection_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    bbox_area = (x2 - x1) * (y2 - y1)

    return intersection_area / bbox_area


# ==============================
# VIDEO CAPTURE
# ==============================
cap = cv2.VideoCapture(0)  # 0 untuk webcam, atau ganti dengan file video

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    # Gambar ROI
    cv2.rectangle(frame, ROI_TOP_LEFT, ROI_BOTTOM_RIGHT, (255, 0, 0), 2)
    cv2.putText(frame, "AREA PARKIR SAH", 
                (ROI_TOP_LEFT[0], ROI_TOP_LEFT[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[cls_id]

            # Fokus hanya ke motor
            if class_name == "motorcycle" and confidence > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                ratio = calculate_overlap_ratio(
                    (x1, y1, x2, y2),
                    ROI_TOP_LEFT,
                    ROI_BOTTOM_RIGHT
                )

                # Tentukan status
                if ratio >= THRESHOLD:
                    status = "Parkir Benar"
                    color = (0, 255, 0)
                else:
                    status = "Pelanggaran"
                    color = (0, 0, 255)

                # Gambar bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame,
                            f"{status} ({ratio:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2)

    cv2.imshow("Sistem Deteksi Pelanggaran Parkir", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()