from ultralytics import YOLO
import cv2
import pytesseract
import re
import numpy as np

pytesseract.pytesseract.tesseract_cmd = r"C:\Users\lenovo\Downloads\Yolo_Project\tesseract.exe"

print("Tesseract version:", pytesseract.get_tesseract_version())

model = YOLO("license_plate.pt")

img = cv2.imread("test.jpg")

if img is None:
    raise ValueError("❌ Không đọc được test.jpg")

h_img, w_img = img.shape[:2]

results = model(img)

count = 0

for r in results:
    for box in r.boxes.xyxy:

        x1, y1, x2, y2 = map(int, box)

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w_img, x2)
        y2 = min(h_img, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        plate = img[y1:y2, x1:x2]

        plate = cv2.resize(plate, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)

        gray = cv2.equalizeHist(gray)

        kernel_sharpen = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ], dtype=np.float32)

        sharp = cv2.filter2D(gray, -1, kernel_sharpen)

        blur = cv2.GaussianBlur(sharp, (3, 3), 0)

        _, thresh = cv2.threshold(
            blur, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        processed = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)

        cv2.imwrite(f"plate_{count}.jpg", plate)
        cv2.imwrite(f"processed_{count}.jpg", processed)

        config = r'--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'

        text = pytesseract.image_to_string(processed, config=config)

        text = text.upper()
        text = re.sub(r'[^A-Z0-9]', '', text)

        fix_map = {
            "O": "0",
            "I": "1",
            "Z": "2",
            "S": "5",
            "B": "8"
        }

        fixed = ""
        for c in text:
            fixed += fix_map.get(c, c)

        text = fixed

        if len(text) == 0:
            print(f"Biển số {count}: (không đọc được)")
        else:
            print(f"Biển số {count}: {text}")

        count += 1