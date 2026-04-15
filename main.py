from ultralytics import YOLO
import cv2

model = YOLO("license_plate.pt")

img = cv2.imread("test.jpg")

results = model(img)

for r in results:
    print("Boxes:", r.boxes)  # debug

    img_show = r.plot()

cv2.imwrite("output.jpg", img_show)

print("Đã lưu output.jpg")