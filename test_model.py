from ultralytics import YOLO

model = YOLO("thermal_human_animal_car_yolo26s.pt")

results = model.predict(
    source="test3.jpg",
    conf=0.35,
    iou=0.45,
    imgsz=640,
    save=True,
    show=True
)