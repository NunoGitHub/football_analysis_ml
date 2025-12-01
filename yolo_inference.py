# firts training

# from ultralytics import YOLO

# model = YOLO('yolov8x')

# ## make the inference the detection of the objects in this case the players and the ball 
# results = model.predict('footballDataset/archive/4.mp4', save=True, device ='cuda')

# print(results[0])

# print("=================================")

# ## box in the objects detected
# for box in results[0].boxes:
#     print(box)

#use trained data from football-players-detection-3zvbc

from ultralytics import YOLO

model = YOLO('models/best.pt')

## make the inference the detection of the objects in this case the players and the ball 
results = model.predict('footballDataset/archive/4.mp4', save=True, device ='cuda')

print(results[0])

print("=================================")

## box in the objects detected
for box in results[0].boxes:
    print(box)

