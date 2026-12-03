from ultralytics import YOLO

# Load a COCO-pretrained YOLOv8n model
model = YOLO(model="ultralytics/models/v13/yolov13-segpose.yaml", task='segment_pose')
# model = YOLO("ultralytics/cfg/models/11/yolo11n.yaml").load('/home/sunyu/200309/data/yolov8+/pretrain_models/yolov11n_320x320x3_rgb/best.pt')
# model = YOLO("ultralytics/cfg/models/v13/yolov13n.yaml").load('yolov13n.pt')
# Display model information (optional)
model.info()

# Train the model on the COCO8 example dataset for 100 epochs
results = model.train(data="/local/mnt/workspace/sunyu/datasets/Uniform_set/DB_downsample_for_hand_body_pose_8x/data_body_face_pose_seg.yaml", 
                      epochs=200, 
                      imgsz=640,
                      batch=16,
                      device=0,
                      name='v13_face_body_seg_pose_det',
                      exist_ok=True,
                      )

