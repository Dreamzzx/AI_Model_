from ultralytics import YOLO
import cv2

# 加载模型
model = YOLO(r"D:\Project\AI_Model\runs\detect\runs\train\exp19\weights\best.pt")

# 视频路径（0为摄像头，替换为视频文件路径则处理视频）
source = 0  # 摄像头：0，视频："test_video.mp4"
cap = cv2.VideoCapture(source)

# 逐帧检测
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # 检测当前帧
    results = model(frame, conf=0.5, device=0)
    # 绘制检测框
    frame_with_boxes = results[0].plot()
    
    # 显示画面
    cv2.imshow("Real-time Detection", frame_with_boxes)
    # 保存帧到视频
    
    # 按q退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()

cv2.destroyAllWindows()