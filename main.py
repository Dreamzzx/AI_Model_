from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')  # 或 yolov8s.pt, yolov8m.pt 等

# 训练
results = model.train(
    data='dataset/data.yaml',    # 数据配置文件
    epochs=100,                      # 训练轮数
    imgsz=640,                       # 输入尺寸
    batch=16,                        # 批次大小
    workers=0,                       # 数据加载线程
    device=0,                       # GPU设备号，cpu则用 device='cpu'
    
    # 优化参数
    lr0=0.01,                        # 初始学习率
    lrf=0.01,                        # 最终学习率
    momentum=0.937,
    weight_decay=0.0005,
    
    # 数据增强
    hsv_h=0.015,                     # HSV色调增强
    hsv_s=0.7,                       # HSV饱和度增强
    hsv_v=0.4,                       # HSV亮度增强
    degrees=0.0,                     # 旋转角度
    translate=0.1,                   # 平移
    scale=0.5,                       # 缩放
    shear=0.0,                       # 剪切
    perspective=0.0,                 # 透视
    flipud=0.0,                      # 上下翻转概率
    fliplr=0.5,                      # 左右翻转概率
    mosaic=1.0,                      # Mosaic增强
    mixup=0.0,                       # Mixup增强
    
    # 其他
    patience=50,                     # 早停耐心值
    save=True,                       # 保存模型
    project='runs/train',            # 项目路径
    name='exp',                      # 实验名称
    exist_ok=False,                  # 覆盖已有实验
    pretrained=True,                 # 使用预训练权重
    optimizer='SGD',                 # 优化器 SGD/Adam/AdamW
    verbose=True,                    # 详细输出
    seed=0,                          # 随机种子
    deterministic=True,              # 确定性训练
    single_cls=False,                # 单类别模式
    rect=False,                      # 矩形训练
    cos_lr=False,                    # 余弦学习率
    close_mosaic=10,                 # 最后10轮关闭mosaic
    resume=False,                    # 恢复训练
    amp=True,                        # 自动混合精度
    fraction=1.0,                    # 使用数据比例
    profile=False,                   # 性能分析
    freeze=None,                     # 冻结层数
    # 损失权重
    box=7.5,                         # 框损失权重
    cls=0.5,                         # 分类损失权重
    dfl=1.5,                         # 分布焦点损失权重
)

print(f"训练完成！最佳模型: {results.best}")