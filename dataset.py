import os
import shutil
import random
from pathlib import Path

# ========== 配置路径 ==========
raw_data = "images"           # 原始数据文件夹
output_dir = "dataset"       # 输出数据集文件夹
train_ratio = 0.8               # 训练集比例（80%）

# 类别名称（根据你的实际类别修改）
class_names = ['zjd']  # 示例，改成你的

# ========== 创建目录结构 ==========
os.makedirs(f"{output_dir}/images/train", exist_ok=True)
os.makedirs(f"{output_dir}/images/val", exist_ok=True)
os.makedirs(f"{output_dir}/labels/train", exist_ok=True)
os.makedirs(f"{output_dir}/labels/val", exist_ok=True)

# ========== 获取所有图片 ==========
images = [f for f in os.listdir(raw_data) 
          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
random.shuffle(images)

# 划分训练集和验证集
split_idx = int(len(images) * train_ratio)
train_images = images[:split_idx]
val_images = images[split_idx:]

print(f"总图片数: {len(images)}")
print(f"训练集: {len(train_images)}, 验证集: {len(val_images)}")

# ========== 复制文件的函数 ==========
def copy_files(image_list, split):
    for img_name in image_list:
        # 复制图片
        src_img = os.path.join(raw_data, img_name)
        dst_img = os.path.join(output_dir, f"images/{split}", img_name)
        shutil.copy2(src_img, dst_img)
        
        # 复制对应的标签文件
        txt_name = Path(img_name).stem + ".xml"
        src_txt = os.path.join(raw_data, txt_name)
        dst_txt = os.path.join(output_dir, f"labels/{split}", txt_name)
        
        if os.path.exists(src_txt):
            shutil.copy2(src_txt, dst_txt)
        else:
            # 创建空标签文件（负样本）
            open(dst_txt, 'w').close()

# 执行复制
copy_files(train_images, "train")
copy_files(val_images, "val")

print("✅ 数据集整理完成！")

# ========== 生成 data.yaml ==========
yaml_content = f"""path: {os.path.abspath(output_dir)}  # 数据集绝对路径
train: images/train
val: images/val

nc: {len(class_names)}  # 类别数
names: {class_names}    # 类别名称
"""

with open(f"{output_dir}/data.yaml", "w", encoding="utf-8") as f:
    f.write(yaml_content)

print(f"✅ 已生成 data.yaml，类别: {class_names}")