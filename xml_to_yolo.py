import os
import shutil
import random
from pathlib import Path
import xml.etree.ElementTree as ET  # 新增：用于解析XML标签


# ========== 配置路径 & 类别（根据你的实际情况修改） ==========
raw_data = "images"           # 原始数据文件夹（里面是jpg+xml）
output_dir = "dataset"       # 输出数据集文件夹
train_ratio = 0.8               # 训练集比例（80%）
class_names = ['zjd']  # 你的标注类别名（必须和XML里的<name>一致！）


# ========== 新增：XML转YOLO格式TXT的函数 ==========
def convert_xml_to_yolo(xml_path, class_names):
    """
    把VOC格式的XML标签转换成YOLO格式的TXT标签
    :param xml_path: XML文件路径
    :param class_names: 类别名列表（和XML里的<name>对应）
    :return: YOLO格式的标签内容（字符串）
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 获取图片宽高（用于坐标归一化）
    size = root.find('size')
    img_width = int(size.find('width').text)
    img_height = int(size.find('height').text)

    yolo_lines = []
    # 遍历每个标注目标
    for obj in root.findall('object'):
        # 获取类别ID（必须和class_names对应）
        class_name = obj.find('name').text
        if class_name not in class_names:
            continue  # 跳过未定义的类别
        class_id = class_names.index(class_name)

        # 获取VOC格式的坐标（xmin, ymin, xmax, ymax）
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)

        # 转换为YOLO格式（归一化的中心x、中心y、宽、高）
        x_center = (xmin + xmax) / 2 / img_width
        y_center = (ymin + ymax) / 2 / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height

        # 保留6位小数，写入行（格式：class_id x_center y_center width height）
        yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    
    return ''.join(yolo_lines)


# ========== 创建目录结构（和之前一致） ==========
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


# ========== 复制文件 + 转换标签（核心修改） ==========
def copy_files(image_list, split):
    for img_name in image_list:
        # 1. 复制图片
        src_img = os.path.join(raw_data, img_name)
        dst_img = os.path.join(output_dir, f"images/{split}", img_name)
        shutil.copy2(src_img, dst_img)
        
        # 2. 处理XML标签（转换为YOLO格式TXT）
        xml_name = Path(img_name).stem + ".xml"  # 对应XML文件名
        src_xml = os.path.join(raw_data, xml_name)
        dst_txt = os.path.join(output_dir, f"labels/{split}", Path(img_name).stem + ".txt")  # 生成TXT
        
        if os.path.exists(src_xml):
            # 把XML转成YOLO格式TXT
            yolo_content = convert_xml_to_yolo(src_xml, class_names)
            with open(dst_txt, 'w', encoding='utf-8') as f:
                f.write(yolo_content)
        else:
            # 没有XML的图片，创建空TXT（负样本）
            open(dst_txt, 'w').close()


# 执行复制&转换
copy_files(train_images, "train")
copy_files(val_images, "val")

print("✅ 数据集整理完成！（已自动将XML标签转为YOLO格式TXT）")


# ========== 生成 data.yaml（和之前一致，确保路径正确） ==========
yaml_content = f"""path: {os.path.abspath(output_dir)}  # 数据集绝对路径
train: images/train
val: images/val

nc: {len(class_names)}  # 类别数
names: {class_names}    # 类别名称
"""

with open(f"{output_dir}/data.yaml", "w", encoding="utf-8") as f:
    f.write(yaml_content)

print(f"✅ 已生成 data.yaml，类别: {class_names}")