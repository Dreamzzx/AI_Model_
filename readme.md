# 一、项目简介

一个简单的训练模型demo

# 二、项目使用配置

```bash
#使用py 3.11(cuda 11.8)

# 激活虚拟环境（Windows PowerShell） 
.\venv\Scripts\Activate.ps1

py -3.11 -m venv venv

pip install ultralytics 

pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```



将打标的图片数据放到images目录下

运行xml_to_yolo.py 把xml转成txt的

把图片在dataset目录下分训练集 测试集

运行main.py进行训练

