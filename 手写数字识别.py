import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image, ImageDraw
import os
import torch
import torchvision.transforms as transforms
from improved_cnn import ImprovedCNN

class DrawingApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("手写数字识别")
        
        # 设置画布
        self.canvas_size = 280  # MNIST标准尺寸的10倍
        self.canvas = tk.Canvas(self.root, width=self.canvas_size, height=self.canvas_size, bg='black')
        self.canvas.pack(pady=20)
        
        # 创建按钮
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)
        
        tk.Button(button_frame, text="识别", command=self.recognize_digit).pack(side=tk.LEFT, padx=10)
        tk.Button(button_frame, text="清除", command=self.clear_canvas).pack(side=tk.LEFT, padx=10)
        
        # 添加结果标签
        self.result_var = tk.StringVar()
        self.result_var.set("等待识别...")
        result_label = tk.Label(self.root, textvariable=self.result_var, font=('Arial', 20))
        result_label.pack(pady=20)
        
        # 绘图相关变量
        self.image = Image.new('L', (self.canvas_size, self.canvas_size), 'black')
        self.draw = ImageDraw.Draw(self.image)
        
        # 绑定鼠标事件
        self.canvas.bind('<B1-Motion>', self.paint)
        self.last_x = None
        self.last_y = None
        
        # 加载模型（优先使用绝对路径并检查文件是否存在，避免触发重新训练）
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        MODEL_PATH = r"C:\vscode\improved_cnn.pth"  # 如果模型在其它位置，请修改此路径

        if not os.path.exists(MODEL_PATH):
            messagebox.showerror("模型未找到", f"找不到模型文件:\n{MODEL_PATH}\n\n请先运行训练脚本生成模型，或修改脚本中的 MODEL_PATH 为模型所在路径。")
            self.root.destroy()
            return

        try:
            self.model = ImprovedCNN().to(self.device)
            state = torch.load(MODEL_PATH, map_location=self.device)
            self.model.load_state_dict(state)
            self.model.eval()
            print(f"模型加载成功：{MODEL_PATH}")
        except Exception as e:
            messagebox.showerror("错误", f"模型加载失败: {str(e)}")
            self.root.destroy()
            return
            
        # 设置预处理转换
        self.transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
    def paint(self, event):
        x = event.x
        y = event.y
        
        # 绘制粗线条以便于书写
        r = 10  # 笔画半径
        
        # 在画布上绘制
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill='white', outline='white')
        
        # 在PIL图像上绘制
        self.draw.ellipse([x-r, y-r, x+r, y+r], fill='white')
        
        # 如果有上一个点，则连接两点
        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(self.last_x, self.last_y, x, y, width=2*r, fill='white')
            self.draw.line([self.last_x, self.last_y, x, y], fill='white', width=2*r)
        
        self.last_x = x
        self.last_y = y
        
    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new('L', (self.canvas_size, self.canvas_size), 'black')
        self.draw = ImageDraw.Draw(self.image)
        self.last_x = None
        self.last_y = None
        self.result_var.set("等待识别...")
        
    def recognize_digit(self):
        # 预处理图像
        img = self.transform(self.image).unsqueeze(0).to(self.device)
        
        # 进行预测
        with torch.no_grad():
            output = self.model(img)
            probabilities = torch.softmax(output, dim=1)[0]
            predicted = output.argmax(dim=1).item()
            confidence = probabilities[predicted].item()
            
            # 获取前三个最可能的预测
            top3_prob, top3_pred = torch.topk(probabilities, 3)
            result_text = f"预测结果: {predicted}\n置信度: {confidence:.2%}\n\n"
            result_text += "Top 3 预测:\n"
            for i in range(3):
                result_text += f"{top3_pred[i].item()}: {top3_prob[i].item():.2%}\n"
            
            self.result_var.set(result_text)
    
    def run(self):
        self.root.mainloop()

if __name__ == '__main__':
    app = DrawingApp()
    app.run()