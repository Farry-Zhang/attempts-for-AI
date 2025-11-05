# 导入官方库
import os
from typing import Tuple, List
from pathlib import Path

# 导入第三方库
import torch  # 我们使用的深度学习框架，详情访问🔗https://pytorch.ac.cn/

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
from torch import nn  # nn (neural network)是torch内对常用底层神经网络及损失函数封装的子库
from torch.utils.data import DataLoader  # 原始数据 -> Dataset -> Dataloader方可在torch框架下训练
import torchvision  # pytorch中专注于视觉方向的子库
from torchvision import transforms  # transforms是对数据进行变换（预处理）的子库
import matplotlib.pyplot as plt  # 可视化工具
from tqdm import tqdm  # 进度条管理工具，方便可视化训练过程

# 导入自己写的 .py文件中的内容
from model import CNN


# 定义训练方法
def train(
        model: nn.Module, dataloader: DataLoader, optimizer: torch.optim.Optimizer, max_epochs: int
) -> List[float]:
    # 使用交叉熵损失来衡量预测的结果与真实分类标签之间的差异，越大代表差异越大，预测越不准
    criterion = nn.CrossEntropyLoss()
    # 使用列表存储每一轮训练的损失，方便后续可视化
    loss_history = []
    # 使模型进入训练模式，允许梯度反向传播进行模型参数的更新
    model.train()
    # 遍历每一轮
    for epoch in range(1, max_epochs + 1):
        # 初始化总损失为 0
        epoch_loss = 0.0
        # 使用 tqdm生成进度条，方便查看训练进程
        pbar = tqdm(dataloader, desc=f"Training epoch: {epoch}")
        # 遍历 dataloader中所有的训练数据
        for images, labels in pbar:
            # 模型预测属于每一个标签的概率
            probs = model(images)
            # 计算交叉熵损失
            loss = criterion(probs, labels)
            # 训练模型三步，第一步：令优化器（optimizer）的梯度为 0
            optimizer.zero_grad()
            # 第二步：损失反向传播回每一个节点
            loss.backward()
            # 第三步：pytorch根据损失自动对每一个节点求梯度，并根据求得的梯度更新模型参数
            optimizer.step()
            # 更新累计损失
            epoch_loss += loss.item()
            # 进度条显示训练信息：累计损失
            pbar.set_postfix(loss=epoch_loss)
        # 将总损失添加到列表
        loss_history.append(epoch_loss)
    # 返回总损失历史列表
    return loss_history


# 定义测试方法
def test(model: nn.Module, dataloader: DataLoader) -> Tuple[float, int]:
    # 使用进度条可视化测试进度
    pbar = tqdm(dataloader, desc="Testing")
    # 同上
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    # 初始化预测正确的图像个数为 0
    total_correct = 0
    # 使模型进入测试模式，不允许梯度反向传播进行模型参数的更新
    model.eval()
    # 使 with内部代码块都在无梯度环境下进行
    with torch.no_grad():
        # 同上
        for images, labels in pbar:
            probs = model(images)
            loss = criterion(probs, labels)
            total_loss += loss.item()
            # 预测的标签为概率最大的那一个
            predictions = torch.argmax(probs, dim=1)
            # 统计预测正确的个数
            total_correct += (predictions == labels).int().sum().item()
            # 更新进度条信息：总损失
            pbar.set_postfix(loss=total_loss)
    # 返回总测试损失，预测正确的个数
    return total_loss, total_correct


# 定义获取训练、测试 dataloader的方法
def get_loaders(
        data_path: str, train_batch_size: int, test_batch_size: int
) -> Tuple[DataLoader, DataLoader]:
    # 定义数据预处理方法
    transform = transforms.Compose([
        # 转换为Tensor（范围[0,1]）
        transforms.ToTensor(),
        # 标准化：均值=0.1307，标准差=0.3081（MNIST全局统计值）
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    # 通过 torchvision自带的方法加载 MNIST数据集
    train_set = torchvision.datasets.MNIST(
        root=data_path, train=True, transform=transform, download=False,
    )
    # 测试集的 train为 False
    test_set = torchvision.datasets.MNIST(
        root=data_path, train=False, transform=transform, download=False,
    )
    # 实例化训练、测试的 dataloader
    train_loader = DataLoader(train_set, batch_size=train_batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=False)
    # 返回训练、测试的 dataloader
    return train_loader, test_loader


# 定义主函数
def main(
        data_path: str, train_batch_size: int, test_batch_size: int, max_epochs: int,
        training: bool = True, checkpoint: str = "trained_cnn.pth"
):
    # 实例化神经网络
    model = CNN()
    # 设置优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # 获取训练、测试的 dataloader
    train_loader, test_loader = get_loaders(data_path, train_batch_size, test_batch_size)
    # 如果 training=True，就训练模型，并保存训练好的参数
    if training:
        # 调用训练函数进行训练
        loss_history = train(model, train_loader, optimizer, max_epochs)
        # 可视化部分
        plt.plot(loss_history)
        plt.xlabel("Epoch")
        plt.ylabel("Training Loss")
        plt.grid()
        plt.title("Training Process")
        plt.show()
        torch.save(model.state_dict(), checkpoint)
    # 如果 training=False，就不训练模型，并加载训练好的参数
    else:
        # 加载神经网络参数
        checkpoint = torch.load(checkpoint)
        model.load_state_dict(checkpoint)
    # 调用测试函数
    test_loss, total_correct = test(model, test_loader)
    # 计算神经网络分类的准确率
    total_num = len(test_loader.dataset)
    accuracy = total_correct / total_num
    print(f"测试损失为: {test_loss:.2f}, 预测准确率为: {accuracy:.2%}")


if __name__ == '__main__':  # 主函数入口
    data_path = r"C:\vscode\mnist\mnist"  # 使用绝对路径
    train_batch_size = 128
    test_batch_size = 1
    max_epochs = 10
    training = True  # 改为 True 以训练新模型
    checkpoint = "trained_cnn.pth"
    main(data_path, train_batch_size, test_batch_size, max_epochs, training, checkpoint)
