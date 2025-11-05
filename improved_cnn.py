import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

# ========================
# 参数配置
# ========================
BATCH_SIZE = 128      # 增大批次大小以加快训练
EPOCHS = 5           # 减少训练轮数
LR = 0.001
WEIGHT_DECAY = 1e-4   # L2 正则化
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========================
# 数据增强（Data Augmentation）
# ========================
train_transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root="./mnist", train=True, download=True, transform=train_transform)
test_dataset = datasets.MNIST(root="./mnist", train=False, download=True, transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

# ========================
# 改进的 CNN 网络
# ========================
class ImprovedCNN(nn.Module):
    def __init__(self):
        super(ImprovedCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # 新增第三层卷积（加分项）
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

        # Adaptive pooling 保证输入尺寸一致
        self.avgpool = nn.AdaptiveAvgPool2d((4,4))
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout1(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = self.dropout1(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

# ========================
# 实例化模型与优化器
# ========================
model = ImprovedCNN().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY) #L2正则化
criterion = nn.CrossEntropyLoss()

# ========================
# 训练与测试函数
# ========================
def train(epoch):
    model.train()
    running_loss = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for data, target in pbar:
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * data.size(0)
        pbar.set_postfix(loss=loss.item())
    return running_loss / len(train_loader.dataset)

def test():
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            loss = criterion(output, target)
            test_loss += loss.item() * data.size(0)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
    test_loss /= len(test_loader.dataset)
    accuracy = correct / len(test_loader.dataset)
    return test_loss, accuracy

# ========================
# 主训练循环
# ========================
train_losses, test_losses, accs = [], [], []

for epoch in range(EPOCHS):
    train_loss = train(epoch)
    test_loss, acc = test()
    train_losses.append(train_loss)
    test_losses.append(test_loss)
    accs.append(acc)
    print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Test Loss={test_loss:.4f}, Accuracy={acc*100:.2f}%")

# ========================
# 绘制 Loss & Accuracy 曲线
# ========================
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.plot(test_losses, label='Test Loss')
plt.legend()
plt.title("Loss Curve")

plt.subplot(1,2,2)
plt.plot([a*100 for a in accs], label='Test Accuracy')
plt.legend()
plt.title("Accuracy Curve")

plt.tight_layout()
plt.savefig("improved_training_curve.png", dpi=150)
plt.show()

# ========================
# 保存模型
# ========================
torch.save(model.state_dict(), "improved_cnn.pth")
print("✅ 模型与曲线保存完成！")