import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import time
import matplotlib.pyplot as plt
# =========================
# 1. 基础设置
# =========================
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)
batch_size = 64
epochs = 5
learning_rate = 0.001
# =========================
# 2. 加载 MNIST 数据集
# =========================
transform = transforms.ToTensor()
train_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)
test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)
# =========================
# 3. 定义 CNN 模型
# =========================
class CNN(nn.Module):
    def __init__(self, channels1, channels2):
        super().__init__()
        self.conv1 = nn.Conv2d(
            1, channels1, kernel_size=3, padding=1
        )
        self.conv2 = nn.Conv2d(
            channels1, channels2, kernel_size=3, padding=1
        )
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(channels2 * 7 * 7, 10)
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
# =========================
# 4. 统计参数量
# =========================
def count_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
# =========================
# 5. 训练模型
# =========================
def train_model(model):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )
    # CUDA 是异步执行的，需要同步后再计时
    if device.type == "cuda":
        torch.cuda.synchronize()
    training_time = time.time() - start_time
    return training_time
# =========================
# 6. 测试模型准确率
# =========================
def test_model(model):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    return accuracy
# =========================
# 7. 开始对比实验
# =========================
configs = [
    (16, 32),
    (16, 33),
    (16, 64)
]
results = []
for channels1, channels2 in configs:
    print("\n============================")
    print(f"实验配置：{channels1} → {channels2}")
    print("============================")
    model = CNN(channels1, channels2).to(device)
    parameters = count_parameters(model)
    training_time = train_model(model)
    accuracy = test_model(model)
    print(f"参数量：{parameters}")
    print(f"训练时间：{training_time:.2f} 秒")
    print(f"测试准确率：{accuracy:.2f}%")
    results.append({
        "config": f"{channels1} → {channels2}",
        "parameters": parameters,
        "time": training_time,
        "accuracy": accuracy
    })
# =========================
# 8. 输出实验结果
# =========================
print("\n========== 最终实验结果 ==========")
for result in results:
    print(
        f"{result['config']:10s} | "
        f"参数量: {result['parameters']:8d} | "
        f"时间: {result['time']:8.2f}s | "
        f"准确率: {result['accuracy']:.2f}%"
    )
# =========================
# 9. 绘制对比图
# =========================
configs_name = [r["config"] for r in results]
accuracies = [r["accuracy"] for r in results]
times = [r["time"] for r in results]
parameters = [r["parameters"] for r in results]
plt.figure(figsize=(8, 5))
plt.bar(configs_name, accuracies)
plt.title("CNN Channel - Test Accuracy")
plt.xlabel("Channel Configuration")
plt.ylabel("Accuracy (%)")
plt.savefig("accuracy.png")
plt.show()
plt.figure(figsize=(8, 5))
plt.bar(configs_name, times)
plt.title("CNN Channel - Training Time")
plt.xlabel("Channel Configuration")
plt.ylabel("Time (seconds)")
plt.savefig("training_time.png")
plt.show()
plt.figure(figsize=(8, 5))
plt.bar(configs_name, parameters)
plt.title("CNN Channel - Parameters")
plt.xlabel("Channel Configuration")
plt.ylabel("Parameters")
plt.savefig("parameters.png")
plt.show()