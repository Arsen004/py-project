"""
Создает демо-модель с минимальным обучением (1 эпоха)
Только для демонстрации проекта!
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader

class ResNet18CIFAR10(nn.Module):
    def __init__(self, num_classes=10):
        super(ResNet18CIFAR10, self).__init__()
        try:
            resnet = models.resnet18(weights=None)
        except TypeError:
            resnet = models.resnet18(pretrained=False)
        resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        resnet.maxpool = nn.Identity()
        resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)
        self.resnet = resnet
    
    def forward(self, x):
        return self.resnet(x)

def create_demo_model():
    """Создает демо-модель за минимальное время"""
    print("=" * 60)
    print("СОЗДАНИЕ ДЕМО-МОДЕЛИ (1 ЭПОХА)")
    print("=" * 60)
    print("ВНИМАНИЕ: Это только для демонстрации!")
    print("Точность будет низкой, но модель будет работать.")
    print("=" * 60)
    
    # Проверка наличия GPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ GPU обнаружен: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA версия: {torch.version.cuda}")
    else:
        device = torch.device("cpu")
        print("⚠️  GPU не обнаружен! Используется CPU.")
        print("⚠️  Для ускорения установите PyTorch с поддержкой CUDA:")
        print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
    
    print(f"Используемое устройство: {device}")
    
    # Data transforms
    transform_train = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Загружаем только небольшую часть данных для скорости
    print("\nЗагрузка датасета CIFAR-10...")
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    
    # Используем только часть данных для ускорения
    indices = torch.randperm(len(trainset))[:10000]  # Только 10000 образцов
    from torch.utils.data import Subset
    trainset = Subset(trainset, indices)
    
    trainloader = DataLoader(trainset, batch_size=512, shuffle=True, num_workers=2)
    
    print(f"Используем {len(trainset)} образцов для быстрого обучения")
    
    # Initialize model
    print("\nИнициализация модели...")
    model = ResNet18CIFAR10(num_classes=10)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.5, momentum=0.9)  # Высокий learning rate
    
    # Только 1 эпоха!
    print("\nОбучение 1 эпоху (это займет ~5-10 минут)...")
    
    model.train()
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        if (batch_idx + 1) % 10 == 0:
            print(f'Batch [{batch_idx+1}/{len(trainloader)}], Loss: {loss.item():.4f}')
    
    # Сохраняем модель
    model_path = 'resnet18_cifar10.pth'
    torch.save(model.state_dict(), model_path)
    
    print(f"\n{'=' * 60}")
    print(f"Демо-модель создана!")
    print(f"Модель сохранена: {model_path}")
    print(f"{'=' * 60}")
    print("\nВНИМАНИЕ: Эта модель обучена только на 1 эпохе.")
    print("Точность будет низкой (~30-40%), но модель будет работать для демо.")
    print("Для проекта это достаточно, чтобы показать, что система работает.")
    
    return model

if __name__ == "__main__":
    try:
        create_demo_model()
    except Exception as e:
        print(f"\nОшибка: {e}")
        import traceback
        traceback.print_exc()

