"""
Быстрое обучение модели для демонстрации (10 эпох)
Для полного обучения используйте download_and_train.py
Поддерживает GPU для ускорения обучения
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader
import os

# CIFAR-10 classes
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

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

def quick_train():
    """Быстрое обучение - 10 эпох для демонстрации"""
    print("=" * 60)
    print("БЫСТРОЕ ОБУЧЕНИЕ - 10 ЭПОХ")
    print("=" * 60)
    print("Внимание: Это быстрая версия для демо!")
    print("Для лучшего качества используйте download_and_train.py")
    print("=" * 60)
    
    # Проверка наличия GPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ GPU обнаружен: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA версия: {torch.version.cuda}")
        print(f"✓ Количество GPU: {torch.cuda.device_count()}")
    else:
        device = torch.device("cpu")
        print("⚠️  GPU не обнаружен! Используется CPU.")
        print("⚠️  Для ускорения установите PyTorch с поддержкой CUDA:")
        print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
    
    print(f"Используемое устройство: {device}")
    
    model_path = 'resnet18_cifar10.pth'
    
    # Data transforms
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Download and load CIFAR-10
    print("\nЗагрузка датасета CIFAR-10...")
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    # Увеличиваем batch size для GPU, уменьшаем для CPU
    batch_size = 512 if device.type == 'cuda' else 256
    num_workers = 4 if device.type == 'cuda' else 2
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    print(f"Batch size: {batch_size}, Workers: {num_workers}")
    
    print(f"Training samples: {len(trainset)}")
    print(f"Test samples: {len(testset)}")
    
    # Initialize model
    print("\nИнициализация модели ResNet18...")
    model = ResNet18CIFAR10(num_classes=10)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    
    # Быстрое обучение - 10 эпох
    num_epochs = 10
    if device.type == 'cuda':
        print(f"\nОбучение для {num_epochs} эпох на GPU (это займет ~15-30 минут)...")
        print(f"Используется GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"\nОбучение для {num_epochs} эпох на CPU (это займет ~1-2 часа)...")
        print("⚠️  ВНИМАНИЕ: GPU не обнаружен! Установите PyTorch с поддержкой CUDA для ускорения.")
    print("Прогресс будет показан после каждой эпохи.\n")
    
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Показываем прогресс каждые 50 батчей
            if (batch_idx + 1) % 50 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{len(trainloader)}], '
                      f'Loss: {loss.item():.4f}, Acc: {100.*correct/total:.2f}%')
        
        scheduler.step()
        train_acc = 100. * correct / total
        
        # Test accuracy
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                test_total += targets.size(0)
                test_correct += predicted.eq(targets).sum().item()
        
        test_acc = 100. * test_correct / test_total
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), model_path)
        
        print(f'\nEpoch [{epoch+1}/{num_epochs}] - Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')
        print(f'Модель сохранена: {model_path}\n')
    
    print(f"\n{'=' * 60}")
    print(f"Быстрое обучение завершено!")
    print(f"Лучшая точность: {best_acc:.2f}%")
    print(f"Модель сохранена: {model_path}")
    print(f"{'=' * 60}")
    if device.type == 'cuda':
        print(f"\n✓ Обучение выполнено на GPU: {torch.cuda.get_device_name(0)}")
    print("\nПримечание: Модель обучена на 10 эпохах.")
    print("Для лучшего качества обучите модель на 20+ эпох.")
    
    return model

if __name__ == "__main__":
    try:
        quick_train()
    except KeyboardInterrupt:
        print("\n\nОбучение прервано пользователем")
    except Exception as e:
        print(f"\n\nОшибка при обучении: {e}")
        import traceback
        traceback.print_exc()

