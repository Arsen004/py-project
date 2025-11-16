"""
Simplified script to quickly download CIFAR-10 and train a model
This is a faster training script with fewer epochs for quick setup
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
        # Use weights=None instead of pretrained=False for newer torchvision
        try:
            resnet = models.resnet18(weights=None)
        except TypeError:
            # Fallback for older torchvision versions
            resnet = models.resnet18(pretrained=False)
        resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        resnet.maxpool = nn.Identity()
        resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)
        self.resnet = resnet
    
    def forward(self, x):
        return self.resnet(x)

def train_model(resume=False):
    """Train ResNet18 on CIFAR-10 with fewer epochs for faster setup"""
    print("=" * 60)
    print("CIFAR-10 Model Training")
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
    
    # Checkpoint paths
    checkpoint_path = 'training_checkpoint.pth'
    final_model_path = 'resnet18_cifar10.pth'
    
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
    print("\nDownloading CIFAR-10 dataset (this may take a few minutes)...")
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
    
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )
    testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)
    
    print(f"Training samples: {len(trainset)}")
    print(f"Test samples: {len(testset)}")
    
    # Initialize model
    print("\nInitializing ResNet18 model...")
    model = ResNet18CIFAR10(num_classes=10)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    
    # Training - reduced epochs for faster setup
    num_epochs = 20
    start_epoch = 0
    best_acc = 0.0
    
    # Try to load checkpoint if resuming
    if resume and os.path.exists(checkpoint_path):
        print(f"\nFound checkpoint at {checkpoint_path}")
        print("Resuming training from checkpoint...")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_acc = checkpoint.get('best_acc', 0.0)
            print(f"Resumed from epoch {start_epoch}, best accuracy so far: {best_acc:.2f}%")
        except Exception as e:
            print(f"Warning: Could not load checkpoint: {e}")
            print("Starting training from beginning...")
            start_epoch = 0
    else:
        if resume:
            print(f"\nNo checkpoint found at {checkpoint_path}")
            print("Starting training from beginning...")
        else:
            print(f"\nStarting new training...")
    
    print(f"\nTraining for {num_epochs} epochs (starting from epoch {start_epoch + 1})...")
    print("Progress will be shown every epoch.")
    print("Checkpoint will be saved after each epoch.\n")
    
    for epoch in range(start_epoch, num_epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, targets in trainloader:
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
            # Save best model
            torch.save(model.state_dict(), final_model_path)
        
        print(f'Epoch [{epoch+1}/{num_epochs}] - Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')
        
        # Save checkpoint after each epoch
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_acc': best_acc,
            'test_acc': test_acc,
            'train_acc': train_acc
        }
        torch.save(checkpoint, checkpoint_path)
        print(f'  Checkpoint saved (best acc: {best_acc:.2f}%)')
    
    # Final save
    if os.path.exists(final_model_path):
        print(f"\n{'=' * 60}")
        print(f"Training completed!")
        print(f"Best Test Accuracy: {best_acc:.2f}%")
        print(f"Final model saved to: {final_model_path}")
        print(f"Checkpoint saved to: {checkpoint_path}")
        print(f"{'=' * 60}")
    else:
        # Save final model if not saved yet
        torch.save(model.state_dict(), final_model_path)
        print(f"\n{'=' * 60}")
        print(f"Training completed!")
        print(f"Best Test Accuracy: {best_acc:.2f}%")
        print(f"Final model saved to: {final_model_path}")
        print(f"{'=' * 60}")
    
    return model

if __name__ == "__main__":
    import sys
    
    # Check if user wants to resume
    resume = False
    if len(sys.argv) > 1 and sys.argv[1] == '--resume':
        resume = True
    
    try:
        train_model(resume=resume)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Checkpoint saved! You can resume training later with:")
        print("  python download_and_train.py --resume")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
        print("\nYou can try to resume training with:")
        print("  python download_and_train.py --resume")

