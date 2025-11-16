"""
Проверка наличия GPU и PyTorch
"""
import torch

print("=" * 60)
print("Проверка PyTorch и GPU")
print("=" * 60)
print(f"PyTorch версия: {torch.__version__}")
print(f"CUDA доступна: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"✓ GPU обнаружен: {torch.cuda.get_device_name(0)}")
    print(f"✓ CUDA версия: {torch.version.cuda}")
    print(f"✓ Количество GPU: {torch.cuda.device_count()}")
    print(f"✓ Текущий GPU: {torch.cuda.current_device()}")
else:
    print("⚠️  GPU не обнаружен!")
    print("⚠️  Для установки PyTorch с поддержкой CUDA выполните:")
    print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
print("=" * 60)

