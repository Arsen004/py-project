# Установка PyTorch с поддержкой NVIDIA GPU

## Проверка наличия NVIDIA GPU

Сначала проверьте, что у вас есть NVIDIA GPU:

```bash
nvidia-smi
```

Если команда работает и показывает информацию о GPU, продолжайте установку.

## Установка PyTorch с CUDA

### Шаг 1: Деактивируйте текущее виртуальное окружение (если активно)

```bash
deactivate
```

### Шаг 2: Удалите старую версию PyTorch (если установлена)

```bash
cd backend
.\venv\Scripts\Activate.ps1
pip uninstall torch torchvision
```

### Шаг 3: Установите PyTorch с поддержкой CUDA

**Для CUDA 11.8:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**Для CUDA 12.1:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**Для CUDA 11.7:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu117
```

### Шаг 4: Проверьте установку

**Вариант 1: Используйте скрипт проверки (рекомендуется)**
```bash
python check_gpu.py
```

**Вариант 2: Или через Python напрямую**
```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Если вы увидите `CUDA available: True`, значит GPU поддерживается!

### Шаг 5: Запустите обучение

```bash
python quick_train.py
```

Теперь обучение будет использовать GPU и работать намного быстрее!

## Определение версии CUDA

Чтобы узнать какая версия CUDA у вас установлена:

```bash
nvidia-smi
```

Посмотрите на строку "CUDA Version" - это версия CUDA драйвера.

Или проверьте в системе:
- Windows: `nvcc --version` (если установлен CUDA Toolkit)
- Или посмотрите в настройках NVIDIA Control Panel

## Рекомендация

Если не уверены, какая версия CUDA, используйте CUDA 11.8 - она наиболее совместима:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Ускорение обучения

С GPU обучение будет в **10-20 раз быстрее**:
- На CPU: 1-2 часа (10 эпох)
- На GPU: 5-15 минут (10 эпох)

## Troubleshooting

### Если GPU не обнаруживается после установки:

1. Убедитесь, что драйверы NVIDIA обновлены
2. Перезапустите компьютер
3. Проверьте: `nvidia-smi` должен работать
4. Переустановите PyTorch с правильной версией CUDA

### Если возникают ошибки:

```bash
# Полностью переустановите PyTorch
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

