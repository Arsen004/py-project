import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import io
import numpy as np
from typing import Tuple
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
        # Modify first layer for CIFAR-10 (3x32x32 images)
        resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        resnet.maxpool = nn.Identity()  # Remove maxpool for smaller images
        # Modify last layer for 10 classes
        resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)
        self.resnet = resnet
    
    def forward(self, x):
        return self.resnet(x)

# Initialize model
model = None
device = torch.device("cpu")

def load_model():
    global model
    if model is None:
        model = ResNet18CIFAR10(num_classes=10)
        model_path = os.path.join(os.path.dirname(__file__), 'resnet18_cifar10.pth')
        
        # Load trained weights if available
        if os.path.exists(model_path):
            try:
                model.load_state_dict(torch.load(model_path, map_location=device))
                print(f"Loaded trained model from {model_path}")
            except Exception as e:
                print(f"Warning: Could not load model weights: {e}")
                print("Using randomly initialized weights")
        else:
            print(f"Model weights not found at {model_path}")
            print("Using randomly initialized weights. Run train_model.py to train a model.")
        
        model.eval()
        model.to(device)
    return model

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_image(image_bytes: bytes) -> Tuple[str, float]:
    """Predict class and confidence from image bytes"""
    try:
        # Load and preprocess image
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Load model
        model = load_model()
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted = torch.max(probabilities, 0)
            predicted_class = CIFAR10_CLASSES[predicted.item()]
            confidence_score = confidence.item()
        
        return predicted_class, confidence_score
    except Exception as e:
        raise Exception(f"Error predicting image: {str(e)}")

