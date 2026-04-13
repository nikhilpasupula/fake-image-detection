import torch
import torchvision.transforms as transforms
from PIL import Image
import torchvision.models as models
import torch.nn as nn

# Load trained model
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("fake_detector_model.pth"))
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# Ask user for image
img_path = input("Enter image path: ")

image = Image.open(img_path).convert("RGB")
image = transform(image).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(image)
    _, predicted = torch.max(output, 1)

classes = ["Fake","Real"]

print("Prediction:", classes[predicted.item()])