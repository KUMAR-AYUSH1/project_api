from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
import io
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
class CNN_Brain(nn.Module):
    def __init__(self):
        super(CNN_Brain, self).__init__()
        self.conv_layers1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv_layers2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv_layers3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 28 * 28, 256)
        self.fc2 = nn.Linear(256, 4)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv_layers1(x))))
        x = self.pool(F.relu(self.bn2(self.conv_layers2(x))))
        x = self.pool(F.relu(self.bn3(self.conv_layers3(x))))
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def load_brain_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN_Brain()
    weights = torch.load("cnn_brain_model.pth", map_location=device, weights_only=True)
    model.load_state_dict(weights)
    model.to(device)
    model.eval()
    return model, device

model, device = load_brain_model()

class_names = {0: "glioma", 1: "meningioma", 2: "no tumor", 3: "pituitary"}

data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
])
    
app = FastAPI()

@app.post("/upload-image/")
async def upload_image(file: UploadFile = File(...)):

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    pil_img = Image.open(file.file).convert("RGB")

    img_tensor = data_transforms(pil_img).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        output = model(img_tensor)
        pred_class = output.argmax(dim=1).item()
        probabilities = torch.softmax(output, dim=1)[0]
        confidence = probabilities[pred_class].item() * 100
        predicted_class = class_names[pred_class]

    # Grad-CAM
    target_layers = [model.conv_layers3]
    targets = [ClassifierOutputTarget(pred_class)]

    gray_np = np.array(pil_img.resize((224, 224)).convert("L"))

    rgb_img_for_overlay = np.stack(
        [gray_np, gray_np, gray_np], axis=-1
    ).astype(np.float32) / 255.0

    with torch.enable_grad():

        with GradCAM(model=model, target_layers=target_layers) as cam:

            grayscale_cam = cam(
                input_tensor=img_tensor,
                targets=targets
            )

            grayscale_cam = grayscale_cam[0, :]

            visualization = show_cam_on_image(
                rgb_img_for_overlay,
                grayscale_cam,
                use_rgb=True
            )

    # Create figure
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    ax[0].imshow(gray_np, cmap="gray")
    ax[0].set_title("Original Grayscale Image")
    ax[0].axis("off")

    ax[1].imshow(visualization)
    ax[1].set_title("Grad-CAM Visualization")
    ax[1].axis("off")

    plt.tight_layout()

    # Convert figure to bytes
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)

    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="image/png",
        headers={
            "X-Predicted-Class": predicted_class,
            "X-Confidence": str(round(confidence, 2))
        }
    )