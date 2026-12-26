from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image

LATENT_DIM = 100
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


class Generator(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, 4, 1, 0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 3, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 1, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, noise):
        return self.main(noise)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, image):
        return self.main(image).view(-1, 1)


class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, image):
        return self.classifier(self.features(image))


@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = Path(__file__).resolve().parent
    model_specs = {
        "generator": (Generator().to(device), "dcgan_generator.pth"),
        "discriminator": (Discriminator().to(device), "dcgan_discriminator.pth"),
        "classifier": (FashionCNN().to(device), "fashion_cnn.pth"),
    }
    models = {}
    for name, (model, filename) in model_specs.items():
        path = folder / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {filename}; upload it beside app.py.")
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        models[name] = model
    return models, device


def show_analysis(image_tensor, models, device):
    image_tensor = image_tensor.to(device)
    with torch.inference_mode():
        logits = models["classifier"](image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        class_index = int(torch.argmax(probabilities).item())
        real_score = float(models["discriminator"](image_tensor).item())

    st.image(image_tensor[0, 0].cpu().numpy(), caption="28×28 grayscale input", clamp=True, width=220)
    st.subheader(f"Predicted class: {CLASS_NAMES[class_index]}")
    st.write(f"CNN class confidence: {probabilities[class_index].item():.1%}")
    st.write(f"Discriminator score for real: {real_score:.1%}")
    st.caption("The real/fake score is a discriminator estimate, not a reliable authenticity check. It is intended for Fashion-MNIST-style images.")


st.set_page_config(page_title="Fashion DCGAN Lab", page_icon="👕")
st.title("Fashion DCGAN: generate and analyze")
st.write("Generate a clothing image or upload a 28×28-style image to classify it and see the discriminator score.")

try:
    models, device = load_models()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

mode = st.radio("Choose an action", ["Generate an image", "Analyze an uploaded image"], horizontal=True)

if mode == "Generate an image":
    if st.button("Generate and analyze", type="primary"):
        noise = torch.randn(1, LATENT_DIM, 1, 1, device=device)
        with torch.inference_mode():
            generated = models["generator"](noise)
        display_image = ((generated[0, 0].cpu() + 1) / 2).clamp(0, 1)
        st.image(display_image.numpy(), caption="Generated Fashion-MNIST-style image", clamp=True, width=280)
        # The discriminator was trained on pixels in [0, 1], so score this display-range image.
        show_analysis(display_image[None, None], models, device)
else:
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        pil_image = Image.open(uploaded).convert("L").resize((28, 28), Image.Resampling.LANCZOS)
        array = np.asarray(pil_image, dtype=np.float32) / 255.0
        st.image(pil_image, caption="Resized grayscale input", width=220)
        if st.button("Classify and score image", type="primary"):
            tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0)
            show_analysis(tensor, models, device)
