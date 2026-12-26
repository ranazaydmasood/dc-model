from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn


class Generator(nn.Module):
    """Generator architecture matching the saved dcgan_generator.pth weights."""

    def __init__(self, latent_dim: int = 100):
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

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        return self.main(noise)


@st.cache_resource
def load_generator():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(__file__).resolve().parent / "dcgan_generator.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model weights: {model_path.name}")

    generator = Generator(latent_dim=100).to(device)
    state_dict = torch.load(model_path, map_location=device)
    generator.load_state_dict(state_dict)
    generator.eval()
    return generator, device


st.set_page_config(page_title="Fashion DCGAN", page_icon="👕")
st.title("Fashion image generator")
st.write("Generate Fashion-MNIST style images using your trained DCGAN generator.")

try:
    generator, device = load_generator()
except FileNotFoundError as error:
    st.error(f"{error}. Put dcgan_generator.pth in the same folder as app.py.")
    st.stop()

image_count = st.slider("Number of images", min_value=1, max_value=16, value=8)
if st.button("Generate images", type="primary"):
    noise = torch.randn(image_count, 100, 1, 1, device=device)
    with torch.inference_mode():
        generated = generator(noise).cpu().squeeze(1)

    columns = st.columns(4)
    for index, image in enumerate(generated):
        # Map generator output from [-1, 1] to [0, 1] for display.
        image = (image.clamp(-1, 1) + 1) / 2
        columns[index % 4].image(image.numpy(), clamp=True, width="stretch")
