"""NeuroSight - ResNet18 model, checkpoint loading, prediction and Grad-CAM."""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from preprocessing import CLASSES, eval_transform, prepare_image


def build_model(pretrained=True):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, len(CLASSES)))
    return model


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["classes"] != CLASSES:
        raise ValueError("Saved model uses a different class order. Please retrain.")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def predict_with_gradcam(model, image, device):
    """Return (probabilities, processed image, overlay image) for one PIL image."""
    processed = prepare_image(image)
    x = eval_transform(processed).unsqueeze(0).to(device)
    stored = {}
    handle = model.layer4.register_forward_hook(lambda m, i, o: stored.update(features=o))
    try:
        model.eval()
        with torch.enable_grad():
            logits = model(x.requires_grad_(True))
            features = stored["features"]
            grads = torch.autograd.grad(logits[0, logits[0].argmax()], features)[0]
    finally:
        handle.remove()
    probs = logits.softmax(1)[0].detach().cpu().numpy()
    cam = torch.relu((grads.mean(dim=(2, 3), keepdim=True) * features).sum(1))[0]
    cam = cam.detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize(processed.size, Image.BILINEAR)) / 255.0
    heat = np.stack([np.clip(1.5 - np.abs(4 * cam - k), 0, 1) for k in (3, 2, 1)], axis=-1)
    base = np.asarray(processed) / 255.0
    alpha = 0.5 * cam[..., None]
    overlay = Image.fromarray(np.uint8(255 * (base * (1 - alpha) + heat * alpha)))
    return probs, processed, overlay
