import base64
import io
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

CLASS_NAMES = [
    "empty_bunch",
    "overripe",
    "ripe",
    "rotten",
    "underripe",
    "unripe",
]

CLASS_METADATA = {
    "empty_bunch": {
        "label": "Empty Bunch",
        "quality_note": "No fruitlets attached; non-productive biomass.",
    },
    "overripe": {
        "label": "Overripe",
        "quality_note": "Elevated free fatty acid (FFA) risk; immediate processing required.",
    },
    "ripe": {
        "label": "Ripe",
        "quality_note": "Optimal maturity fraction for maximum CPO extraction yield.",
    },
    "rotten": {
        "label": "Rotten",
        "quality_note": "Severe quality degradation; reject from primary milling line.",
    },
    "underripe": {
        "label": "Underripe",
        "quality_note": "Sub-optimal oil content; below standard harvest maturity.",
    },
    "unripe": {
        "label": "Unripe",
        "quality_note": "Minimal oil yield; subject to mill quality penalty.",
    },
}

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PalmRipenessModel(nn.Module):
    def __init__(self, num_classes: int = 6, dropout: float = 0.4):
        super().__init__()
        self.backbone = timm.create_model(
            "tf_efficientnetv2_s.in21k",
            pretrained=False,
            num_classes=0,
            global_pool="avg",
        )
        in_features = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class PalmRipenessInference:
    def __init__(self, checkpoint_path: str = "best_phase2.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = PalmRipenessModel(num_classes=len(CLASS_NAMES))
        self.checkpoint_loaded = False

        ckpt = Path(checkpoint_path)
        if ckpt.exists():
            state_dict = torch.load(ckpt, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.checkpoint_loaded = True

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        self.target_layers = [self.model.backbone.blocks[-1][-1]]

    def predict(self, image: Image.Image) -> Dict:
        rgb_image = image.convert("RGB")
        input_tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        gradcam_b64 = self._generate_gradcam(rgb_image, input_tensor, pred_idx)

        probabilities = {
            cls_name: round(float(prob), 4)
            for cls_name, prob in zip(CLASS_NAMES, probs)
        }

        return {
            "predicted_class": pred_class,
            "display_label": CLASS_METADATA[pred_class]["label"],
            "quality_note": CLASS_METADATA[pred_class]["quality_note"],
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "gradcam_base64": gradcam_b64,
            "checkpoint_loaded": self.checkpoint_loaded,
        }

    def _generate_gradcam(
        self, rgb_image: Image.Image, input_tensor: torch.Tensor, pred_idx: int
    ) -> str:
        cam = GradCAM(model=self.model, target_layers=self.target_layers)
        targets = [ClassifierOutputTarget(pred_idx)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

        resized_rgb = np.array(rgb_image.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
        cam_overlay = show_cam_on_image(resized_rgb, grayscale_cam, use_rgb=True)

        buffer = io.BytesIO()
        Image.fromarray(cam_overlay).save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
