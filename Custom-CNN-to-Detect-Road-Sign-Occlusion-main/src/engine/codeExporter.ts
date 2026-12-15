import type { ModelConfig } from '../types/perception';
import { GTSRB_CLASSES } from './signRenderer';

export function generatePyTorchCode(config: ModelConfig): string {
  const numClasses = GTSRB_CLASSES.length;
  const channels = Array.from(
    { length: config.numConvBlocks },
    (_, i) => config.baseFilters * Math.pow(2, i)
  );
  const lastChannels = channels[channels.length - 1];
  const spatial = Math.max(2, Math.floor(config.inputSize / Math.pow(2, config.numConvBlocks)));

  return `"""
Dual-Head CNN for GTSRB Road Sign Classification & Occlusion Detection (PyTorch)
Generated from SignGuard Perception Lab configuration
"""
import random
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score


class SyntheticOcclusionTransform:
    """Overlays synthetic leaves, mud splatters, or graffiti onto traffic sign PIL images."""
    def __init__(self, p_occlude=0.5, occlusion_threshold=${config.occlusionLabelThreshold.toFixed(2)}):
        self.p_occlude = p_occlude
        self.occlusion_threshold = occlusion_threshold

    def __call__(self, img: Image.Image):
        w, h = img.size
        if random.random() > self.p_occlude:
            return img, 0.0  # Unoccluded

        mask = Image.new("L", (w, h), 0)
        draw_img = ImageDraw.Draw(img)
        draw_mask = ImageDraw.Draw(mask)
        occluder_kind = random.choice(["leaves", "mud", "graffiti"])
        num_stamps = random.randint(2, 5)

        for _ in range(num_stamps):
            cx, cy = random.randint(int(w * 0.2), int(w * 0.8)), random.randint(int(h * 0.2), int(h * 0.8))
            rx, ry = random.randint(int(w * 0.12), int(w * 0.25)), random.randint(int(h * 0.08), int(h * 0.22))
            if occluder_kind == "leaves":
                color = random.choice([(21, 128, 61), (63, 98, 18), (161, 98, 7)])
                draw_img.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=color)
                draw_mask.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
            elif occluder_kind == "mud":
                color = random.choice([(69, 26, 3), (120, 53, 15), (87, 83, 78)])
                draw_img.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=color)
                draw_mask.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
            else:  # graffiti stroke
                color = random.choice([(219, 39, 119), (2, 132, 199), (24, 24, 27)])
                x2, y2 = random.randint(0, w), random.randint(0, h)
                width = max(2, int(w * 0.08))
                draw_img.line([cx, cy, x2, y2], fill=color, width=width)
                draw_mask.line([cx, cy, x2, y2], fill=255, width=width)

        occ_ratio = float((np.array(mask) > 128).mean())
        is_occluded = 1.0 if occ_ratio >= self.occlusion_threshold else 0.0
        return img, is_occluded


class OccludedGTSRBDataset(Dataset):
    def __init__(self, root="./data", split="train"):
        self.base = datasets.GTSRB(root=root, split=split, download=True)
        self.occ_transform = SyntheticOcclusionTransform(p_occlude=0.5)
        self.to_tensor = transforms.Compose([
            transforms.Resize((${config.inputSize}, ${config.inputSize})),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        img = img.copy()
        img, is_occluded = self.occ_transform(img)
        return self.to_tensor(img), torch.tensor(label, dtype=torch.long), torch.tensor(is_occluded, dtype=torch.float32)


class DualHeadSignOcclusionCNN(nn.Module):
    def __init__(self, num_classes=${numClasses}, dropout_rate=${config.dropoutRate.toFixed(2)}):
        super().__init__()
        channels = [3, ${channels.join(', ')}]
        blocks = []
        for i in range(len(channels) - 1):
            blocks.extend([
                nn.Conv2d(channels[i], channels[i + 1], kernel_size=3, padding=1),
                nn.BatchNorm2d(channels[i + 1]),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
        self.backbone = nn.Sequential(*blocks)
        self.shared_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(${lastChannels} * ${spatial} * ${spatial}, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
        )
        # Head A: Multi-class Sign Classification
        self.sign_head = nn.Linear(128, num_classes)
        # Head B: Binary Occlusion Detection
        self.occlusion_head = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        features = self.shared_fc(self.backbone(x))
        sign_logits = self.sign_head(features)
        occ_logit = self.occlusion_head(features).squeeze(-1)
        return sign_logits, occ_logit


def evaluate(model, loader, device, occ_threshold=0.5):
    model.eval()
    cls_correct, total = 0, 0
    y_true_occ, y_prob_occ = [], []

    with torch.no_grad():
        for x, y_cls, y_occ in loader:
            x, y_cls = x.to(device), y_cls.to(device)
            sign_logits, occ_logit = model(x)
            cls_correct += (sign_logits.argmax(dim=1) == y_cls).sum().item()
            total += x.size(0)
            y_true_occ.extend(y_occ.numpy().tolist())
            y_prob_occ.extend(torch.sigmoid(occ_logit).cpu().numpy().tolist())

    y_pred_occ = [1 if p >= occ_threshold else 0 for p in y_prob_occ]
    precision = precision_score(y_true_occ, y_pred_occ, zero_division=0)
    recall = recall_score(y_true_occ, y_pred_occ, zero_division=0)
    f1 = f1_score(y_true_occ, y_pred_occ, zero_division=0)
    pr_auc = average_precision_score(y_true_occ, y_prob_occ)
    print(f"Sign Acc: {cls_correct / total:.4f} | Occ Precision: {precision:.4f} | Occ Recall: {recall:.4f} | F1: {f1:.4f} | PR-AUC: {pr_auc:.4f}")


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualHeadSignOcclusionCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=${config.learningRate})
    cls_criterion = nn.CrossEntropyLoss()
    occ_criterion = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(OccludedGTSRBDataset(split="train"), batch_size=${config.batchSize}, shuffle=True)
    test_loader = DataLoader(OccludedGTSRBDataset(split="test"), batch_size=${config.batchSize})

    for epoch in range(1, ${config.epochs} + 1):
        model.train()
        for x, y_cls, y_occ in train_loader:
            x, y_cls, y_occ = x.to(device), y_cls.to(device), y_occ.to(device)
            optimizer.zero_grad()
            sign_logits, occ_logit = model(x)
            loss = ${config.clsLossWeight.toFixed(2)} * cls_criterion(sign_logits, y_cls) + ${config.occLossWeight.toFixed(2)} * occ_criterion(occ_logit, y_occ)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch}/${config.epochs}")
        evaluate(model, test_loader, device)


if __name__ == "__main__":
    train()
`;
}

export function generateTensorFlowCode(config: ModelConfig): string {
  const numClasses = GTSRB_CLASSES.length;
  const blockCode = Array.from({ length: config.numConvBlocks }, (_, i) => {
    const filters = config.baseFilters * Math.pow(2, i);
    return `    x = layers.Conv2D(${filters}, 3, padding="same", activation="relu", name="conv_${i + 1}")(x)
    x = layers.BatchNormalization(name="bn_${i + 1}")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool_${i + 1}")(x)`;
  }).join('\n\n');

  return `"""
Dual-Head CNN for GTSRB Road Sign Classification & Occlusion Detection (TensorFlow / Keras)
Generated from SignGuard Perception Lab configuration
"""
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_dual_head_cnn(
    input_shape=(${config.inputSize}, ${config.inputSize}, 3),
    num_classes=${numClasses},
    dropout_rate=${config.dropoutRate.toFixed(2)},
):
    inputs = layers.Input(shape=input_shape, name="input_rgb")
    x = inputs

${blockCode}

    x = layers.Flatten(name="shared_flatten")(x)
    x = layers.Dense(128, activation="relu", name="shared_latent")(x)
    x = layers.Dropout(dropout_rate, name="shared_dropout")(x)

    # Head A: Traffic Sign Classification
    sign_class = layers.Dense(num_classes, activation="softmax", name="sign_class")(x)

    # Head B: Binary Occlusion Detection
    occ_hidden = layers.Dense(32, activation="relu", name="occlusion_hidden")(x)
    occlusion_prob = layers.Dense(1, activation="sigmoid", name="occlusion_prob")(occ_hidden)

    model = Model(inputs=inputs, outputs=[sign_class, occlusion_prob], name="dual_head_sign_occlusion_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=${config.learningRate}),
        loss={
            "sign_class": "categorical_crossentropy",
            "occlusion_prob": "binary_crossentropy",
        },
        loss_weights={
            "sign_class": ${config.clsLossWeight.toFixed(2)},
            "occlusion_prob": ${config.occLossWeight.toFixed(2)},
        },
        metrics={
            "sign_class": ["accuracy"],
            "occlusion_prob": [
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
            ],
        },
    )
    return model


if __name__ == "__main__":
    model = build_dual_head_cnn()
    model.summary()
`;
}
