import torch
import torch.nn as nn

import timm

from torchvision import transforms

from PIL import Image

# =====================================================
# DEVICE
# =====================================================

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)

# =====================================================
# LOAD MODEL
# =====================================================

model = timm.create_model(

    "efficientnet_b0",

    pretrained=False,

    num_classes=2
)

# =====================================================
# LOAD WEIGHTS
# =====================================================

model.load_state_dict(

    torch.load(

        "models/best_model.pth",

        map_location=device
    )
)

model.to(device)

model.eval()

print("Deep forensic detector loaded successfully.")

# =====================================================
# TRANSFORMS
# =====================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[0.485, 0.456, 0.406],

        std=[0.229, 0.224, 0.225]
    )
])

# =====================================================
# DEEP DETECTION FUNCTION
# =====================================================

def deep_detect(region_image):

    """
    Deep forensic AI-image detection.
    """

    # =============================================
    # PIL IMAGE
    # =============================================

    image = Image.fromarray(
        region_image
    )

    # =============================================
    # TRANSFORM
    # =============================================

    tensor = transform(
        image
    )

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(device)

    # =============================================
    # INFERENCE
    # =============================================

    with torch.no_grad():

        output = model(
            tensor
        )

        probabilities = torch.softmax(

            output,

            dim=1
        )

        real_prob = probabilities[
            0
        ][0].item()

        fake_prob = probabilities[
            0
        ][1].item()

    # =============================================
    # LABEL
    # =============================================

    if fake_prob > 0.80:

        label = (
            "LIKELY AI-GENERATED"
        )

    elif fake_prob > 0.55:

        label = (
            "SUSPICIOUS"
        )

    else:

        label = (
            "LIKELY AUTHENTIC"
        )

    # =============================================
    # RETURN
    # =============================================

    return {

        "real_probability": float(
            real_prob * 100
        ),

        "fake_probability": float(
            fake_prob * 100
        ),

        "suspicious_score": float(
            fake_prob * 100
        ),

        "label": label
    }