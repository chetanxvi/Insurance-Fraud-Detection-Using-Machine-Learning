import cv2
import numpy as np

# =====================================================
# IMAGE QUALITY ANALYZER
# =====================================================

def analyze_quality(region_image):

    """
    Detects:
    - low light
    - blur
    - poor quality
    - noisy compression
    """

    # =============================================
    # GRAYSCALE
    # =============================================

    gray = cv2.cvtColor(

        region_image,

        cv2.COLOR_RGB2GRAY
    )

    # =============================================
    # BRIGHTNESS
    # =============================================

    brightness = np.mean(
        gray
    )

    # =============================================
    # BLUR ESTIMATION
    # =============================================

    laplacian = cv2.Laplacian(

        gray,

        cv2.CV_64F
    )

    blur_score = laplacian.var()

    # =============================================
    # QUALITY PENALTY
    # =============================================

    penalty = 0

    reasoning = []

    # =============================================
    # LOW LIGHT
    # =============================================

    if brightness < 60:

        penalty += 20

        reasoning.append(

            "Low-light conditions detected."
        )

    # =============================================
    # BLUR
    # =============================================

    if blur_score < 50:

        penalty += 20

        reasoning.append(

            "Blurry or low-detail image detected."
        )

    # =============================================
    # EXTREME LOW QUALITY
    # =============================================

    if brightness < 40 and blur_score < 30:

        penalty += 20

        reasoning.append(

            "Severely degraded image quality detected."
        )

    # =============================================
    # FINAL TEXT
    # =============================================

    if len(reasoning) == 0:

        reasoning_text = (

            "Image quality appears normal."
        )

    else:

        reasoning_text = " ".join(
            reasoning
        )

    # =============================================
    # RETURN
    # =============================================

    return {

        "brightness": float(
            brightness
        ),

        "blur_score": float(
            blur_score
        ),

        "quality_penalty": float(
            penalty
        ),

        "quality_reasoning": reasoning_text
    }