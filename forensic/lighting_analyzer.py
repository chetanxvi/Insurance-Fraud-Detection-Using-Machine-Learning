import cv2
import numpy as np

# =====================================================
# LIGHTING CONSISTENCY ANALYZER
# =====================================================

def analyze_lighting(region_image):

    """
    Performs basic lighting consistency analysis.
    """

    # =============================================
    # GRAYSCALE
    # =============================================

    gray = cv2.cvtColor(
        region_image,
        cv2.COLOR_RGB2GRAY
    )

    # =============================================
    # BRIGHTNESS STATISTICS
    # =============================================

    mean_brightness = np.mean(
        gray
    )

    brightness_std = np.std(
        gray
    )

    # =============================================
    # EDGE LIGHTING MAP
    # =============================================

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    lighting_variation = np.var(
        laplacian
    )

    # =============================================
    # HEURISTIC SUSPICIOUSNESS
    # =============================================

    lighting_score = (

        brightness_std * 0.4 +

        lighting_variation * 0.6
    )

    suspicious_score = min(
        lighting_score / 30,
        100
    )

    # =============================================
    # REASONING
    # =============================================

    reasoning = ""

    if suspicious_score > 70:

        reasoning = (

            "Strong lighting inconsistencies detected. "
            "Possible synthetic illumination artifacts."
        )

    elif suspicious_score > 40:

        reasoning = (

            "Moderate lighting irregularities observed."
        )

    else:

        reasoning = (

            "Lighting appears relatively natural."
        )

    # =============================================
    # RETURN
    # =============================================

    return {

        "mean_brightness": float(
            mean_brightness
        ),

        "brightness_std": float(
            brightness_std
        ),

        "lighting_variation": float(
            lighting_variation
        ),

        "lighting_score": float(
            suspicious_score
        ),

        "lighting_reasoning": reasoning
    }