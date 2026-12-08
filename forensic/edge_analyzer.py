import cv2
import numpy as np

# =====================================================
# EDGE ANALYSIS FUNCTION
# =====================================================

def analyze_edges(region_image):

    """
    Performs edge-based forensic analysis.
    """

    # =============================================
    # GRAYSCALE
    # =============================================

    gray = cv2.cvtColor(
        region_image,
        cv2.COLOR_RGB2GRAY
    )

    # =============================================
    # CANNY EDGE DETECTION
    # =============================================

    edges = cv2.Canny(
        gray,
        100,
        200
    )

    # =============================================
    # EDGE DENSITY
    # =============================================

    edge_density = np.mean(
        edges
    )

    # =============================================
    # TEXTURE VARIANCE
    # =============================================

    texture_variance = np.var(
        gray
    )

    # =============================================
    # SIMPLE HEURISTIC
    # =============================================

    edge_score = (
        edge_density * 0.6 +
        texture_variance * 0.4
    )

    suspicious_score = min(
        edge_score / 20,
        100
    )

    # =============================================
    # RETURN
    # =============================================

    return {

        "edges": edges,

        "edge_density": float(
            edge_density
        ),

        "texture_variance": float(
            texture_variance
        ),

        "suspicious_score": float(
            suspicious_score
        )
    }