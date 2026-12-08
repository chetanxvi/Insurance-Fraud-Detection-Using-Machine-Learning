import cv2
import numpy as np

# =====================================================
# GENERATE FORENSIC HEATMAP
# =====================================================

def generate_heatmap(

    region_image,

    fft_image,

    edge_image
):

    """
    Generates forensic heatmap
    from FFT and edge anomalies.
    """

    # =============================================
    # RESIZE FFT
    # =============================================

    fft_resized = cv2.resize(

        fft_image,

        (
            region_image.shape[1],
            region_image.shape[0]
        )
    )

    # =============================================
    # RESIZE EDGE MAP
    # =============================================

    edge_resized = cv2.resize(

        edge_image,

        (
            region_image.shape[1],
            region_image.shape[0]
        )
    )

    # =============================================
    # COMBINE MAPS
    # =============================================

    combined = cv2.addWeighted(

        fft_resized,
        0.5,

        edge_resized,
        0.5,

        0
    )

    # =============================================
    # APPLY COLORMAP
    # =============================================

    heatmap = cv2.applyColorMap(

        combined,

        cv2.COLORMAP_JET
    )

    # =============================================
    # BLEND WITH ORIGINAL REGION
    # =============================================

    blended = cv2.addWeighted(

        region_image,
        0.6,

        heatmap,
        0.4,

        0
    )

    return blended