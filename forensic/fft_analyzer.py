import cv2
import numpy as np

# =====================================================
# FFT ANALYSIS FUNCTION
# =====================================================

def analyze_fft(region_image):

    """
    Performs FFT-based forensic analysis
    on an image region.
    """

    # =============================================
    # CONVERT TO GRAYSCALE
    # =============================================

    gray = cv2.cvtColor(
        region_image,
        cv2.COLOR_RGB2GRAY
    )

    # =============================================
    # FFT
    # =============================================

    f = np.fft.fft2(gray)

    fshift = np.fft.fftshift(f)

    # =============================================
    # MAGNITUDE SPECTRUM
    # =============================================

    magnitude = 20 * np.log(
        np.abs(fshift) + 1
    )

    # =============================================
    # NORMALIZE
    # =============================================

    normalized = cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    normalized = normalized.astype(
        np.uint8
    )

    # =============================================
    # FORENSIC SCORE
    # =============================================

    # High variance often means
    # more complex spectral structure

    fft_score = np.var(
        normalized
    )

    # =============================================
    # SUSPICIOUSNESS HEURISTIC
    # =============================================

    # Temporary simple heuristic

    suspicious_score = min(
        fft_score / 50,
        100
    )

    # =============================================
    # RETURN RESULTS
    # =============================================

    return {

        "fft_image": normalized,

        "fft_score": float(
            fft_score
        ),

        "suspicious_score": float(
            suspicious_score
        )
    }