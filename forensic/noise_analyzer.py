import cv2
import numpy as np

# =====================================================
# ADVANCED CAMERA NOISE ANALYZER
# =====================================================

def analyze_noise(region_image):

    """
    Advanced forensic noise analysis.

    Detects:
    - synthetic smoothness
    - abnormal denoising
    - missing sensor noise
    - texture inconsistency
    - diffusion artifacts
    """

    # =============================================
    # GRAYSCALE
    # =============================================

    gray = cv2.cvtColor(
        region_image,
        cv2.COLOR_RGB2GRAY
    )

    # =============================================
    # GAUSSIAN BLUR
    # =============================================

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # =============================================
    # NOISE RESIDUAL
    # =============================================

    residual = cv2.absdiff(
        gray,
        blurred
    )

    # =============================================
    # BASIC NOISE STATS
    # =============================================

    noise_mean = np.mean(
        residual
    )

    noise_variance = np.var(
        residual
    )

    # =============================================
    # LAPLACIAN VARIANCE
    # =============================================

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    laplacian_variance = np.var(
        laplacian
    )

    # =============================================
    # ENTROPY ESTIMATION
    # =============================================

    histogram = cv2.calcHist(

        [gray],

        [0],

        None,

        [256],

        [0, 256]
    )

    histogram = histogram / histogram.sum()

    entropy = -np.sum(

        histogram *

        np.log2(
            histogram + 1e-7
        )
    )

    # =============================================
    # HIGH-FREQUENCY ANALYSIS
    # =============================================

    fft = np.fft.fft2(gray)

    fft_shift = np.fft.fftshift(
        fft
    )

    magnitude = np.abs(
        fft_shift
    )

    high_frequency_energy = np.mean(
        magnitude
    )

    # =============================================
    # INITIAL SCORE
    # =============================================

    suspicious_score = 0

    reasoning = []

    # =============================================
    # LOW NOISE DETECTION
    # =============================================

    if noise_variance < 40:

        suspicious_score += 30

        reasoning.append(

            "Extremely low natural sensor noise detected."
        )

    elif noise_variance < 100:

        suspicious_score += 20

        reasoning.append(

            "Reduced camera-noise variation observed."
        )

    # =============================================
    # OVER-SMOOTHNESS
    # =============================================

    if laplacian_variance < 20:

        suspicious_score += 30

        reasoning.append(

            "Abnormally smooth texture structure detected."
        )

    elif laplacian_variance < 50:

        suspicious_score += 15

        reasoning.append(

            "Possible diffusion smoothing artifacts detected."
        )

    # =============================================
    # LOW ENTROPY
    # =============================================

    if entropy < 4.5:

        suspicious_score += 20

        reasoning.append(

            "Low texture randomness observed."
        )

    # =============================================
    # HIGH-FREQUENCY DEFICIENCY
    # =============================================

    if high_frequency_energy < 5000:

        suspicious_score += 20

        reasoning.append(

            "Weak high-frequency camera details detected."
        )

    # =============================================
    # NORMALIZATION
    # =============================================

    suspicious_score = min(
        suspicious_score,
        100
    )

    # =============================================
    # FINAL REASONING
    # =============================================

    if len(reasoning) == 0:

        reasoning_text = (

            "Natural camera-noise characteristics detected."
        )

    else:

        reasoning_text = " ".join(
            reasoning
        )

    # =============================================
    # CREATE VISUAL NOISE MAP
    # =============================================

    noise_map = cv2.normalize(

        residual,

        None,

        0,

        255,

        cv2.NORM_MINMAX
    )

    noise_map = noise_map.astype(
        np.uint8
    )

    # =============================================
    # RETURN
    # =============================================

    return {

        "noise_mean": float(
            noise_mean
        ),

        "noise_variance": float(
            noise_variance
        ),

        "laplacian_variance": float(
            laplacian_variance
        ),

        "entropy": float(
            entropy
        ),

        "high_frequency_energy": float(
            high_frequency_energy
        ),

        "noise_score": float(
            suspicious_score
        ),

        "noise_reasoning": reasoning_text,

        "noise_map": noise_map
    }