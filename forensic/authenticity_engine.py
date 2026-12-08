# =====================================================
# AUTHENTICITY ESTIMATION ENGINE
# =====================================================

def estimate_authenticity(

    suspicious_score
):

    """
    Estimates image authenticity confidence.
    """

    # =============================================
    # AUTHENTICITY SCORE
    # =============================================

    authenticity_score = max(
        0,
        100 - suspicious_score
    )

    # =============================================
    # UNCERTAINTY
    # =============================================

    uncertainty = abs(
        suspicious_score - 50
    )

    uncertainty = 100 - (
        uncertainty * 2
    )

    uncertainty = max(
        0,
        uncertainty
    )

    # =============================================
    # FINAL LABEL
    # =============================================

    if suspicious_score > 75:

        label = (
            "LIKELY MANIPULATED"
        )

    elif suspicious_score > 55:

        label = (
            "SUSPICIOUS"
        )

    elif suspicious_score > 40:

        label = (
            "UNCERTAIN"
        )

    else:

        label = (
            "LIKELY AUTHENTIC"
        )

    # =============================================
    # RETURN
    # =============================================

    return {

        "authenticity_score": float(
            authenticity_score
        ),

        "uncertainty": float(
            uncertainty
        ),

        "label": label
    }