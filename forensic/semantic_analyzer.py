# =====================================================
# SEMANTIC FORENSIC ANALYZER
# =====================================================

def analyze_semantics(

    class_name,

    region_shape
):

    """
    Performs basic semantic realism analysis.
    """

    height = region_shape[0]

    width = region_shape[1]

    # =============================================
    # ASPECT RATIO
    # =============================================

    aspect_ratio = width / (height + 1)

    # =============================================
    # INITIAL SCORE
    # =============================================

    semantic_score = 0

    reasoning = ""

    # =============================================
    # HUMAN ANALYSIS
    # =============================================

    if class_name == "person":

        # Extremely abnormal proportions

        if aspect_ratio > 1.2:

            semantic_score += 40

            reasoning += (

                "Unusual human body proportions detected. "
            )

        elif aspect_ratio < 0.2:

            semantic_score += 50

            reasoning += (

                "Extremely narrow human structure detected. "
            )

    # =============================================
    # VEHICLE ANALYSIS
    # =============================================

    elif class_name in [

        "car",
        "truck",
        "bus"
    ]:

        if aspect_ratio < 0.5:

            semantic_score += 35

            reasoning += (

                "Vehicle geometry appears inconsistent. "
            )

    # =============================================
    # ANIMAL ANALYSIS
    # =============================================

    elif class_name in [

        "dog",
        "cat",
        "horse"
    ]:

        if aspect_ratio > 2:

            semantic_score += 30

            reasoning += (

                "Animal body proportions appear unrealistic. "
            )

    # =============================================
    # DEFAULT REASONING
    # =============================================

    if reasoning == "":

        reasoning = (

            "No major semantic inconsistencies detected."
        )

    # =============================================
    # RETURN
    # =============================================

    return {

        "semantic_score": float(
            semantic_score
        ),

        "semantic_reasoning": reasoning
    }