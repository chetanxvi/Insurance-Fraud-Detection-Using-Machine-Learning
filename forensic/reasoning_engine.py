# =====================================================
# FORENSIC REASONING ENGINE
# =====================================================

def generate_reasoning(

    forensic_objects
):

    """
    Generates global forensic reasoning
    from all analyzed regions.
    """

    # =============================================
    # NO OBJECTS
    # =============================================

    if len(forensic_objects) == 0:

        return {

            "global_score": 0,

            "global_status": "NO OBJECTS",

            "reasoning": (
                "No detectable forensic regions found."
            )
        }

    # =============================================
    # GLOBAL SCORE
    # =============================================

    scores = [

        obj["suspicious_score"]

        for obj in forensic_objects
    ]

    global_score = sum(
        scores
    ) / len(scores)

    # =============================================
    # GLOBAL STATUS
    # =============================================

    if global_score > 75:

        global_status = (
            "HIGHLY SUSPICIOUS"
        )

    elif global_score > 40:

        global_status = (
            "MODERATELY SUSPICIOUS"
        )

    else:

        global_status = (
            "LOW SUSPICIOUSNESS"
        )

    # =============================================
    # REASONING TEXT
    # =============================================

    reasoning = ""

    if global_score > 75:

        reasoning += (

            "Image contains strong forensic "
            "anomalies across multiple regions. "

            "Spectral and edge inconsistencies "
            "suggest possible synthetic generation "
            "or manipulation.\n\n"
        )

    elif global_score > 40:

        reasoning += (

            "Image shows moderate forensic "
            "irregularities. "

            "Some regions contain suspicious "
            "frequency or texture characteristics.\n\n"
        )

    else:

        reasoning += (

            "Image appears relatively natural "
            "under current forensic analysis.\n\n"
        )

    # =============================================
    # OBJECT DETAILS
    # =============================================

    reasoning += (
        "Region-Level Summary:\n\n"
    )

    for obj in forensic_objects:

        reasoning += (

            f"- {obj['class_name']} | "

            f"Suspiciousness: "

            f"{obj['suspicious_score']:.2f}\n"
        )

    # =============================================
    # RETURN
    # =============================================

    return {

        "global_score": float(
            global_score
        ),

        "global_status": global_status,

        "reasoning": reasoning
    }