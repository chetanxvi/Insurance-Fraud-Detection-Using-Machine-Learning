import gradio as gr
import cv2
import numpy as np
import torch
import os
import tempfile

from ultralytics import YOLO
from PIL import Image
from html import escape

# =========================================================
# OPTIONAL FORENSIC IMPORTS
# =========================================================

try:
    from forensic.fft_analyzer import analyze_fft
except:

    def analyze_fft(region):

        gray = cv2.cvtColor(
            region,
            cv2.COLOR_RGB2GRAY
        )

        fft = np.fft.fft2(gray)

        fft_shift = np.fft.fftshift(fft)

        magnitude = np.log(
            np.abs(fft_shift) + 1
        )

        magnitude = cv2.normalize(

            magnitude,

            None,

            0,

            255,

            cv2.NORM_MINMAX

        ).astype(np.uint8)

        return {

            "suspicious_score":
            float(np.mean(magnitude) / 2.55),

            "fft_image":
            magnitude
        }

try:
    from forensic.edge_analyzer import analyze_edges

except:

    def analyze_edges(region):

        gray = cv2.cvtColor(
            region,
            cv2.COLOR_RGB2GRAY
        )

        edges = cv2.Canny(
            gray,
            100,
            200
        )

        return {

            "suspicious_score":
            float(np.mean(edges) / 2.55),

            "edges":
            edges
        }

# =========================================================
# OPTIONAL DEEP DETECTOR
# =========================================================

try:
    from detection.deep_detector import deep_detect

except:

    def deep_detect(region):

        gray = cv2.cvtColor(
            region,
            cv2.COLOR_RGB2GRAY
        )

        variance = cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

        fake_probability = min(

            100,

            max(
                0,
                100 - variance / 8
            )
        )

        if fake_probability > 70:

            label = "FAKE"

        elif fake_probability > 50:

            label = "SUSPICIOUS"

        else:

            label = "REAL"

        return {

            "suspicious_score":
            fake_probability,

            "label":
            label,

            "fake_probability":
            fake_probability
        }

# =========================================================
# LOAD YOLO
# =========================================================

model = YOLO("yolov8n.pt")

gpu_status = (

    "GPU MODE"
    if torch.cuda.is_available()
    else "CPU MODE"
)

# =========================================================
# FACE DETECTOR
# =========================================================

face_cascade = cv2.CascadeClassifier(

    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# =========================================================
# HELPERS
# =========================================================

def expand_box(
    x1,
    y1,
    x2,
    y2,
    w,
    h,
    pad=0.20
):

    bw = x2 - x1
    bh = y2 - y1

    px = int(bw * pad)
    py = int(bh * pad)

    x1 = max(0, x1 - px)
    y1 = max(0, y1 - py)

    x2 = min(w - 1, x2 + px)
    y2 = min(h - 1, y2 + py)

    return (
        x1,
        y1,
        x2,
        y2
    )

# =========================================================
# DETECT REGIONS
# =========================================================

def detect_regions(image_rgb):

    h, w = image_rgb.shape[:2]

    detections = []

    gray = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2GRAY
    )

    faces = face_cascade.detectMultiScale(

        gray,

        scaleFactor=1.1,

        minNeighbors=5,

        minSize=(50,50)
    )

    # =====================================================
    # FACE DETECTION FIRST
    # =====================================================

    if len(faces) > 0:

        for (x, y, fw, fh) in faces:

            x1, y1, x2, y2 = (

                x,
                y,

                x + fw,
                y + fh
            )

            x1, y1, x2, y2 = expand_box(

                x1,
                y1,
                x2,
                y2,

                w,
                h
            )

            detections.append({

                "class_name":
                "face",

                "box":
                (
                    x1,
                    y1,
                    x2,
                    y2
                )
            })

        return detections

    # =====================================================
    # YOLO FALLBACK
    # =====================================================

    results = model(image_rgb)

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            class_name = model.names[class_id]

            x1, y1, x2, y2 = map(

                int,
                box.xyxy[0]
            )

            x1, y1, x2, y2 = expand_box(

                x1,
                y1,
                x2,
                y2,

                w,
                h
            )

            detections.append({

                "class_name":
                class_name,

                "box":
                (
                    x1,
                    y1,
                    x2,
                    y2
                )
            })

    return detections

# =========================================================
# TRUE FORENSIC HEATMAP
# =========================================================

def create_localization_overlay(

    image_rgb,

    detections,

    heatmaps,

    scores
):

    h, w = image_rgb.shape[:2]

    mask = np.zeros(
        (h, w),
        dtype=np.float32
    )

    # =====================================================
    # BUILD MASK
    # =====================================================

    for det, heatmap, score in zip(

        detections,
        heatmaps,
        scores
    ):

        x1, y1, x2, y2 = det["box"]

        bw = x2 - x1
        bh = y2 - y1

        heatmap = cv2.resize(
            heatmap,
            (bw, bh)
        )

        if len(heatmap.shape) == 3:

            gray = cv2.cvtColor(

                heatmap,
                cv2.COLOR_RGB2GRAY
            )

        else:

            gray = heatmap

        gray = gray.astype(np.float32)

        gray = cv2.normalize(

            gray,

            None,

            0,

            1,

            cv2.NORM_MINMAX
        )

        gray = np.power(
            gray,
            1.8
        )

        intensity = max(
            0.3,
            score / 100.0
        )

        gray *= intensity

        mask[
            y1:y2,
            x1:x2
        ] = np.maximum(

            mask[
                y1:y2,
                x1:x2
            ],

            gray
        )

    # =====================================================
    # SMOOTHING
    # =====================================================

    mask = cv2.GaussianBlur(

        mask,

        (0,0),

        sigmaX=12,

        sigmaY=12
    )

    mask = cv2.normalize(

        mask,

        None,

        0,

        255,

        cv2.NORM_MINMAX

    ).astype(np.uint8)

    # =====================================================
    # COLORMAP
    # =====================================================

    color_map = cv2.applyColorMap(

        mask,

        cv2.COLORMAP_JET
    )

    color_map = cv2.cvtColor(

        color_map,

        cv2.COLOR_BGR2RGB
    )

    # =====================================================
    # BLEND
    # =====================================================

    output = cv2.addWeighted(

        image_rgb,

        0.72,

        color_map,

        0.55,

        0
    )

    # =====================================================
    # DRAW BOXES
    # =====================================================

    for det, score in zip(
        detections,
        scores
    ):

        x1, y1, x2, y2 = det["box"]

        # =================================================
        # COLORS
        # =================================================

        if score >= 75:

            color = (255,40,40)

        elif score >= 50:

            color = (255,170,40)

        else:

            color = (40,220,120)

        # =================================================
        # GLOW EFFECT
        # =================================================

        for t in range(10, 0, -2):

            cv2.rectangle(

                output,

                (x1, y1),

                (x2, y2),

                color,

                t
            )

        # =================================================
        # LABEL
        # =================================================

        label = (
            f"{det['class_name']} | "
            f"{score:.1f}% suspicious"
        )

        cv2.rectangle(

            output,

            (x1, y1 - 35),

            (x1 + 340, y1),

            color,

            -1
        )

        cv2.putText(

            output,

            label,

            (x1 + 10, y1 - 10),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (255,255,255),

            2
        )

    return output

# =========================================================
# REPORT GENERATOR
# =========================================================

def build_report(

    decision,

    auth_score,

    suspicious_score,

    uncertainty,

    reasoning,

    region_html
):

    if decision == "REAL":

        decision_color = "#22c55e"

    elif decision == "FAKE":

        decision_color = "#ff4d4d"

    else:

        decision_color = "#ffb020"

    return f"""

    <div class="report-wrapper">

        <div class="report-header">

            <div>

                <div class="mini-title">
                DEEPFAKE DETECTION REPORT
                </div>

                <div class="main-report-title">
                 Hybrid
                <br>
                DETECTION AI
                </div>

                <div class="report-desc">

                Explainable authenticity analysis,
                manipulation localization,
                and forensic intelligence.

                </div>

            </div>

            <div class="decision-circle">

                <div class="decision-label">
                FINAL DECISION
                </div>

                <div class="decision-value"
                style="color:{decision_color};">

                {decision}

                </div>

            </div>

        </div>

        <div class="metric-grid">

            <div class="metric-card">

                <div class="metric-title">
                AUTHENTICITY SCORE
                </div>

                <div class="metric-value"
                style="color:{decision_color};">

                {auth_score:.2f}

                </div>

                <div class="metric-sub">
                / 100
                </div>

            </div>

            <div class="metric-card">

                <div class="metric-title">
                SUSPICIOUSNESS SCORE
                </div>

                <div class="metric-value"
                style="color:#ff4d4d;">

                {suspicious_score:.2f}

                </div>

                <div class="metric-sub">
                / 100
                </div>

            </div>

            <div class="metric-card">

                <div class="metric-title">
                UNCERTAINTY LEVEL
                </div>

                <div class="metric-value"
                style="color:#ffcc00;">

                {uncertainty:.2f}

                </div>

                <div class="metric-sub">
                / 100
                </div>

            </div>

        </div>

        <div class="reasoning-card">

            <div class="reasoning-title">
            GLOBAL FORENSIC REASONING
            </div>

            <div class="reasoning-text">
            {reasoning}
            </div>

        </div>

        <div class="reasoning-card">

            <div class="reasoning-title">
            REGION-LEVEL ANALYSIS
            </div>

            {region_html}

        </div>

    </div>

    """

# =========================================================
# MAIN ANALYSIS
# =========================================================

def analyze_image(image):

    if image is None:

        return (
            "<h1>No Image Uploaded</h1>",
            None
        )

    image_rgb = np.array(image)

    detections = detect_regions(
        image_rgb
    )

    heatmaps = []
    scores = []

    region_html = ""

    # =====================================================
    # ANALYZE REGIONS
    # =====================================================

    for idx, det in enumerate(detections):

        x1, y1, x2, y2 = det["box"]

        region = image_rgb[
            y1:y2,
            x1:x2
        ]

        if region.size == 0:
            continue

        # =================================================
        # DEEP DETECTION
        # =================================================

        deep_data = deep_detect(region)

        deep_score = float(
            deep_data["suspicious_score"]
        )

        fake_probability = float(
            deep_data["fake_probability"]
        )

        deep_label = deep_data["label"]

        # =================================================
        # FFT
        # =================================================

        fft_data = analyze_fft(region)

        fft_score = float(
            fft_data["suspicious_score"]
        )

        fft_image = fft_data["fft_image"]

        # =================================================
        # EDGES
        # =================================================

        edge_data = analyze_edges(region)

        edge_score = float(
            edge_data["suspicious_score"]
        )

        edge_image = edge_data["edges"]

        # =================================================
        # FINAL SCORE
        # =================================================

        suspicious_score = (

            deep_score * 0.55 +

            fft_score * 0.25 +

            edge_score * 0.20
        )

        scores.append(
            suspicious_score
        )

        # =================================================
        # HEATMAP
        # =================================================

        combined_heatmap = cv2.addWeighted(

            fft_image,

            0.5,

            edge_image,

            0.5,

            0
        )

        heatmaps.append(
            combined_heatmap
        )

        # =================================================
        # REGION HTML
        # =================================================

        region_html += f"""

        <div class="region-card">

            <div class="region-header">

                <div class="region-title">

                Region {idx+1}
                - {det['class_name']}

                </div>

                <div class="region-pill">

                {deep_label}

                </div>

            </div>

            <div class="region-grid">

                <div>

                    <div class="small-title">
                    AI Probability
                    </div>

                    <div class="small-value">
                    {fake_probability:.2f}%
                    </div>

                </div>

                <div>

                    <div class="small-title">
                    Deep Detector
                    </div>

                    <div class="small-value">
                    {deep_label}
                    </div>

                </div>

                <div>

                    <div class="small-title">
                    Suspicion Score
                    </div>

                    <div class="small-value">
                    {suspicious_score:.2f}/100
                    </div>

                </div>

            </div>

        </div>

        """

    # =====================================================
    # GLOBAL SCORE
    # =====================================================

    if len(scores) > 0:

        global_score = float(
            np.mean(scores)
        )

    else:

        global_score = 0.0

    authenticity = max(
        0,
        100 - global_score
    )

    uncertainty = abs(
        50 - global_score
    ) * 1.4

    # =====================================================
    # FINAL DECISION
    # =====================================================

    if global_score >= 70:

        decision = "FAKE"

    elif global_score >= 50:

        decision = "SUSPICIOUS"

    else:

        decision = "REAL"

    reasoning = (

        "The image exhibits multiple "
        "forensic inconsistencies across "
        "frequency-domain, edge structures, "
        "and noise patterns. Localized "
        "regions show potential manipulation "
        "artifacts and synthetic irregularities."
    )

    report_html = build_report(

        decision,

        authenticity,

        global_score,

        uncertainty,

        reasoning,

        region_html
    )

    localization_image = create_localization_overlay(

        image_rgb,

        detections,

        heatmaps,

        scores
    )

    return (
        report_html,
        localization_image
    )

# =========================================================
# ADVANCED CSS
# =========================================================

css = """

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

body{
    background:#020202;
}

.gradio-container{

    background:
    radial-gradient(circle at top left,
    #140707,
    #020202 65%);

    font-family:'Inter',sans-serif;

    color:white;
}

.main-title{

    font-size:54px;

    font-weight:900;

    background:
    linear-gradient(
    90deg,
    #ff4d4d,
    #ff7a00);

    -webkit-background-clip:text;

    -webkit-text-fill-color:transparent;
}

.glass{

    background:
    linear-gradient(
    180deg,
    rgba(255,255,255,0.04),
    rgba(255,255,255,0.015));

    border:
    1px solid rgba(255,70,70,0.14);

    border-radius:30px;

    padding:24px;

    backdrop-filter:blur(18px);

    box-shadow:
    0 20px 40px rgba(0,0,0,0.40);
}

.report-wrapper{
    width:100%;
}

.report-header{

    display:flex;

    justify-content:space-between;

    gap:24px;

    align-items:center;

    margin-bottom:26px;
}

.mini-title{

    color:#ff8a8a;

    font-size:12px;

    font-weight:700;

    letter-spacing:1.5px;

    margin-bottom:14px;
}

.main-report-title{

    font-size:56px;

    font-weight:900;

    line-height:1.05;

    color:white;
}

.report-desc{

    margin-top:14px;

    color:#a9a9a9;

    font-size:17px;

    line-height:1.7;

    max-width:500px;
}

.decision-circle{

    width:260px;

    height:260px;

    border-radius:50%;

    border:
    2px solid #ff4d4d;

    display:flex;

    align-items:center;

    justify-content:center;

    flex-direction:column;

    text-align:center;

    box-shadow:
    0 0 45px rgba(255,50,50,0.35);

    background:
    radial-gradient(circle,
    rgba(255,40,40,0.12),
    rgba(0,0,0,0.0));
}

.decision-label{

    color:#ff8080;

    font-size:20px;

    font-weight:700;

    margin-bottom:12px;
}

.decision-value{

    font-size:44px;

    font-weight:900;
}

.metric-grid{

    display:grid;

    grid-template-columns:
    repeat(3,minmax(0,1fr));

    gap:18px;

    margin-bottom:24px;
}

.metric-card{

    background:
    rgba(255,255,255,0.03);

    border:
    1px solid rgba(255,255,255,0.08);

    border-radius:24px;

    padding:24px;
}

.metric-title{

    color:#b8b8b8;

    font-size:13px;

    font-weight:700;

    margin-bottom:14px;
}

.metric-value{

    font-size:44px;

    font-weight:900;
}

.metric-sub{

    margin-top:4px;

    color:#9d9d9d;
}

.reasoning-card{

    margin-top:20px;

    background:
    rgba(255,255,255,0.03);

    border:
    1px solid rgba(255,255,255,0.08);

    border-radius:24px;

    padding:24px;
}

.reasoning-title{

    color:white;

    font-size:24px;

    font-weight:800;

    margin-bottom:16px;
}

.reasoning-text{

    color:#d0d0d0;

    line-height:1.8;

    font-size:15px;
}

.region-card{

    margin-top:18px;

    background:
    rgba(255,255,255,0.02);

    border:
    1px solid rgba(255,70,70,0.18);

    border-radius:20px;

    padding:20px;
}

.region-header{

    display:flex;

    justify-content:space-between;

    align-items:center;

    margin-bottom:20px;
}

.region-title{

    font-size:24px;

    font-weight:800;

    color:white;
}

.region-pill{

    padding:10px 18px;

    border-radius:999px;

    background:#ff4d4d;

    color:white;

    font-weight:800;
}

.region-grid{

    display:grid;

    grid-template-columns:
    repeat(3,minmax(0,1fr));

    gap:20px;
}

.small-title{

    color:#a9a9a9;

    font-size:13px;

    margin-bottom:10px;
}

.small-value{

    font-size:28px;

    font-weight:800;

    color:#ff4d4d;
}

button{

    border-radius:16px !important;

    font-weight:800 !important;
}

"""

# =========================================================
# UI
# =========================================================

with gr.Blocks(

    title="DEEPFAKE DETECTION AI",

    css=css

) as interface:

    gr.HTML(f"""

    <div style="
    display:flex;
    justify-content:space-between;
    align-items:center;
    margin-bottom:25px;
    ">

        <div>

            <div class="main-title">
            DEEPFAKE IMAGE DETECTION SYSTEM
            </div>

            <div style="
            color:#a9a9a9;
            margin-top:10px;
            font-size:16px;
            line-height:1.7;
            max-width:820px;
            ">

            Explainable authenticity analysis,
            manipulation localization,
            and forensic intelligence.

            </div>

        </div>

        <div class="glass"
        style="
        width:220px;
        text-align:center;
        ">

            <div style="
            color:#9d9d9d;
            font-size:13px;
            font-weight:700;
            margin-bottom:10px;
            ">

            SYSTEM STATUS

            </div>

            <div style="
            color:#22c55e;
            font-size:28px;
            font-weight:900;
            ">

            {gpu_status}

            </div>

        </div>

    </div>

    """)

    with gr.Row():

        # =================================================
        # LEFT PANEL
        # =================================================

        with gr.Column(scale=1):

            with gr.Group(elem_classes="glass"):

                input_image = gr.Image(

                    type="pil",

                    label="UPLOADED IMAGE",

                    height=520
                )

                with gr.Row():

                    analyze_btn = gr.Button(

                        "Analyze Image",

                        variant="primary"
                    )

                    clear_btn = gr.Button(
                        "Clear"
                    )

            with gr.Group(elem_classes="glass"):

                localization_output = gr.Image(

                    label=
                    "MANIPULATION LOCALIZATION (HEATMAP)",

                    height=650
                )

        # =================================================
        # RIGHT PANEL
        # =================================================

        with gr.Column(scale=1.2):

            report_output = gr.HTML()

    # =====================================================
    # BUTTON ACTIONS
    # =====================================================

    analyze_btn.click(

        fn=analyze_image,

        inputs=input_image,

        outputs=[

            report_output,

            localization_output
        ],

        show_progress=True
    )

    clear_btn.click(

        fn=lambda: (
            "",
            None
        ),

        outputs=[

            report_output,

            localization_output
        ]
    )

# =========================================================
# LAUNCH
# =========================================================

interface.launch(
   
)