
import hashlib
import json
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

# Configure the page before other Streamlit commands.
st.set_page_config(
    page_title="SpoilSpot | Compare Images",
    page_icon="🍏",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stSidebar"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

nav1, nav2 = st.columns(2)

with nav1:
    st.page_link("app.py", label="🍏 App", use_container_width=True)

with nav2:
    st.page_link(
        "pages/2_Compare_Images.py",
        label="🖼️ Compare Images",
        use_container_width=True
    )

st.divider()

# Reuse your existing CNN and prediction functions.
from app import (
    load_model,
    predict,
    show_prediction,
    STYLES,
)

# --------------------------------------------------
# 1. PAGE DESIGN
# --------------------------------------------------

st.markdown(STYLES, unsafe_allow_html=True)

st.markdown("""
<style>
.compare-hero {
    padding: 1rem 0 1.5rem;
    border-bottom: 1px solid #bcc9b8;
    margin-bottom: 1.5rem;
}

.compare-hero h1 {
    font: 500 clamp(2.8rem, 6vw, 5rem)/1 Georgia, serif;
    letter-spacing: -.06em;
    color: #17362a;
    margin: 0;
}

.compare-hero p {
    color: #506356;
    margin-top: .7rem;
}

.compare-panel {
    background: #e6ebdf;
    border: 1px solid #c6d1c4;
    border-radius: 1rem;
    padding: 1.2rem;
}

.compare-result {
    background: #17362b;
    border: 1px solid #214538;
    border-radius: 1rem;
    padding: 1.2rem;
    min-height: 8rem;
}

.compare-result :is(p, span, small) {
    color: #e0ead9;
}

.compare-result h3 {
    color: #d3e6ca;
    font-family: Georgia, serif;
}

.compare-heading {
    color: #17362a;
    font-size: 1.15rem;
    font-weight: 650;
    margin-bottom: .8rem;
}


.st-key-result_panel_one,
.st-key-result_panel_two {
    background: #17362b;
    border: 1px solid #214538;
    border-radius: 1.2rem;
    padding: 1.35rem;
    min-height: 23rem;
}

.st-key-result_panel_one :is(p, small, span),
.st-key-result_panel_two :is(p, small, span) {
    color: #e0ead9 !important;
}

/* ==============================
   FIX TEXT VISIBILITY
   ============================== */

/* Comparison result / success message */
[data-testid="stAlert"] {
    background-color: #17362a !important;
    border: 1px solid #315c46 !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {
    color: #ffffff !important;
}

/* All Streamlit buttons */
.stButton > button {
    background-color: #17362a !important;
    color: #ffffff !important;
    border: 1px solid #17362a !important;
    font-weight: 700 !important;
}

/* Button hover */
.stButton > button:hover {
    background-color: #315c46 !important;
    color: #ffffff !important;
    border-color: #315c46 !important;
}

/* Button text and nested elements */
.stButton > button p,
.stButton > button span {
    color: #ffffff !important;
}

/* Secondary / muted explanatory text */
.caption,
[data-testid="stCaptionContainer"] p {
    color: #506356 !important;
}


</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="compare-hero">
    <h1>Image Comparison</h1>
    <p>Analyze two produce images independently and compare their visible condition.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 2. LOAD EXISTING MODEL CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"

CONFIG_PATH = MODEL_DIR / "config.json"
CHECKPOINT_PATH = MODEL_DIR / "epoch_0008.pt"

missing = [
    path.name
    for path in (CONFIG_PATH, CHECKPOINT_PATH)
    if not path.is_file()
]

if missing:
    st.error("Missing model files: " + ", ".join(missing))
    st.stop()

try:
    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    produce_names = config["produce_names"]
    condition_names = config["condition_names"]
    image_size = config["image_size"]

    if (
        len(produce_names) != 21
        or set(condition_names) != {"fresh", "rotten"}
        or image_size != 224
    ):
        raise ValueError("Unexpected model configuration.")

except (OSError, ValueError, KeyError, TypeError) as error:
    st.error(f"Could not load model configuration: {error}")
    st.stop()


# --------------------------------------------------
# 3. IMAGE PREPARATION
# --------------------------------------------------

def prepare_image(upload):

    if upload is None:
        return None, None

    contents = upload.getvalue()

    image_id = hashlib.sha256(contents).hexdigest()

    try:
        with Image.open(BytesIO(contents)) as source:

            photo = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        return photo, image_id

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError
    ):
        st.error(
            "Unable to open this image. "
            "Please upload a valid JPG, PNG or WebP."
        )

        return None, None


# --------------------------------------------------
# 4. INDEPENDENT ANALYSIS
# --------------------------------------------------

if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = {}


def analyze_image(photo, image_id, side):

    if photo is None:
        return

def analyze_image(photo, image_id, side):

    if photo is None:
        return

    st.session_state.comparison_results.pop(side, None)

    try:
        with st.spinner(f"Analyzing {side}..."):

            model = load_model(
                str(CHECKPOINT_PATH),
                len(produce_names),
                CHECKPOINT_PATH.stat().st_mtime_ns
            )

            produce_scores, condition_scores = predict(
                model, photo, image_size
            )

        st.session_state.comparison_results[side] = (
            image_id,
            produce_scores,
            condition_scores
        )

    except (OSError, RuntimeError, KeyError, ValueError) as error:
        st.error(f"Analysis failed: {error}")


# --------------------------------------------------
# 5. TWO IMAGE UPLOAD PANELS
# --------------------------------------------------

left_column, right_column = st.columns(2, gap="large")


with left_column:

    st.markdown(
        '<div class="compare-heading">IMAGE 01</div>',
        unsafe_allow_html=True
    )

    with st.container(key="compare_left_panel"):

        upload1 = st.file_uploader(
            "Upload first produce image",
            type=["jpg", "jpeg", "png", "webp"],
            key="image_one"
        )

        photo1, id1 = prepare_image(upload1)

        if photo1 is not None:

            st.image(
                photo1,
                caption="First image",
                use_container_width=True
            )

        else:

            st.info("Upload your first image.")

        if st.button(
            "Analyze Image 1",
            type="primary",
            use_container_width=True,
            disabled=photo1 is None,
            key="analyze_one"
        ):

            analyze_image(photo1, id1, "image1")


with right_column:

    st.markdown(
        '<div class="compare-heading">IMAGE 02</div>',
        unsafe_allow_html=True
    )

    with st.container(key="compare_right_panel"):

        upload2 = st.file_uploader(
            "Upload second produce image",
            type=["jpg", "jpeg", "png", "webp"],
            key="image_two"
        )

        photo2, id2 = prepare_image(upload2)

        if photo2 is not None:

            st.image(
                photo2,
                caption="Second image",
                use_container_width=True
            )

        else:

            st.info("Upload your second image.")

        if st.button(
            "Analyze Image 2",
            type="primary",
            use_container_width=True,
            disabled=photo2 is None,
            key="analyze_two"
        ):

            analyze_image(photo2, id2, "image2")


# --------------------------------------------------
# 6. DISPLAY INDIVIDUAL RESULTS
# --------------------------------------------------

st.divider()

st.markdown("## Individual Analysis Results")

result1 = st.session_state.comparison_results.get("image1")
result2 = st.session_state.comparison_results.get("image2")

# Only display results belonging to the currently uploaded image.
valid_result1 = (
    result1
    if result1 and result1[0] == id1
    else None
)

valid_result2 = (
    result2
    if result2 and result2[0] == id2
    else None
)

result_left, result_right = st.columns(2, gap="large")


with result_left:

    with st.container(key="result_panel_one"):

        st.markdown(
            '<div class="result-title">IMAGE 01 RESULT</div>',
            unsafe_allow_html=True
        )

        if valid_result1:

            show_prediction(
                produce_names,
                condition_names,
                valid_result1[1],
                valid_result1[2]
            )

        else:

            st.info("Analyze Image 1 to see its results.")


with result_right:

    with st.container(key="result_panel_two"):

        st.markdown(
            '<div class="result-title">IMAGE 02 RESULT</div>',
            unsafe_allow_html=True
        )

        if valid_result2:

            show_prediction(
                produce_names,
                condition_names,
                valid_result2[1],
                valid_result2[2]
            )

        else:

            st.info("Analyze Image 2 to see its results.")


# --------------------------------------------------
# 7. COMPARISON SUMMARY
# --------------------------------------------------

if valid_result1 and valid_result2:

    st.divider()

    st.markdown("## Comparison Summary")

    p1 = valid_result1[1]
    c1 = valid_result1[2]

    p2 = valid_result2[1]
    c2 = valid_result2[2]

    produce1 = max(
        range(len(produce_names)),
        key=p1.__getitem__
    )

    produce2 = max(
        range(len(produce_names)),
        key=p2.__getitem__
    )

    condition1 = max(
        range(len(condition_names)),
        key=c1.__getitem__
    )

    condition2 = max(
        range(len(condition_names)),
        key=c2.__getitem__
    )

    name1 = produce_names[produce1].replace("_", " ").title()
    name2 = produce_names[produce2].replace("_", " ").title()

    state1 = condition_names[condition1].title()
    state2 = condition_names[condition2].title()

    summary = {
        "Metric": [
            "Identified produce",
            "Predicted condition",
            "Produce score",
            "Condition score"
        ],

        "Image 1": [
            name1,
            state1,
            f"{p1[produce1]:.1%}",
            f"{c1[condition1]:.1%}"
        ],

        "Image 2": [
            name2,
            state2,
            f"{p2[produce2]:.1%}",
            f"{c2[condition2]:.1%}"
        ]
    }

    st.table(summary)

    # Condition comparison
    if state1.lower() == state2.lower():

        st.info(
            f"Both images have the same predicted condition: {state1}."
        )

    else:

        st.success(
            f"Different predicted conditions: "
            f"Image 1 is {state1}, while Image 2 is {state2}."
        )

    st.caption(
        "All scores represent the model's preference among its "
        "trained classes, not a calibrated measure of actual freshness."
    )

else:

    st.info(
        "Upload and analyze both images to unlock the comparison summary."
    )


# --------------------------------------------------
# 8. RESET BUTTON
# --------------------------------------------------

st.divider()

if st.button("Clear comparison results", use_container_width=True):

    st.session_state.comparison_results = {}

    st.session_state.pop("image_one", None)
    st.session_state.pop("image_two", None)

    st.rerun()