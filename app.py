"""Streamlit interface for the MediScript academic prototype.

The page wires together preprocessing, line segmentation, TrOCR recognition,
and dictionary name suggestions. Importing this module does not load model
weights. Recognition runs only after the Analyze button is pressed.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from medicine_matching import (
    load_medicines,
    normalize_text,
    suggest_medicines_in_line,
)
from preprocessing import preprocess_image
from recognition import get_device, load_model, recognize_text
from segmentation import (
    create_blue_ink_mask,
    crop_roi,
    draw_line_boxes,
    segment_lines,
)

SAMPLE_IMAGE_PATH = Path(__file__).resolve().parent / "samples" / "synthetic_three_lines.png"
MEDICINE_LIST_PATH = Path(__file__).resolve().parent / "data" / "medicines.txt"

MODE_SINGLE = "Single-line recognition"
MODE_MULTI = "Automatic multi-line segmentation"
IMAGE_SAMPLE = "Synthetic three-line sample"
IMAGE_UPLOAD = "Upload an image"

DEFAULT_MIN_PIXELS = 3
DEFAULT_MIN_HEIGHT = 10
DEFAULT_MERGE_GAP = 5
DEFAULT_PADDING = 8
DEFAULT_SIMILARITY = 75


def read_rgb_image(source):
    """Read a PNG or JPEG file as a contiguous RGB uint8 array.

    Args:
        source: Filesystem path or a binary file object.

    Returns:
        Array of shape (height, width, 3) and dtype uint8.

    Raises:
        ValueError: The file is missing, unreadable, or not an image.
    """
    try:
        with Image.open(source) as pil_image:
            rgb_image = pil_image.convert("RGB")
            array = np.asarray(rgb_image)
    except (OSError, UnidentifiedImageError, ValueError) as error:
        raise ValueError("The file is not a readable PNG or JPEG image.") from error
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("The file is not a readable PNG or JPEG image.")
    return np.ascontiguousarray(array)


def prepare_recognition_inputs(
    image,
    mode,
    use_preprocessing,
    use_blur,
    use_contrast,
    use_threshold,
    min_pixels,
    min_height,
    merge_gap,
    padding,
    mask=None,
):
    """Build the line images that recognition will receive.

    Multi-line mode crops the original RGB image with segment_lines. The
    annotated box drawing is never created here and is never returned.
    Preprocessing, when enabled, is applied to each crop.

    Args:
        image: RGB uint8 page.
        mode: MODE_SINGLE or MODE_MULTI.
        use_preprocessing: When False, each original crop is kept.
        use_blur: Pass-through to preprocess_image.
        use_contrast: Pass-through to preprocess_image.
        use_threshold: Pass-through to preprocess_image.
        min_pixels: Segmentation foreground-pixel minimum.
        min_height: Segmentation minimum line height.
        merge_gap: Segmentation gap that still counts as one line.
        padding: Pixels added around each detected line.
        mask: Optional line-detection mask. None keeps the Otsu mask.

    Returns:
        One dictionary per line, top to bottom, with keys line_number, box,
        original_crop, and recognition_image. Empty when multi-line mode
        finds no text.
    """
    if mode == MODE_SINGLE:
        height, width = image.shape[:2]
        crops = [
            {
                "box": (0, 0, width, height),
                "original_crop": image.copy(),
            }
        ]
    elif mode == MODE_MULTI:
        detected = segment_lines(
            image,
            min_pixels=min_pixels,
            min_height=min_height,
            merge_gap=merge_gap,
            padding=padding,
            mask=mask,
        )
        crops = [
            {"box": line["box"], "original_crop": line["image"]}
            for line in detected
        ]
    else:
        raise ValueError(f"Unknown recognition mode: {mode}")

    prepared = []
    for line_number, crop in enumerate(crops, start=1):
        prepared.append(
            {
                "line_number": line_number,
                "box": crop["box"],
                "original_crop": crop["original_crop"],
                "recognition_image": _image_for_recognition(
                    crop["original_crop"],
                    use_preprocessing,
                    use_blur,
                    use_contrast,
                    use_threshold,
                ),
            }
        )
    return prepared


def processing_signature(image, mode, settings):
    """Identify the image and processing settings used for one analysis.

    Reviewed text is intentionally absent. Editing a result does not change
    this value, so the interface can keep the same OCR output on screen.
    """
    digest = hashlib.sha256()
    contiguous = np.ascontiguousarray(image)
    digest.update(contiguous.tobytes())
    digest.update(str(contiguous.shape).encode("utf-8"))
    payload = {"mode": mode, **settings}
    digest.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def medication_name_tokens(text):
    """Return the words used for a medication-name check.

    Punctuation is removed first, so a trailing period does not count as a
    second word. This uses the same normalization as dictionary matching.
    """
    return normalize_text(text).split()


def build_export_text(lines):
    """Format original OCR and reviewed text as a UTF-8 document body.

    Args:
        lines: Dictionaries with line_number, original_text, and reviewed_text.

    Returns:
        The export document as a string.
    """
    header = (
        "MediScript export\n"
        "Experimental academic prototype for synthetic prescriptions only.\n"
        "Not for clinical use.\n"
        "Original OCR is the text returned by the model.\n"
        "Reviewed text may contain manual edits.\n"
        "Dictionary suggestions are not included and were not applied automatically.\n"
    )
    blocks = [header]
    for line in lines:
        blocks.append(
            f"Line {line['line_number']}\n"
            f"Original OCR: {line['original_text']}\n"
            f"Reviewed text: {line['reviewed_text']}\n"
        )
    return "\n".join(blocks)


def _image_for_recognition(crop, use_preprocessing, use_blur, use_contrast, use_threshold):
    """Return the array that recognize_text should see for one line."""
    if not use_preprocessing:
        return crop.copy()
    return preprocess_image(
        crop,
        use_blur=use_blur,
        use_contrast=use_contrast,
        use_threshold=use_threshold,
    )


@st.cache_resource
def load_recognition_model():
    """Load TrOCR once and reuse it for later Analyze clicks."""
    device = get_device()
    processor, model = load_model(device)
    return processor, model, device


@st.cache_data
def load_medicine_names():
    """Read the experimental medication list once per process."""
    return load_medicines(MEDICINE_LIST_PATH)


def _reset_reviewed_text(lines):
    """Replace editable fields with the new OCR strings."""
    previous_count = st.session_state.get("reviewed_count", 0)
    for index, line in enumerate(lines):
        st.session_state[f"reviewed_{index}"] = line["original_text"]
    for index in range(len(lines), previous_count):
        st.session_state.pop(f"reviewed_{index}", None)
    st.session_state.reviewed_count = len(lines)


def _store_analysis(signature, device_name, prepared_lines, recognized_texts, annotated):
    """Save one Analyze run. Later widget edits leave this OCR text in place."""
    stored_lines = []
    for line, original_text in zip(prepared_lines, recognized_texts):
        stored_lines.append(
            {
                "line_number": line["line_number"],
                "box": line["box"],
                "original_text": original_text,
                "recognition_image": line["recognition_image"],
            }
        )
    st.session_state.analysis = {
        "signature": signature,
        "device": device_name,
        "lines": stored_lines,
        "annotated": annotated,
    }
    _reset_reviewed_text(stored_lines)


def _render_sidebar():
    """Collect image source and processing controls."""
    st.sidebar.header("Input")
    image_source = st.sidebar.radio("Image source", [IMAGE_SAMPLE, IMAGE_UPLOAD])
    uploaded_file = None
    if image_source == IMAGE_UPLOAD:
        uploaded_file = st.sidebar.file_uploader(
            "PNG, JPG, or JPEG",
            type=["png", "jpg", "jpeg"],
        )

    st.sidebar.header("Recognition mode")
    mode = st.sidebar.radio("Mode", [MODE_MULTI, MODE_SINGLE])

    st.sidebar.header("Preprocessing")
    st.sidebar.caption(
        "Turning preprocessing on always converts the line to grayscale. "
        "These steps do not by themselves prove better recognition."
    )
    use_preprocessing = st.sidebar.checkbox("Enable preprocessing", value=True)
    use_blur = st.sidebar.checkbox(
        "Gaussian blur",
        value=True,
        disabled=not use_preprocessing,
    )
    use_contrast = st.sidebar.checkbox(
        "CLAHE contrast enhancement",
        value=True,
        disabled=not use_preprocessing,
    )
    use_threshold = st.sidebar.checkbox(
        "Adaptive thresholding",
        value=False,
        disabled=not use_preprocessing,
    )

    st.sidebar.header("Segmentation")
    st.sidebar.caption("Used only by automatic multi-line segmentation.")
    segmentation_disabled = mode != MODE_MULTI
    min_pixels = st.sidebar.slider(
        "Minimum foreground pixels",
        min_value=0,
        max_value=50,
        value=DEFAULT_MIN_PIXELS,
        step=1,
        disabled=segmentation_disabled,
    )
    min_height = st.sidebar.slider(
        "Minimum line height",
        min_value=1,
        max_value=200,
        value=DEFAULT_MIN_HEIGHT,
        step=1,
        disabled=segmentation_disabled,
    )
    merge_gap = st.sidebar.slider(
        "Merge gap",
        min_value=0,
        max_value=40,
        value=DEFAULT_MERGE_GAP,
        step=1,
        disabled=segmentation_disabled,
    )
    padding = st.sidebar.slider(
        "Padding",
        min_value=0,
        max_value=40,
        value=DEFAULT_PADDING,
        step=1,
        disabled=segmentation_disabled,
    )

    st.sidebar.header("Dictionary")
    st.sidebar.caption(
        "The cutoff is textual similarity from 0 to 100. "
        "It is not confidence and not medical accuracy."
    )
    similarity_threshold = st.sidebar.slider(
        "Minimum medication similarity",
        min_value=0,
        max_value=100,
        value=DEFAULT_SIMILARITY,
        step=1,
    )
    show_suggestions = st.sidebar.checkbox(
        "Show dictionary suggestions",
        value=True,
    )

    st.sidebar.header("Region")
    st.sidebar.caption(
        "Optional. When this is off, the whole image is analyzed. "
        "The uploaded image is not overwritten."
    )
    use_roi = st.sidebar.checkbox("Select a rectangular region", value=False)

    st.sidebar.header("Blue ink")
    st.sidebar.caption(
        "Optional. Otsu line detection stays the default. "
        "Blue ink ignores black text, and it can miss blue strokes "
        "when the lighting or the background shifts the color."
    )
    use_blue_ink = st.sidebar.checkbox("Isolate blue ink", value=False)
    hue_min = st.sidebar.slider(
        "Minimum hue",
        min_value=0,
        max_value=179,
        value=90,
        step=1,
        disabled=not use_blue_ink,
    )
    hue_max = st.sidebar.slider(
        "Maximum hue",
        min_value=0,
        max_value=179,
        value=140,
        step=1,
        disabled=not use_blue_ink,
    )
    saturation_min = st.sidebar.slider(
        "Minimum saturation",
        min_value=0,
        max_value=255,
        value=40,
        step=1,
        disabled=not use_blue_ink,
    )
    value_min = st.sidebar.slider(
        "Minimum value",
        min_value=0,
        max_value=255,
        value=30,
        step=1,
        disabled=not use_blue_ink,
    )
    return {
        "image_source": image_source,
        "uploaded_file": uploaded_file,
        "mode": mode,
        "use_preprocessing": use_preprocessing,
        "use_blur": use_blur,
        "use_contrast": use_contrast,
        "use_threshold": use_threshold,
        "min_pixels": int(min_pixels),
        "min_height": int(min_height),
        "merge_gap": int(merge_gap),
        "padding": int(padding),
        "similarity_threshold": int(similarity_threshold),
        "show_suggestions": show_suggestions,
        "use_roi": use_roi,
        "use_blue_ink": use_blue_ink,
        "hue_min": int(hue_min),
        "hue_max": int(hue_max),
        "saturation_min": int(saturation_min),
        "value_min": int(value_min),
    }


def _load_selected_image(controls):
    """Return the selected RGB image, or None when nothing is ready."""
    if controls["image_source"] == IMAGE_SAMPLE:
        try:
            return read_rgb_image(SAMPLE_IMAGE_PATH)
        except ValueError as error:
            st.error(str(error))
            return None
    uploaded_file = controls["uploaded_file"]
    if uploaded_file is None:
        st.info("Upload a PNG, JPG, or JPEG image, or switch to the synthetic sample.")
        return None
    try:
        return read_rgb_image(uploaded_file)
    except ValueError as error:
        st.error(str(error))
        return None


def _select_region(image, enabled):
    """Return the analyzed image and the optional half-open ROI.

    The original array is not modified. When selection is off, the same
    image object is returned and the ROI is None.
    """
    if not enabled:
        return image, None
    height, width = image.shape[:2]
    st.subheader("Selected region")
    left_column, top_column, right_column, bottom_column = st.columns(4)
    left = left_column.number_input(
        "Left",
        min_value=0,
        max_value=max(width - 1, 0),
        value=0,
        step=1,
        key=f"roi_left_{width}_{height}",
    )
    top = top_column.number_input(
        "Top",
        min_value=0,
        max_value=max(height - 1, 0),
        value=0,
        step=1,
        key=f"roi_top_{width}_{height}",
    )
    right = right_column.number_input(
        "Right",
        min_value=1,
        max_value=max(width, 1),
        value=width,
        step=1,
        key=f"roi_right_{width}_{height}",
    )
    bottom = bottom_column.number_input(
        "Bottom",
        min_value=1,
        max_value=max(height, 1),
        value=height,
        step=1,
        key=f"roi_bottom_{width}_{height}",
    )
    try:
        cropped = crop_roi(image, int(left), int(top), int(right), int(bottom))
    except ValueError as error:
        st.error(str(error))
        return None, None
    st.image(cropped, caption="Region used for segmentation and recognition", width="stretch")
    st.caption("The original image is not modified.")
    return cropped, (int(left), int(top), int(right), int(bottom))


def _blue_ink_mask(image, controls):
    """Return the optional blue-ink mask, None for Otsu, or False on bad bounds."""
    if not controls["use_blue_ink"]:
        return None
    try:
        return create_blue_ink_mask(
            image,
            hue_min=controls["hue_min"],
            hue_max=controls["hue_max"],
            saturation_min=controls["saturation_min"],
            value_min=controls["value_min"],
        )
    except ValueError as error:
        st.error(str(error))
        return False


def _processing_settings(controls):
    """Settings that change the pixels sent to the model."""
    return {
        "use_preprocessing": controls["use_preprocessing"],
        "use_blur": controls["use_blur"],
        "use_contrast": controls["use_contrast"],
        "use_threshold": controls["use_threshold"],
        "min_pixels": controls["min_pixels"],
        "min_height": controls["min_height"],
        "merge_gap": controls["merge_gap"],
        "padding": controls["padding"],
        "use_roi": controls["use_roi"],
        "roi": controls.get("roi"),
        "use_blue_ink": controls["use_blue_ink"],
        "hue_min": controls["hue_min"],
        "hue_max": controls["hue_max"],
        "saturation_min": controls["saturation_min"],
        "value_min": controls["value_min"],
    }


def _render_image_preview(image, working, controls, mask):
    """Show the original page and a display-only view of the analyzed region."""
    preview_column, detection_column = st.columns(2)
    with preview_column:
        st.subheader("Original image")
        st.image(image, width="stretch")
        st.caption("The uploaded image is kept unchanged.")
    with detection_column:
        if controls["mode"] != MODE_MULTI:
            st.subheader("Line detection")
            st.caption("Single-line mode sends the analyzed region to recognition.")
            if working is not image:
                st.image(working, caption="Selected region", width="stretch")
            return
        st.subheader("Current line detection")
        st.caption(
            "Preview only. Bounding boxes are drawn for display and are not sent to TrOCR."
        )
        if mask is not None:
            st.image(mask, caption="Blue-ink mask", width="stretch")
        try:
            detected = segment_lines(
                working,
                min_pixels=controls["min_pixels"],
                min_height=controls["min_height"],
                merge_gap=controls["merge_gap"],
                padding=controls["padding"],
                mask=mask,
            )
        except ValueError as error:
            st.error(str(error))
            return
        if not detected:
            st.warning("No text lines were detected with the current segmentation settings.")
            return
        st.image(draw_line_boxes(working, detected), width="stretch")
        st.caption(f"{len(detected)} line(s) detected with the current settings.")


def _run_analysis(image, controls, signature, mask):
    """Segment if needed, then recognize each prepared line."""
    try:
        prepared = prepare_recognition_inputs(
            image,
            controls["mode"],
            controls["use_preprocessing"],
            controls["use_blur"],
            controls["use_contrast"],
            controls["use_threshold"],
            controls["min_pixels"],
            controls["min_height"],
            controls["merge_gap"],
            controls["padding"],
            mask=mask,
        )
    except ValueError as error:
        st.error(str(error))
        return

    if not prepared:
        _store_analysis(signature, None, [], [], None)
        st.warning(
            "No text lines were detected. Lower the minimum line height, "
            "or switch to single-line recognition."
        )
        return

    annotated = None
    if controls["mode"] == MODE_MULTI:
        annotated = draw_line_boxes(
            image,
            [{"box": line["box"]} for line in prepared],
        )

    progress = st.progress(0.0, text="Loading the TrOCR model...")
    try:
        processor, model, device = load_recognition_model()
        recognized_texts = []
        total = len(prepared)
        for index, line in enumerate(prepared):
            progress.progress(
                index / total,
                text=f"Recognizing line {index + 1} of {total}",
            )
            recognized_texts.append(
                recognize_text(line["recognition_image"], processor, model, device)
            )
        progress.progress(1.0, text="Recognition complete.")
    except Exception as error:
        progress.empty()
        st.error(f"Recognition failed: {error}")
        return

    _store_analysis(signature, device.type, prepared, recognized_texts, annotated)


def _render_results(controls, signature):
    """Show the last OCR run and the editable review fields."""
    analysis = st.session_state.get("analysis")
    if not analysis:
        return
    st.subheader("Results")
    if analysis["signature"] != signature:
        st.warning(
            "The image or processing settings have changed. "
            "The results below are from the previous run. "
            "Click Analyze to regenerate them."
        )
    if analysis.get("device"):
        st.caption(f"Recognition device: {analysis['device']}.")
    if not analysis["lines"]:
        st.info("The previous run did not detect any lines.")
        return

    if analysis.get("annotated") is not None:
        st.markdown("**Line boxes from this analysis**")
        st.caption("This drawing is stored for review. It was not sent to TrOCR.")
        st.image(analysis["annotated"], width="stretch")

    medicines = load_medicine_names() if controls["show_suggestions"] else []
    export_lines = []
    for index, line in enumerate(analysis["lines"]):
        st.markdown(f"**Line {line['line_number']}**")
        image_column, text_column = st.columns((1, 2))
        with image_column:
            st.image(
                line["recognition_image"],
                caption="Image sent to recognition",
                width="stretch",
            )
            left, top, right, bottom = line["box"]
            st.caption(
            f"Crop in the analyzed region: columns {left}–{right}, rows {top}–{bottom}. "
            "The right and bottom edges are excluded."
            )
        with text_column:
            st.markdown("Original OCR output")
            st.code(line["original_text"], language="text")
            reviewed_text = st.text_input(
                f"Reviewed text for line {line['line_number']}",
                key=f"reviewed_{index}",
            )
            if controls["show_suggestions"]:
                _render_suggestions(
                    reviewed_text,
                    medicines,
                    controls["similarity_threshold"],
                )
        export_lines.append(
            {
                "line_number": line["line_number"],
                "original_text": line["original_text"],
                "reviewed_text": st.session_state.get(
                    f"reviewed_{index}",
                    line["original_text"],
                ),
            }
        )

    st.download_button(
        "Download OCR and reviewed text",
        data=build_export_text(export_lines).encode("utf-8"),
        file_name="mediscript_review.txt",
        mime="text/plain",
    )


def _render_suggestions(reviewed_text, medicines, threshold):
    """Show dictionary neighbors without writing them into the text field."""
    st.caption(
        "Optional textual matches for words in this line. "
        "The dictionary is a short experimental list and does not contain every medication. "
        "A person must check each score. The score is textual similarity, "
        "not confidence and not medical accuracy. "
        "Suggestions do not replace the OCR text. "
        "Dosages, frequencies, and instructions are not interpreted."
    )
    matches = suggest_medicines_in_line(
        reviewed_text,
        medicines,
        threshold=threshold,
        limit=3,
    )
    if not matches:
        st.caption("No dictionary name reached the similarity threshold.")
        return
    for match in matches:
        st.write(
            f"{match['name']} — textual similarity {match['score']:.1f} "
            f"(from \"{match['candidate']}\")"
        )


def _render_methodology():
    """Explain the pipeline without reporting measured accuracy."""
    st.subheader("Pipeline")
    st.markdown(
        """
1. The page is an RGB image. An optional rectangle limits segmentation and
   recognition to that region. The uploaded image is not modified.
2. In multi-line mode, line detection uses an inverted Otsu mask by default.
   Optional blue-ink isolation can replace that mask. Black ink, a colored
   background, shadows, and lighting can make the blue mask wrong.
   Each recognition crop still comes from the RGB region, not from the mask.
3. Preprocessing is optional. When it is on, the crop is converted to grayscale.
   Gaussian blur, CLAHE, and adaptive thresholding then run only if selected.
4. `microsoft/trocr-base-handwritten` reads one prepared line at a time.
   Generation stops after 64 new tokens. The published checkpoint is not fine-tuned.
5. Optional dictionary matching compares token windows from a line with
   `data/medicines.txt` using normalized RapidFuzz ratio. The list is short
   and incomplete. It is not a pharmaceutical database.
        """
    )
    st.subheader("Research question")
    st.markdown(
        "Does image preprocessing improve handwritten text recognition accuracy? "
        "This application can run the same line with preprocessing on or off. "
        "It does not answer the question by itself, and preprocessing is not "
        "assumed to help."
    )
    st.subheader("Known limitations")
    st.markdown(
        """
- TrOCR is intended for a single line, not a whole prescription page.
- Rotated or skewed writing breaks the horizontal projection.
- Lines that touch vertically are merged. Columns and mixed layouts are not separated.
- There is no deskewing.
- A single global Otsu threshold can fail under uneven illumination.
- The medication score is string similarity. It is not the probability that a name is clinically correct.
- The medicine list is incomplete. A missing name produces no suggestion.
- The prototype does not interpret dosages or recommend treatment.
- Blue-ink isolation does not see black ink, and a blue background or a shadow can be mistaken for ink.
        """
    )


def _render_about():
    """State the scope of the prototype."""
    st.markdown(
        """
MediScript is an undergraduate computer vision prototype. It recognizes
handwritten text on **synthetic** prescription images and can suggest
dictionary spellings for words inside a line. The word list is incomplete.

It is not a clinical system. Do not use it for real prescriptions, patient
records, or treatment decisions. Uploaded images stay in this local session.
The app has no account system, database, or cloud recognition service.

The recognition model is the public Hugging Face checkpoint
`microsoft/trocr-base-handwritten`. The first Analyze click downloads it
if it is not already cached, then later clicks reuse that loaded model.
Apple Silicon uses MPS when PyTorch reports it; otherwise recognition uses the CPU.
        """
    )


def main():
    """Run the MediScript page."""
    st.set_page_config(page_title="MediScript", layout="wide")
    st.title("MediScript")
    st.subheader("Experimental Handwritten Prescription Recognition")
    st.info(
        "Experimental academic prototype for synthetic prescriptions only. "
        "Not for clinical use, real prescriptions, or patient care."
    )

    if "analysis" not in st.session_state:
        st.session_state.analysis = None

    controls = _render_sidebar()
    recognize_tab, methodology_tab, about_tab = st.tabs(
        ["Recognize", "Methodology", "About"]
    )
    with methodology_tab:
        _render_methodology()
    with about_tab:
        _render_about()
    with recognize_tab:
        image = _load_selected_image(controls)
        if image is None:
            return
        working, roi_box = _select_region(image, controls["use_roi"])
        if working is None:
            return
        controls["roi"] = roi_box
        mask = _blue_ink_mask(working, controls)
        if mask is False:
            return
        settings = _processing_settings(controls)
        signature = processing_signature(image, controls["mode"], settings)
        _render_image_preview(image, working, controls, mask)
        if st.button("Analyze", type="primary"):
            _run_analysis(working, controls, signature, mask)
        _render_results(controls, signature)


if __name__ == "__main__":
    main()
