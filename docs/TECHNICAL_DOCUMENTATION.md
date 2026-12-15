# Technical documentation

This note describes the modules as they are implemented. It is not a clinical specification. Recognition suggestions are string comparisons. The scored images are a computer font plus ChatGPT-generated pages. A later computer-font prescription page is a separate smoke test and is not part of those scores.

## Image representation

Pipeline images are NumPy arrays with dtype `uint8`.

An RGB image has shape `(height, width, 3)`. Channel order is red, green, blue. That is the order Pillow and this project use. OpenCV's older default of blue, green, red is not used for stored images. Color conversions that need OpenCV pass `COLOR_RGB2GRAY` so the channel order stays consistent.

A grayscale image has shape `(height, width)`. Pixel values run from 0 to 255. A binary image from adaptive thresholding keeps that shape and uses only the values 0 and 255.

`recognition.recognize_text` accepts either form. A grayscale array is stacked into three equal channels before it is given to TrOCR, because the published processor expects an RGB picture. An RGB array is left in red, green, blue order and made contiguous.

## preprocessing.py

### Responsibility

`preprocessing.py` converts an RGB line into a grayscale image and can apply blur, local contrast enhancement, and adaptive thresholding. It does not recognize text and does not claim that any step improves recognition.

### Functions

| Function | Input | Output |
| --- | --- | --- |
| `convert_to_grayscale` | RGB uint8 `(H, W, 3)` | Grayscale uint8 `(H, W)` |
| `reduce_noise` | RGB or grayscale uint8, odd positive `kernel_size` | Same shape, blurred |
| `enhance_contrast` | Grayscale uint8 | Same shape after CLAHE |
| `binarize_image` | Grayscale uint8, odd `block_size` greater than 1, constant `c` | uint8 values 0 and 255 only |
| `preprocess_image` | RGB uint8 and three flags | Grayscale or binary uint8 `(H, W)` |

`preprocess_image` always starts with grayscale conversion. The flags then apply `reduce_noise` (`use_blur`), `enhance_contrast` (`use_contrast`), and `binarize_image` (`use_threshold`), in that order. The defaults are blur on, CLAHE on, and adaptive thresholding off.

Invalid arrays raise `TypeError` or `ValueError`. The checks require a NumPy `uint8` array and a shape of `(H, W)` or `(H, W, 3)`. Kernel size must be a positive odd `int`. Block size must be an odd `int` greater than 1. Boolean subclasses of `int` are rejected because the check uses `type(value) is int`.

### Gaussian filtering

`reduce_noise` calls `cv2.GaussianBlur` with a square kernel and sigma `0`. OpenCV then chooses the standard deviation from the kernel size. The default kernel is 3 by 3. Each output pixel is a weighted average of its neighborhood, with the largest weight in the center. The blur reduces high-frequency noise and also softens thin strokes. It does not detect text.

### CLAHE

`enhance_contrast` builds one CLAHE operator with `clipLimit=2.0` and `tileGridSize=(8, 8)`. CLAHE divides the grayscale image into tiles, equalizes the histogram inside each tile, and limits how much a single histogram bin can grow. Neighboring tiles are blended so the tile borders are less visible. The goal is to lift faint strokes without turning a uniform bright background into a noisy one. The image must be grayscale. A tile grid of 8 by 8 needs an image large enough for those tiles; the evaluation crops satisfy that.

### Adaptive thresholding

`binarize_image` calls `cv2.adaptiveThreshold` with `ADAPTIVE_THRESH_GAUSSIAN_C` and `THRESH_BINARY`. The threshold at each pixel is a Gaussian-weighted average of a neighborhood of `block_size` (default 31), minus the constant `c` (default 10). Pixels above that local threshold become 255. The others become 0. A single global threshold is not used here.

The step is off by default. Forcing every pixel to black or white can erase faint strokes and can create holes in a pen line. The evaluation configuration leaves it off.

## segmentation.py

### Responsibility

`segmentation.py` finds horizontal text lines on a simple upright page and crops them from the original RGB image. It also draws boxes for display. The mask is not the image that recognition sees.

### Functions

| Function | Role |
| --- | --- |
| `crop_roi` | Copy of a half-open RGB rectangle. The source array is not modified |
| `create_text_mask` | Inverted Otsu mask, text 255 and background 0 |
| `create_blue_ink_mask` | HSV `cv2.inRange` mask, blue pixels 255 and other pixels 0 |
| `horizontal_projection` | Count of nonzero pixels in each row of whichever mask is supplied |
| `find_line_regions` | Half-open row spans `[top, bottom)` |
| `segment_lines` | Padded RGB crops and boxes, top to bottom. An optional mask replaces Otsu |
| `draw_line_boxes` | Copy of the page with red boxes and line numbers |

### Otsu thresholding

`create_text_mask` converts RGB to grayscale. If every gray value is the same, it returns a zero mask, because a page with no contrast has no text band to find. Otherwise it calls `cv2.threshold` with `THRESH_BINARY_INV + THRESH_OTSU`.

Otsu chooses one global threshold by separating the gray histogram into two classes and minimizing the weighted within-class variance. The inverted binary flag makes pixels darker than that threshold white (255) and lighter pixels black (0). Dark ink on a light page therefore becomes the foreground. A strong shadow, a dark table, or a paper edge can also become foreground. That is why a photograph of a page on a table can fail with the default settings even when the ink itself is clear.

### Manual region of interest

`crop_roi` copies `image[top:bottom, left:right]`. Coordinates are integers. Booleans and floats are rejected. The box must satisfy `0 <= left < right <= width` and `0 <= top < bottom <= height`. An empty, reversed, or out-of-range box raises `ValueError`. The caller keeps the original array. The Streamlit control is off by default, so the whole image is analyzed until the user turns it on.

The page shows the cropped region before recognition. Segmentation and recognition then use that copy. Boxes returned from `segment_lines` are coordinates inside the analyzed region, not inside the untouched upload.

### HSV blue-ink isolation

`create_blue_ink_mask` converts RGB to HSV with `cv2.COLOR_RGB2HSV` and calls `cv2.inRange`. OpenCV hue runs from 0 through 179. A pixel is 255 only when its hue is between `hue_min` and `hue_max` inclusive, its saturation is at least `saturation_min`, and its value is at least `value_min`. The upper saturation and value bounds are 255. The defaults are hue 90–140, saturation 40, and value 30. `hue_min` greater than `hue_max` raises `ValueError`.

The mask is a detector. `segment_lines` still crops the original RGB image. Black ink has low saturation, so a blue range leaves it out. A background, shadow, or watermark whose color falls inside the same bounds is marked as ink. Lighting can push a blue stroke outside the bounds. Otsu remains the default because of those limits. The Streamlit checkbox is off by default, and the four threshold sliders are disabled until it is on.

### Horizontal projection

`horizontal_projection` returns a one-dimensional integer array. Entry `i` is the number of nonzero mask pixels in row `i`. A text line becomes a run of rows with a high count. Gaps between lines become rows with a low count. The projection assumes the lines are roughly horizontal. Rotated writing spreads one line across many rows, so the bands disappear.

`segment_lines` builds that mask with `create_text_mask` when `mask` is omitted. A caller can pass another uint8 array of shape `(height, width)`, such as the blue-ink mask. Nonzero pixels are foreground. The projection, the row spans, and the column edges then follow that mask. The returned crops are still RGB. Passing a mask does not change `min_pixels`, `min_height`, `merge_gap`, or `padding`.

### Line segmentation

`find_line_regions` marks a row active when its count is at least `min_pixels` (default 3). Consecutive active rows form a half-open span. If the inactive gap between two spans is at most `merge_gap` rows (default 5), the spans are joined. That keeps a broken stroke or an accent in the same line. After merging, a span shorter than `min_height` (default 10) is dropped as noise.

`segment_lines` then looks at the mask columns inside each row span. The left and right edges are the first and last foreground columns, expanded by `padding` (default 8) and clipped to the image. The crop is `image[top:bottom, left:right]` from the original RGB page, not from the mask. Boxes are `(left, top, right, bottom)` and are half-open, matching NumPy slices. The returned list is empty when no region survives. Each item is `{"image", "box"}`.

`draw_line_boxes` copies the page, draws rectangle `(200, 40, 40)` in RGB, and writes the line number. It does not modify the input array. The annotated image is for display only.

### Design decisions and limitations

The algorithm is a classical projection profile, not a learned detector. It is short and its parameters are the ones exposed in the Streamlit sidebar.

It does not estimate skew, does not split columns, and does not separate touching lines. Uneven illumination can defeat the single Otsu threshold. A vertical foreground edge, such as a page border, adds a count to every row and can merge the whole page into one region. Raising `min_pixels` or cropping away the border are outside the default call.

The second ChatGPT-generated page, `samples/ai_generated/ai_generated_02.png`, was cropped before segmentation. The half-open rectangle is `(left, top, right, bottom) = (140, 40, 660, 1410)`, the NumPy slice `image[40:1410, 140:660]`. `segment_lines` then used `min_pixels=3`, `min_height=20`, `merge_gap=5`, and `padding=8`. The first generated page used the function defaults, including `min_height=10`. Neither crop is encoded as a script. The saved line images are the evaluation inputs.

## recognition.py

### Responsibility

`recognition.py` loads `microsoft/trocr-base-handwritten` and reads one line. Importing the module does not download or allocate the weights. `load_model` does that.

### Functions

| Function | Input | Output |
| --- | --- | --- |
| `get_device` | none | `torch.device("mps")` or `torch.device("cpu")` |
| `load_model` | device | `(processor, model)` in evaluation mode on that device |
| `recognize_text` | uint8 image, processor, model, device | one Python string |

### TrOCR encoder-decoder

TrOCR is a vision-encoder, text-decoder model. In this project it is loaded as `VisionEncoderDecoderModel` together with `TrOCRProcessor`.

The processor turns a Pillow RGB image into `pixel_values`. Those tensors are moved to the selected device. The vision encoder, a transformer encoder over image patches, maps the pixels to hidden states. The text decoder, a transformer decoder, generates token ids from those states one step at a time. `processor.batch_decode` turns the ids into a string and skips special tokens.

`model.generate` is called with `max_new_tokens=64`. The library default of 21 is too short for some medication names. No other generation parameters are set, so both evaluation configurations share this call. The model is placed in `eval()` mode and the generate call runs under `torch.inference_mode()`.

Loading the checkpoint reports `encoder.pooler.dense.weight` and `encoder.pooler.dense.bias` as missing. They are newly initialized. Generation uses the encoder's last hidden state, not that pooler, so the missing keys do not by themselves mean the load failed. The project does not train those weights.

### MPS and CPU

`get_device` selects MPS when `torch.backends.mps.is_available()` is true, and CPU otherwise. There is no CUDA path. The caller can still pass `torch.device("cpu")` to `load_model`.

MPS runs the network on Apple's GPU. Kernel launches are asynchronous. `evaluate.py` calls `torch.mps.synchronize()` before and after a timed `recognize_text` when `device.type == "mps"`, so the measured interval includes the GPU work. Preprocessing stays on the CPU and is timed separately. A first untimed `recognize_text` warms the model and is not included in the averages.

### Limitations

The checkpoint was trained for handwritten lines by its publishers. This project does not fine-tune it. A full page, a rotated line, or a line with a dose and an instruction is outside what `recognize_text` claims to read. The returned string is the decoder output only. It is not corrected by the medicine list.

## medicine_matching.py

### Responsibility

`medicine_matching.py` suggests spellings from `data/medicines.txt`. The file has 45 generic names, one per line, without doses. It is an experimental word list, not a pharmaceutical database. `suggest_medicines` compares one candidate. `suggest_medicines_in_line` looks for name candidates inside a longer OCR line.

The module never writes a suggestion back into the OCR string.

### Functions

| Function | Behavior |
| --- | --- |
| `load_medicines` | UTF-8 with optional BOM, strip ends, drop blanks, drop later case-insensitive duplicates, keep the first spelling |
| `normalize_text` | Lowercase, replace punctuation and underscores with spaces, collapse whitespace |
| `suggest_medicines` | Up to `limit` names at or above `threshold`, highest score first |
| `suggest_medicines_in_line` | The same comparison for token windows inside one line |

`normalize_text` uses the Unicode pattern `[^\w\s]|_`. Word characters include letters and digits, so digits are kept. An empty string after normalization produces no suggestions.

`threshold` must be a real number from 0 through 100, not a bool. `limit` must be a positive `int`.

### RapidFuzz

`suggest_medicines` calls `rapidfuzz.process.extract` with `scorer=fuzz.ratio`, `processor=normalize_text`, `limit`, and `score_cutoff=threshold`.

`fuzz.ratio` is a normalized Levenshtein similarity. The score is on a 0 to 100 scale, where 100 is the same string after the processor runs. Both the query and each dictionary name pass through `normalize_text` before the comparison, so case and punctuation do not decide the score. The returned `name` is the original dictionary spelling, not the normalized form.

The score is textual similarity. It is not the probability that a name is the medication a prescriber intended, and it is not a confidence from TrOCR.

### Full-line token windows

`suggest_medicines_in_line` splits `normalize_text(text)` on whitespace. Each token, and each run of up to `max_window` neighboring tokens, is a candidate when it contains at least one letter. The default `max_window` is 2. A digit-only piece, such as a strength, is skipped. Each remaining candidate is passed to `suggest_medicines`. The best score for each dictionary name is kept. The result is at most `limit` items, highest score first, with keys `candidate`, `name`, and `score`. `candidate` is the token window. `name` is the original dictionary spelling.

The function does not rewrite the OCR string. It does not read a dose, a frequency, or an instruction. A name that is absent from the 45-line list cannot be suggested. The page displays the dictionary name, the score, and the window that produced it, and it states that the list is incomplete.

### Limitations

The list is short and contains only the names in the file. A high score can still be the wrong drug. A window of two tokens can still miss a longer name, and a short token can match the wrong entry. The function does not parse strengths, frequencies, or routes.

## evaluate.py

### Responsibility

`evaluate.py` measures the research question. It loads the manifest, checks images and references, loads TrOCR once, and scores every line twice. It writes a detail CSV, a summary JSON file, and three SVG charts in the summary file's directory.

It does not import `medicine_matching.py` and does not change predictions with fuzzy matching.

### Important functions

| Function | Role |
| --- | --- |
| `load_manifest` | Read `image_path`, `ground_truth`, and `category` |
| `normalize_for_metrics` | Normalized-score text, independent of the medicine list |
| `character_edits` | Strict character hits, substitutions, insertions, and deletions |
| `sentence_error_rates` | Strict and normalized CER and WER for one pair |
| `corpus_error_rates` | The same rates over a list of pairs |
| `evaluate_dataset` | Warm up, score, write CSV, JSON, and charts |
| `read_rgb_image` | Contiguous RGB uint8 from a file |

Relative image paths are resolved from the manifest's directory. An absolute path is used as given. The ground-truth string is kept as it appears in the CSV, including case. A cell that is empty after stripping, or that becomes empty after `normalize_for_metrics`, raises `ValueError`. A missing image raises `FileNotFoundError` before the model loads. An empty manifest raises `ValueError` so the script cannot write a perfect score for zero samples.

`origin`, when passed, is stored as `sample_origin`. If every category name starts with `ai_generated_`, the summary also records the ChatGPT origin and the limitation list in the module.

### CER and WER

Character error rate and word error rate come from jiwer.

Strict character error uses `ReduceToListOfListOfChars` with no strip transform. Every character counts, including spaces. A change in spacing is a character edit. Case and punctuation count.

Strict word error uses `str.split()` with no arguments. That is conventional whitespace tokenization:

- any whitespace is a separator
- repeated whitespace is one break
- leading and trailing whitespace does not create a token
- case is preserved
- punctuation stays attached to the neighboring token, so `Hello,` and `Hello` are different words

Normalized metrics apply `normalize_for_metrics` first: lowercase, replace punctuation and underscores with spaces, then collapse whitespace. Digits stay. Medicine names are not substituted. The same strict transforms then run on text that no longer has punctuation or repeated spaces.

For one sentence, jiwer's rate is `(substitutions + insertions + deletions) / (hits + substitutions + deletions)` when the reference is non-empty. The denominator is the number of reference characters or reference words. Insertions make the rate larger than 1 when the prediction has extra tokens and the reference is short. A one-word name predicted as two or three tokens can have a word error above 1. That is expected with this definition, not a second scoring formula.

### Corpus-level aggregation

`corpus_error_rates` passes the full lists to `process_characters` and `process_words`. jiwer adds the edit counts across sentences before dividing. A 1-character line and a 4-character line do not contribute equally. The mean of the per-image rates is a different number. The unit test uses references `a` and `aaaa` against hypotheses `b` and `aaaa`: the per-image character-error mean is 0.5, and the corpus rate is 0.2.

Per-image rates are still stored in the detail CSV. Improved, unchanged, and worsened counts compare those per-image normalized CER values. Improved means the preprocessed normalized CER is lower. Equal rates count as unchanged even if the predicted strings differ.

Inference times are an arithmetic mean of the per-image durations. They are not combined with the error rates. The warm-up call is excluded. Preprocessing time is the wall time of `preprocess_image` only.

### Charts

`_write_charts` writes `corpus_cer.svg`, `corpus_wer.svg`, and `sample_normalized_cer.svg` next to the summary. Bar heights are the measured rates. The corpus charts label the original series and the preprocessed series and state that the rate is total edits divided by total reference length.

### Command line

```bash
python evaluate.py \
  --manifest data/evaluation/ground_truth.csv \
  --details results/evaluation_details.csv \
  --summary results/evaluation_summary.json \
  --origin "optional sentence"
```

The defaults point at the three-line font manifest and `results/`. Run the command from the repository root so those relative paths resolve.

## app.py

### Responsibility

`app.py` is the Streamlit page. It connects the four library modules. Importing it does not load TrOCR. Recognition starts when the user presses Analyze.

The page title is MediScript. The subtitle is Experimental Handwritten Prescription Recognition. A banner states that the page is an experimental prototype for synthetic prescriptions and is not for clinical use. The About tab repeats that limit. The bundled demo image is the computer-font page, not the ChatGPT pages.

### Important functions

| Function | Role |
| --- | --- |
| `read_rgb_image` | Path or file object to contiguous RGB uint8 |
| `prepare_recognition_inputs` | One record per line: number, box, original crop, recognition image |
| `processing_signature` | SHA-256 of the image bytes, shape, mode, and processing settings |
| `medication_name_tokens` | `normalize_text(text).split()` |
| `build_export_text` | UTF-8 export that labels original OCR and reviewed text separately |
| `load_recognition_model` | Cached `(processor, model, device)` |
| `load_medicine_names` | Cached medicine list |
| `main` | Page layout, tabs, Analyze, and results |

`prepare_recognition_inputs` in single-line mode uses the analyzed RGB image as one crop. In multi-line mode it calls `segment_lines` with the sidebar integers and the optional mask. Preprocessing, when enabled, is applied to each original crop through `preprocess_image`. The box drawing is created later, only for display, and is not the recognition input.

Region selection and blue-ink isolation are optional and off by default. When region selection is on, four number inputs set the half-open rectangle, the page shows that crop, and only that crop is segmented and recognized. When blue-ink isolation is on, `create_blue_ink_mask` builds the mask from the analyzed region and multi-line preview shows it. When it is off, `mask` stays `None` and `segment_lines` uses Otsu.

Unknown mode strings raise `ValueError`. Unreadable uploads raise `ValueError` from `read_rgb_image`, which the page shows as an error.

### Streamlit caching

`load_recognition_model` is decorated with `@st.cache_resource`. The processor and model are created on the first Analyze click and reused for later clicks in that process. The cache key is the function and its arguments. It has no arguments, so one model is shared.

`load_medicine_names` is decorated with `@st.cache_data`. The returned list of strings is cached data, not a GPU object.

Caching does not rerun recognition by itself. Recognition runs inside `_run_analysis`, and only from the Analyze button.

### Session state

`st.session_state.analysis` stores the last completed run: a signature, the device name, the line records, and the annotated preview. Each line record keeps `original_text`. That string is the model output.

Editable fields use separate keys, `reviewed_0`, `reviewed_1`, and so on. Changing a field updates session state and reruns the script, but it does not call `recognize_text`. Export reads the original string and the reviewed string as different lines.

`processing_signature` hashes the original image bytes and shape, the mode, and the processing settings. Those settings include preprocessing, segmentation, whether a rectangle is on, the rectangle coordinates, whether blue-ink isolation is on, and the four HSV bounds. It does not include the similarity threshold or the reviewed text. If the user changes a hashed setting after a run, the page keeps the old OCR text and shows that the result is stale. The next Analyze click replaces it.

Dictionary suggestions are computed from the reviewed text at display time with `suggest_medicines_in_line`. They are not written into the text field. A trailing period is not a second word, because tokenization goes through `normalize_text`. A line such as `Amoxicillin 500 mg daily` can suggest `Amoxicillin` from the name token. `500` is not a candidate because it has no letter. The page states that the dictionary is incomplete and that doses, frequencies, and instructions are not interpreted.

### Design decisions

The page uses Streamlit widgets and the theme in `.streamlit/config.toml`. It does not add a second CSS file. Usage statistics are turned off with `browser.gatherUsageStats = false`. No secrets file is required. Uploaded images stay in the local session. There is no account system and no database.

The default preprocessing matches the evaluation configuration: blur and CLAHE on, adaptive thresholding off. The user can change those flags. An evaluation number therefore describes the scripted configuration, not every combination the sidebar can produce.

### Limitations

The page can show a result for an uploaded image, but that display is not a clinical reading. Segmentation limits from `segmentation.py` still apply, including the blue-ink limits when that mask is on. The model is still a single-line recognizer. The About text describes the bundled demo as synthetic prescription images. The separate ChatGPT evaluation set is not the default sample. Selecting a smaller region can drop a header from the line list. That change in selection is not evidence that the remaining OCR strings are more accurate.

## How the pieces fit

1. The page or `evaluate.py` reads an RGB image.
2. The page may copy a rectangle. The original array stays available for display. Evaluation does not crop.
3. Segmentation, when used, returns RGB crops. The page may pass an HSV mask. Evaluation uses the default Otsu mask by not calling this module at all: its manifests are already single lines.
4. Preprocessing optionally replaces a crop with a grayscale array.
5. `recognize_text` always builds an RGB tensor for TrOCR and returns a string.
6. The page may suggest dictionary names from token windows. Evaluation never does.
7. Evaluation compares the string with the manifest using strict and normalized CER and WER, aggregated over the corpus.

## Complex synthetic prescription smoke test

This measurement is stored only in `results/complex_synthetic/smoke_test.json`. It does not replace `results/evaluation_summary.json` or `results/ai_generated/evaluation_summary.json`.

`samples/synthetic_complex_prescription.png` is a 900 by 1100 computer-font drawing. Printed Arial supplies the header and the form rules. Bradley Hand Bold, drawn in blue, supplies `Amoxicillin 500 mg`, `Ibuprofen 200 mg`, and `Paracetamol`. A gray `COPY` watermark and a signature are also on the page. The image is not a photograph of human handwriting and does not identify a writer. The drawing script is not in the repository.

The recognizer was `microsoft/trocr-base-handwritten` on MPS. Crops were RGB, with no grayscale, blur, CLAHE, or adaptive threshold. Configurations B and C used `crop_roi` with `(left, top, right, bottom) = (50, 230, 860, 900)`. Configuration C used `create_blue_ink_mask` at the default bounds: hue 90–140, saturation at least 40, value at least 30. The recorded predictions are:

| Configuration | Lines | Predictions |
| --- | ---: | --- |
| A. Full image, Otsu | 7 | `City Clinic`; `Printed prescription form`; `Amaxicillin 500 mg.`; `temprofensionning`; `paracetamol _`; `2x`; `Signature` |
| B. ROI, Otsu | 3 | `Amoxicillin 500 mg.`; `tomprofences among`; `Paracetational #` |
| C. ROI and blue ink | 3 | `Amoxicillin 500 mg`; `toumprofen 200ong`; `paracetantol` |

Configuration A included the printed header and the signature. B and C did not, so the detected count changed from 7 lines to 3. The blue-ink boxes were narrower because the projection followed blue pixels rather than the black rules. Ibuprofen was wrong in all three configurations. Paracetamol was wrong in all three. A smaller or tighter region is a change in what was sent to the model. These strings do not show that the rectangle or the HSV mask consistently improves OCR accuracy.
