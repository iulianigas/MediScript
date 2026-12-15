# MediScript

MediScript is an undergraduate computer vision prototype that asks whether classical image preprocessing changes the accuracy of a pretrained transformer recognizer on single-line medication names.

The application can segment a simple page, optionally preprocess each line, read the line with `microsoft/trocr-base-handwritten`, and suggest dictionary spellings. Suggestions are textual similarity scores. They are not medical probabilities, and they do not replace the recognized text.

This is an experimental academic prototype. It is not a clinical system. Do not use it for real prescriptions, patient records, or treatment decisions.

The scored samples are a three-line computer-font page and 20 line crops from two ChatGPT-generated images. They are not photographs of human handwriting, and they do not identify a human writer. A separate computer-font prescription page is a segmentation smoke test only. It is not part of those scores.

## Problem statement

Handwritten prescription recognition is often treated as a single black-box model. Classical image processing is still commonly applied first: grayscale conversion, blur, contrast enhancement, and thresholding. It is not obvious whether those steps help or hurt a transformer recognizer that was trained on line images.

MediScript isolates that question. The same pretrained model and the same generation settings read each line twice: once from the original RGB crop and once after a fixed preprocessing configuration.

## Project objectives

- Build a small, readable pipeline for single-line text recognition.
- Keep preprocessing, segmentation, recognition, dictionary matching, and evaluation in separate modules.
- Compare original and preprocessed images without training or fine-tuning the recognizer.
- Score character and word error on the whole corpus, not as an average of per-image percentages.
- Keep computer-font results separate from ChatGPT-generated image results.
- State clearly that the prototype does not interpret doses or give clinical advice.

## Research question

How does classical image preprocessing affect the accuracy of transformer-based handwritten prescription recognition?

The experiments below measure that question on computer-font text and on ChatGPT-generated print and cursive. They do not estimate accuracy on genuine human handwriting.

## Main features

- RGB page loading for PNG and JPEG files.
- Optional manual rectangle. When it is off, the whole image is analyzed. The uploaded image is not overwritten.
- Horizontal-projection line segmentation, with an optional single-line mode.
- Optional HSV blue-ink mask for line detection. Inverted Otsu remains the default. Recognition still receives an RGB crop.
- Optional grayscale conversion, Gaussian blur, CLAHE, and adaptive thresholding.
- Pretrained TrOCR recognition, loaded once and reused.
- Apple Silicon MPS when PyTorch reports it, otherwise CPU.
- RapidFuzz suggestions for token windows inside an OCR line, against `data/medicines.txt`, without changing the OCR string.
- A Streamlit page for inspection, review, and text export.
- A repeatable evaluation script that writes a detail CSV, a summary JSON file, and comparison charts. That script does not apply the rectangle or the blue-ink mask.

## Technology stack

The packages are listed in `requirements.txt` without pinned versions. The experiments reported in this repository were run with:

| Component | Version used for the reported runs |
| --- | --- |
| Python | 3.12.16 |
| opencv-python-headless | 5.1.0 |
| NumPy | 2.5.5 |
| Pillow | 13.0.0 |
| PyTorch | 2.15.0 |
| Transformers | 5.27.1 |
| Streamlit | 1.68.0 |
| RapidFuzz | 3.14.7 |
| jiwer | 4.0.0 |
| pytest | 9.2.0 |

The recognition checkpoint is the public Hugging Face model `microsoft/trocr-base-handwritten`. It is downloaded on first use and is not stored in this repository. A fresh install can resolve newer package versions than the table above.

## System architecture

The Streamlit page is the interactive front end. Evaluation is a separate command-line path. Neither path trains the model. Dictionary matching is used only by the page, not by the metrics.

On the page, an optional rectangle is applied before segmentation. Line finding then uses either the inverted Otsu mask or an optional HSV blue-ink mask. The evaluation script does not call either option. It still scores original RGB crops against grayscale, blur, and CLAHE.

```mermaid
flowchart LR
    subgraph interactive [Streamlit page]
        app[app.py]
    end
    subgraph library [Processing modules]
        seg[segmentation.py]
        pre[preprocessing.py]
        rec[recognition.py]
        med[medicine_matching.py]
    end
    subgraph study [Evaluation]
        ev[evaluate.py]
        csv[Detail CSV]
        json[Summary JSON]
        charts[SVG charts]
    end
    page[RGB image] --> app
    app --> seg
    app --> pre
    app --> rec
    app --> med
    manifest[Ground-truth CSV] --> ev
    ev --> pre
    ev --> rec
    ev --> csv
    ev --> json
    ev --> charts
    rec --> trocr["microsoft/trocr-base-handwritten"]
```

## Computer vision pipeline

Multi-line recognition uses the original RGB pixels for both the crop and, when preprocessing is off, the recognizer input. The red boxes drawn for display are not passed to TrOCR.

```mermaid
flowchart TD
    rgb[RGB uint8 page] --> roi{Optional rectangle?}
    roi -->|No| region[Whole page]
    roi -->|Yes| cropped[RGB region copy]
    region --> maskChoice{Blue-ink mask?}
    cropped --> maskChoice
    maskChoice -->|No| otsu[Inverted Otsu text mask]
    maskChoice -->|Yes| hsv[HSV inRange mask]
    otsu --> proj[Horizontal projection]
    hsv --> proj
    proj --> lines[Line boxes]
    lines --> linecrop[RGB crop from the analyzed region]
    linecrop --> choice{Preprocessing enabled?}
    choice -->|No| original[Original RGB line]
    choice -->|Yes| gray[Grayscale]
    gray --> blur[Gaussian blur if selected]
    blur --> clahe[CLAHE if selected]
    clahe --> thresh[Adaptive threshold if selected]
    original --> trocr[TrOCR recognize_text]
    thresh --> trocr
    trocr --> text[Predicted string]
    text --> review[Optional human review]
    text --> dict[Optional token-window suggestions]
```

The evaluation configuration is narrower than the page. Configuration A is the original RGB crop. Configuration B is grayscale, Gaussian blur, and CLAHE, with adaptive thresholding left off. Both calls use `recognize_text`, including `max_new_tokens=64`.

## Repository structure

```text
app.py                          Streamlit page
preprocessing.py                Grayscale, blur, CLAHE, adaptive threshold
segmentation.py                 ROI crop, Otsu or HSV mask, line finding, box drawing
recognition.py                  TrOCR loading and single-line recognition
medicine_matching.py            Dictionary suggestions for a name or a token window
evaluate.py                     Corpus CER and WER, timings, charts
requirements.txt                Unpinned Python dependencies
data/medicines.txt              45 generic names, one per line
data/evaluation/                Manifests and line images
samples/                        Page images used for demos and crops
samples/synthetic_complex_prescription.png
                                Computer-font page for the separate smoke test
results/                        Synthetic-font evaluation outputs
results/ai_generated/           ChatGPT-image evaluation outputs
results/complex_synthetic/      Separate computer-font prescription smoke test
tests/                          Unit tests; model weights are mocked
docs/                           Technical notes, experiment report, AI disclosure
```

## Installation

Clone the repository and work from its root. The commands below create a local virtual environment, which is listed in `.gitignore` and should not be committed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Apple Silicon, PyTorch can use the MPS device when `torch.backends.mps.is_available()` is true. Some sandboxes hide MPS and fall back to CPU. The reported timings were collected with MPS available.

The first recognition call downloads `microsoft/trocr-base-handwritten` into the local Hugging Face cache. Those weights are ignored by git.

## Run the application

From the repository root, with the virtual environment active:

```bash
streamlit run app.py
```

Streamlit serves a local page. The default image is `samples/synthetic_three_lines.png`. Choose **Analyze** to load the model and run recognition. Later edits to the reviewed text do not run the model again. Changing the image, the mode, or the processing settings marks the stored result as stale until the next Analyze click.

## Usage

1. Keep the synthetic sample or upload a PNG, JPG, or JPEG file.
2. Choose multi-line segmentation or single-line recognition.
3. Leave preprocessing at its defaults, or turn individual steps on or off. The default is grayscale, Gaussian blur, and CLAHE, with adaptive thresholding off.
4. Adjust segmentation only in multi-line mode. The defaults match `segment_lines`: minimum 3 foreground pixels, minimum height 10, merge gap 5, padding 8.
5. Leave **Select a rectangular region** off to analyze the whole image. Turn it on to set Left, Top, Right, and Bottom. The box is half-open: the right and bottom edges are excluded. The selected region is shown before Analyze. The original image stays on the page.
6. Leave **Isolate blue ink** off to keep Otsu line detection. Turn it on to set minimum hue, maximum hue, minimum saturation, and minimum value. The defaults are hue 90–140, saturation 40, and value 30. Hue uses OpenCV’s 0–179 scale. The binary mask is shown in multi-line mode. Recognition still reads an RGB crop.
7. Choose whether to show dictionary suggestions and where to set the similarity cutoff. The default cutoff is 75. Suggestions compare token windows inside the line. The score is textual similarity from 0 to 100. The word list is incomplete.
8. Press **Analyze**.
9. Edit the reviewed text if needed. The original OCR string stays visible.
10. Download `mediscript_review.txt`. The file separates **Original OCR** from **Reviewed text**.

The Methodology and About tabs describe the same limits as this README: one line at a time, no dose interpretation, and no clinical use.

## Evaluation

Run commands from the repository root.

The default command repeats the three-line computer-font smoke test and writes `results/evaluation_details.csv`, `results/evaluation_summary.json`, and SVG charts beside that summary:

```bash
python evaluate.py
```

The ChatGPT-generated set has its own manifest and output directory:

```bash
python evaluate.py \
  --manifest data/evaluation/ai_generated_ground_truth.csv \
  --details results/ai_generated/evaluation_details.csv \
  --summary results/ai_generated/evaluation_summary.json \
  --origin "The source images were generated with ChatGPT. They are not photographs of human handwriting and do not identify a human writer."
```

Image paths inside a manifest are relative to the manifest file. A blank ground-truth cell, a reference that disappears after normalization, a missing image, or an empty manifest stops the run before the model is loaded.

Charts are written next to the summary file. The stored ChatGPT-image run includes:

- [Corpus character error rate](results/ai_generated/corpus_cer.svg)
- [Corpus word error rate](results/ai_generated/corpus_wer.svg)
- [Normalized character error rate by sample](results/ai_generated/sample_normalized_cer.svg)

The stored computer-font CSV and JSON were written before chart output existed. A new `python evaluate.py` run writes `results/corpus_cer.svg`, `results/corpus_wer.svg`, and `results/sample_normalized_cer.svg` and refreshes that summary. Those three SVG files are not in the tree until that command is run.

## Sample images

Computer-font page and the same page with detected line boxes:

![Synthetic three-line page](samples/synthetic_three_lines.png)

![Synthetic page with line boxes](samples/synthetic_three_lines_boxes.png)

ChatGPT-generated source pages. The line crops used for scoring are in `data/evaluation/images/`.

![First generated page](samples/ai_generated/ai_generated_01.png)

![Second generated page](samples/ai_generated/ai_generated_02.png)

## Automated testing

The unit tests mock TrOCR. They do not download weights.

```bash
python -m pytest tests
```

The full run after the Stage 8B documentation update reported **88 passed**. See the test files for the current count after you run the command.

## Actual experimental results

Both experiments used `microsoft/trocr-base-handwritten` on MPS. Configuration A is the original RGB line. Configuration B is grayscale, Gaussian blur, and CLAHE. Adaptive thresholding was off. Rates are corpus rates. Full tables and per-line strings are in [docs/EXPERIMENTAL_EVALUATION.md](docs/EXPERIMENTAL_EVALUATION.md).

### Computer font

Three Bradley Hand lines: Amoxicillin, Ibuprofen, and Paracetamol. Source: `results/evaluation_summary.json`.

| | Strict CER | Strict WER | Normalized CER | Normalized WER |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.258 | 2.000 | 0.065 | 0.667 |
| Preprocessed | 0.226 | 1.667 | 0.000 | 0.000 |

On normalized CER, 1 line improved, 2 were unchanged, and 0 worsened. The improved line was Ibuprofen: `1 buprofen .` became `ibuprofen .`. Mean inference time was 0.294 s original and 0.205 s preprocessed. Mean preprocessing time was 0.00094 s.

### ChatGPT-generated images

Twenty line crops from two generated pages, ten print and ten cursive. These are not human handwriting samples. Source: `results/ai_generated/evaluation_summary.json`.

| | Strict CER | Strict WER | Normalized CER | Normalized WER |
| --- | ---: | ---: | ---: | ---: |
| All, original | 0.144 | 1.350 | 0.064 | 0.850 |
| All, preprocessed | 0.153 | 1.150 | 0.069 | 0.600 |
| Print, original | 0.202 | 1.800 | 0.053 | 0.900 |
| Print, preprocessed | 0.181 | 1.500 | 0.032 | 0.500 |
| Cursive, original | 0.093 | 0.900 | 0.074 | 0.800 |
| Cursive, preprocessed | 0.130 | 0.800 | 0.102 | 0.700 |

On normalized CER across all 20 lines, 2 improved, 16 were unchanged, and 2 worsened. Print normalized CER fell. Cursive normalized CER rose. Word error can exceed 1 because a one-word reference is compared with a prediction that contains extra tokens, such as a separated letter and a period.

Preprocessing did not move both experiments in the same direction. It lowered normalized character error on the three font lines and raised it slightly on the 20 generated lines.

## Complex synthetic prescription smoke test

This run is not part of the tables above. It does not change `results/evaluation_summary.json` or `results/ai_generated/evaluation_summary.json`.

The image is `samples/synthetic_complex_prescription.png`, a 900 by 1100 computer-font drawing. It uses printed Arial for the header and form rules, Bradley Hand Bold in blue for `Amoxicillin 500 mg`, `Ibuprofen 200 mg`, and `Paracetamol`, a gray `COPY` watermark, and a signature. It is not a photograph of human handwriting, and it does not identify a writer. The drawing script is not in the repository. The recorded strings are in `results/complex_synthetic/smoke_test.json`.

Recognition used RGB crops with no grayscale, blur, CLAHE, or adaptive threshold. The device was MPS. The model was `microsoft/trocr-base-handwritten`. Configurations B and C used the half-open rectangle `(left, top, right, bottom) = (50, 230, 860, 900)`. Blue-ink bounds were hue 90–140, saturation at least 40, and value at least 30. Boxes for B and C are coordinates inside that rectangle.

| Configuration | Lines | Predictions |
| --- | ---: | --- |
| A. Full image, Otsu | 7 | `City Clinic`; `Printed prescription form`; `Amaxicillin 500 mg.`; `temprofensionning`; `paracetamol _`; `2x`; `Signature` |
| B. ROI, Otsu | 3 | `Amoxicillin 500 mg.`; `tomprofences among`; `Paracetational #` |
| C. ROI and blue ink | 3 | `Amoxicillin 500 mg`; `toumprofen 200ong`; `paracetantol` |

The rectangle removed the printed header and the signature from the detector, so the line count fell from 7 to 3. That is a change in which regions were selected. It is not a measured gain in OCR accuracy. None of the three configurations transcribed all three medication lines correctly. Ibuprofen was wrong in all three. Paracetamol was wrong in all three. The blue-ink boxes were narrower than the Otsu boxes inside the same rectangle, and the predicted strings were not uniformly closer to the drawn text. These measurements do not show that region selection or HSV filtering consistently improves OCR accuracy.

## Known limitations

- The datasets are small: 3 font lines and 20 generated lines. The same ten names are repeated on both generated pages.
- There are no photographs of human handwriting and no identifiable writers. Print and cursive here are generated styles.
- The scored manifests contain medication names only. The separate computer-font page includes printed doses and a signature, but those strings were not scored and were not interpreted as treatment. There is no clinical validation.
- Segmentation expects upright, separated lines. It does not deskew, and it does not split columns. A page border or textured background can glue every row into one region.
- A manual rectangle can exclude a header or a signature. Excluding those regions is not the same as reading the remaining lines correctly.
- Blue-ink isolation ignores black ink. A colored background, a shadow, or a lighting change can mark the wrong pixels or drop a blue stroke. Form rules and a watermark can remain inside the RGB crop that TrOCR reads.
- TrOCR reads one line. The checkpoint was not trained or fine-tuned for this project.
- Strict scores count case and punctuation. A correct name in lowercase, or a name followed by a period, is still an error under the strict rules.
- Dictionary suggestions compare short token windows. They can point at a similar string and still be the wrong medication. The list does not contain every name. The score is not clinical confidence, and doses, frequencies, and instructions are not interpreted.
- `requirements.txt` does not pin versions, so a later install can differ from the table above.
- The second generated page was cropped with the half-open box `(140, 40, 660, 1410)` and segmented with `min_pixels=3`, `min_height=20`, `merge_gap=5`, and `padding=8`. That crop is not saved as a script. The saved line images are the evaluation inputs.

## AI assistance disclosure

ChatGPT assisted with project planning, architecture decisions, algorithm selection, development prompts, experimental result interpretation, and synthetic image generation. The two generated source pages are in `samples/ai_generated/`. Cursor Agent assisted with implementation, tests, debugging, evaluation, and documentation from the project owner's stage specifications, including the optional rectangle, the HSV blue-ink mask, full-line token-window matching, the computer-font prescription smoke test, and this documentation update. The TrOCR checkpoint is pretrained and was not trained or fine-tuned here. The complex prescription page was drawn as a computer font during that implementation work. It is not a ChatGPT page and it is not human handwriting.

The git history records commits authored by Iulian Igas. This repository does not record which lines were typed by hand and which were accepted from an agent. That split needs confirmation from the project owner. Details and the items that still need confirmation are in [docs/AI_DISCLOSURE.md](docs/AI_DISCLOSURE.md).

## License

MediScript is released under the MIT License. Copyright (c) 2026 Iulian Igas. See [LICENSE](LICENSE).

## Further reading

- [Technical documentation](docs/TECHNICAL_DOCUMENTATION.md)
- [Experimental evaluation](docs/EXPERIMENTAL_EVALUATION.md)
- [AI assistance disclosure](docs/AI_DISCLOSURE.md)
