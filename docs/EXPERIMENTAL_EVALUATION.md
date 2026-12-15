# Experimental evaluation

This report uses the CSV and JSON files stored in the repository. It does not add measurements.

Two experiments are reported separately.

- Computer font: `results/evaluation_details.csv` and `results/evaluation_summary.json`
- ChatGPT-generated images: `results/ai_generated/evaluation_details.csv` and `results/ai_generated/evaluation_summary.json`

The generated images are not photographs of human handwriting. Print and cursive in the second experiment are generated styles, not identifiable writers.

A later smoke test on a computer-font prescription page is stored separately in `results/complex_synthetic/smoke_test.json`. It is not one of the two experiments below, and it does not change the rates in this report. The page is not genuine human handwriting. Restricting segmentation to a rectangle changed which regions were recognized. The recorded strings do not show that the rectangle or HSV blue-ink filtering consistently improves OCR accuracy. The predictions are listed in the README and in the technical documentation.

## Research question

How does classical image preprocessing affect the accuracy of transformer-based handwritten prescription recognition?

The runs below answer that question only for the samples in each manifest.

## Methodology

The recognizer is the pretrained checkpoint `microsoft/trocr-base-handwritten`, loaded once per run and used in evaluation mode. It was not trained or fine-tuned on these images. Generation is `recognize_text`, which calls `model.generate` with `max_new_tokens=64`. No other generation setting is changed between configurations.

Each line is scored twice.

| Configuration | Image passed to TrOCR |
| --- | --- |
| Original | The RGB crop, with no preprocessing |
| Preprocessed | Grayscale, Gaussian blur with a 3 by 3 kernel, and CLAHE with clip limit 2.0 and 8 by 8 tiles |

Adaptive thresholding is off in both experiments. Dictionary matching is not applied to any prediction.

One untimed recognition call warms the model. Later calls are timed with `time.perf_counter`. On MPS, `torch.mps.synchronize()` runs before the start and after `recognize_text` returns. Preprocessing time is the CPU time of `preprocess_image` and is not added to the inference time.

Both reported runs used device `mps`. The missing encoder pooler weights are initialized at load and are not used by generation.

### Independent and dependent variables

The independent variable is the image configuration: original RGB, or grayscale plus Gaussian blur plus CLAHE.

The dependent variables are:

- strict character error rate
- strict word error rate
- normalized character error rate
- normalized word error rate
- per-image inference time
- preprocessing time

Improved, unchanged, and worsened labels use per-image normalized CER. Improved means the preprocessed rate is lower. Corpus CER and WER are not those labels. They are total edits divided by total reference length.

### Strict and normalized metrics

Strict character error keeps every character, including spaces, case, and punctuation.

Strict word error splits on whitespace with `str.split()`. Repeated whitespace is one separator. Leading and trailing whitespace is ignored. Case is preserved. Punctuation stays on the token. A one-word reference predicted as several tokens can have a word error above 1.

Normalized text is lowercased. Punctuation and underscores become spaces. Whitespace is collapsed. Digits are kept. Medication names are not corrected.

The normalization rules are also stored in each summary JSON file.

## Dataset composition

### Computer font

Manifest: `data/evaluation/ground_truth.csv`.

Three line crops from `samples/synthetic_three_lines.png`, category `synthetic_font`. The page was drawn with Bradley Hand Bold. The drawing script is not in the repository. The crops were taken with `segment_lines` at its default settings. Each crop contains one name.

| Image | Ground truth |
| --- | --- |
| `synthetic_font_line_01.png` | Amoxicillin |
| `synthetic_font_line_02.png` | Ibuprofen |
| `synthetic_font_line_03.png` | Paracetamol |

![Synthetic three-line page](../samples/synthetic_three_lines.png)

The reference length is 31 characters and 3 words.

### ChatGPT-generated images

Manifest: `data/evaluation/ai_generated_ground_truth.csv`.

The project owner stated that `samples/ai_generated/ai_generated_01.png` and `samples/ai_generated/ai_generated_02.png` were generated with ChatGPT. Each page shows the same ten names, five in a print style and five in a cursive style.

![First generated page](../samples/ai_generated/ai_generated_01.png)

![Second generated page](../samples/ai_generated/ai_generated_02.png)

`samples/ai_generated/ai_generated_01.png` was segmented with the default `segment_lines` call: `min_pixels=3`, `min_height=10`, `merge_gap=5`, and `padding=8`. That call returned ten crops.

`samples/ai_generated/ai_generated_02.png` includes a generated table surface. The default call treated the page border as text and returned one region. The scored crops come from this half-open rectangle on the original RGB page, in `(left, top, right, bottom)` order:

`(140, 40, 660, 1410)`

That rectangle is the NumPy slice `image[40:1410, 140:660]`. `segment_lines` was then called on the slice with:

| Parameter | Value |
| --- | ---: |
| `min_pixels` | 3 |
| `min_height` | 20 |
| `merge_gap` | 5 |
| `padding` | 8 |

Only `min_height` differs from the function default. The higher minimum dropped one stray mark between Aspirin and Metformin and left ten lines. This crop is not saved as a script. The files in `data/evaluation/images/ai_generated_02_line_01.png` through `ai_generated_02_line_10.png` are the inputs that were scored.

Each saved crop was checked visually and contains the corresponding full word. The project owner confirmed that the proposed names match the intended text.

| Lines | Category | Names, top to bottom |
| --- | --- | --- |
| `ai_generated_01_line_01` to `_05`, and `ai_generated_02_line_01` to `_05` | `ai_generated_print` | Paracetamol, Ibuprofen, Amoxicillin, Aspirin, Metformin |
| `ai_generated_01_line_06` to `_10`, and `ai_generated_02_line_06` to `_10` | `ai_generated_cursive` | Omeprazole, Cetirizine, Diclofenac, Atorvastatin, Azithromycin |

There are 20 lines, 10 print and 10 cursive, from two source images. The reference length is 202 characters and 20 words. Print accounts for 94 characters and 10 words. Cursive accounts for 108 characters and 10 words.

## Computer-font results

Source: `results/evaluation_summary.json` and `results/evaluation_details.csv`.

| | Strict CER | Strict WER | Normalized CER | Normalized WER |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.258 | 2.000 | 0.065 | 0.667 |
| Preprocessed | 0.226 | 1.667 | 0.000 | 0.000 |

Normalized CER changes: 1 improved, 2 unchanged, 0 worsened.

| Ground truth | Original | Preprocessed | Normalized CER |
| --- | --- | --- | --- |
| Amoxicillin | `amoxicillin .` | `amoxicillin .` | 0 to 0 |
| Ibuprofen | `1 buprofen .` | `ibuprofen .` | 0.222 to 0 |
| Paracetamol | `paracetamol` | `paracetamol` | 0 to 0 |

After normalization, preprocessing removed the inserted `1` on Ibuprofen and left the other two names matching. Strict scores stay above zero because the predictions are lowercase and two of them include a separate period token. Strict WER of 2.0 on the original run is 6 word edits over 3 reference words.

Mean inference time was 0.294 s for the original images and 0.205 s for the preprocessed images. Mean preprocessing time was 0.00094 s. The first original call, 0.496 s, is slower than the later calls.

On these three font lines, the preprocessed configuration has the lower corpus error rates. That statement is limited to this smoke test.

## ChatGPT-generated results

Source: `results/ai_generated/evaluation_summary.json` and `results/ai_generated/evaluation_details.csv`.

Charts drawn from those values:

- [Corpus character error rate](../results/ai_generated/corpus_cer.svg)
- [Corpus word error rate](../results/ai_generated/corpus_wer.svg)
- [Normalized character error rate by sample](../results/ai_generated/sample_normalized_cer.svg)

### Overall

| | Strict CER | Strict WER | Normalized CER | Normalized WER |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.144 | 1.350 | 0.064 | 0.850 |
| Preprocessed | 0.153 | 1.150 | 0.069 | 0.600 |

Strict CER is 29/202 original and 31/202 preprocessed. Normalized CER is 13/202 original and 14/202 preprocessed. Strict WER is 27/20 original and 23/20 preprocessed. Normalized WER is 17/20 original and 12/20 preprocessed.

Normalized CER changes: 2 improved, 16 unchanged, 2 worsened.

Corpus character error rose slightly after preprocessing. Corpus word error fell. Those two outcomes can happen together because a word edit counts a whole token once, while a character edit counts each changed character. A prediction can lose a space, which lowers the word count, and still change letters.

### Print versus cursive

| | Strict CER | Strict WER | Normalized CER | Normalized WER |
| --- | ---: | ---: | ---: | ---: |
| Print, original | 0.202 | 1.800 | 0.053 | 0.900 |
| Print, preprocessed | 0.181 | 1.500 | 0.032 | 0.500 |
| Cursive, original | 0.093 | 0.900 | 0.074 | 0.800 |
| Cursive, preprocessed | 0.130 | 0.800 | 0.102 | 0.700 |

Print normalized CER fell from 0.053 to 0.032. The print change counts are 2 improved, 8 unchanged, and 0 worsened.

Cursive normalized CER rose from 0.074 to 0.102. The cursive change counts are 0 improved, 8 unchanged, and 2 worsened.

### Improved and worsened lines

Normalized CER improved on two print lines from the first page:

| Image | Ground truth | Original | Preprocessed |
| --- | --- | --- | --- |
| `ai_generated_01_line_03.png` | Amoxicillin | `Amaxicillin .` | `amoxicillin .` |
| `ai_generated_01_line_05.png` | Metformin | `Metform in` | `metformin` |

Normalized CER worsened on two cursive lines from the second page:

| Image | Ground truth | Original | Preprocessed |
| --- | --- | --- | --- |
| `ai_generated_02_line_06.png` | Omeprazole | `O meprazole` | `Omegazzle` |
| `ai_generated_02_line_10.png` | Azithromycin | `Aeithromycin` | `faithromycin` |

Two unchanged lines still changed their strings. The normalized character error stayed the same.

| Image | Ground truth | Original | Preprocessed | Normalized CER |
| --- | --- | --- | --- | --- |
| `ai_generated_01_line_08.png` | Diclofenac | `Diplofenac` | `diclofenae` | 0.100 to 0.100 |
| `ai_generated_02_line_03.png` | Amoxicillin | `A moxicillin .` | `Amaxicillin .` | 0.091 to 0.091 |

### All predictions

These are the strings written in `results/ai_generated/evaluation_details.csv`. Nothing in this table was corrected with the medicine list.

| Image | Ground truth | Original | Preprocessed |
| --- | --- | --- | --- |
| 01 line 01 | Paracetamol | `paracetamol` | `paracetamol` |
| 01 line 02 | Ibuprofen | `I buprofen .` | `I buprofen .` |
| 01 line 03 | Amoxicillin | `Amaxicillin .` | `amoxicillin .` |
| 01 line 04 | Aspirin | `aspirin` | `aspirin` |
| 01 line 05 | Metformin | `Metform in` | `metformin` |
| 01 line 06 | Omeprazole | `Omegazzle` | `Omegazzle` |
| 01 line 07 | Cetirizine | `Cetirizine` | `Cetirizine` |
| 01 line 08 | Diclofenac | `Diplofenac` | `diclofenae` |
| 01 line 09 | Atorvastatin | `Atorvastatin .` | `Atorvastatin .` |
| 01 line 10 | Azithromycin | `A zithromycin` | `A zithromycin` |
| 02 line 01 | Paracetamol | `paracetamol` | `paracetamol` |
| 02 line 02 | Ibuprofen | `I buprofen .` | `I buprofen .` |
| 02 line 03 | Amoxicillin | `A moxicillin .` | `Amaxicillin .` |
| 02 line 04 | Aspirin | `aspirin .` | `aspirin` |
| 02 line 05 | Metformin | `Metformin` | `Metformin` |
| 02 line 06 | Omeprazole | `O meprazole` | `Omegazzle` |
| 02 line 07 | Cetirizine | `Cetirizine` | `Cetirizine` |
| 02 line 08 | Diclofenac | `Diplofenac` | `Diplofenac` |
| 02 line 09 | Atorvastatin | `Atorvastatin` | `Atorvastatin` |
| 02 line 10 | Azithromycin | `Aeithromycin` | `faithromycin` |

Exact matches on both configurations are image 1 Cetirizine and image 2 Metformin, Cetirizine, and Atorvastatin. Several other lines match only after normalization, because of case or a trailing period.

Repeated failures are visible without averaging. Both Ibuprofen crops were read as `I buprofen .` in both configurations. Both original Diclofenac crops were read as `Diplofenac`. Image 1 Omeprazole was `Omegazzle` in both configurations, and preprocessing turned the second Omeprazole crop into that same string.

## Runtime

Means exclude the warm-up call.

| Experiment | Mean original inference | Mean preprocessed inference | Mean preprocessing |
| --- | ---: | ---: | ---: |
| Computer font | 0.294 s | 0.205 s | 0.00094 s |
| ChatGPT-generated images | 0.252 s | 0.365 s | 0.00049 s |

Preprocessing itself is under a millisecond on these crops. It does not explain the inference means.

On the generated set, most timed calls are between about 0.11 s and 0.26 s. Three calls are much slower:

| Image | Configuration | Time |
| --- | --- | --- |
| `ai_generated_02_line_02.png` | Original | 1.273 s |
| `ai_generated_02_line_02.png` | Preprocessed | 2.858 s |
| `ai_generated_01_line_08.png` | Preprocessed | 1.242 s |

Image 2 Amoxicillin's original call took 0.747 s. The 2.858 s call is the main reason the preprocessed mean is higher than the original mean. The summary reports the arithmetic mean, not a median, so that outlier remains in the published average.

## Threats to validity

- The samples are few. Three font lines cannot support a general claim, and 20 generated lines are still a small set.
- The generated set repeats ten names on two pages. Lines are not independent draws from a larger vocabulary.
- The images were generated. They do not sample human writers, pens, paper, or clinical scanning conditions. A result on these pages does not transfer automatically to genuine handwriting.
- One generated page required a manual crop before segmentation. A different crop could change the pixels the model sees. That procedure is described above and is not a checked-in script.
- Only one preprocessing configuration was compared. Adaptive thresholding was not part of the scored configuration. Other blur sizes or CLAHE settings were not measured.
- One pretrained checkpoint and one MPS device were used. CPU timings were not collected for these manifests.
- Strict metrics treat case and punctuation as errors. A lowercase name with the right letters can look like a failure under strict CER and a success under normalized CER.
- Word error above 1 is a property of extra tokens, not a second definition of accuracy. Reporting WER without that context overstates how much of the name was missed.
- Inference means are sensitive to a few slow calls. The mean is not a typical per-line time for every row in the CSV.
- There is no clinical review, no dose transcription, and no patient context. A correct medication name in this study is not a correct prescription reading.

## Conclusions

Preprocessing does not always improve recognition in these measurements.

On the three computer-font lines, grayscale, blur, and CLAHE lowered every reported corpus rate. Normalized character and word error reached 0. The change that normalization counts is the Ibuprofen line, where the original output inserted a leading `1` and the preprocessed output did not. Case and trailing periods still count as strict errors.

On the 20 ChatGPT-generated lines, the same configuration raised corpus strict CER from 0.144 to 0.153 and corpus normalized CER from 0.064 to 0.069. It lowered corpus strict WER from 1.350 to 1.150 and corpus normalized WER from 0.850 to 0.600. Print normalized CER fell, and cursive normalized CER rose. Two lines improved, two worsened, and sixteen were unchanged on normalized CER.

The font smoke test and the generated-image test therefore point in different directions on normalized character error. Neither test is a study of genuine human handwriting.
