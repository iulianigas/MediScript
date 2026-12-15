# AI assistance disclosure

This file records what can be confirmed from the repository and from the project owner's statements in the Cursor session that produced the evaluation and these documents. It does not assign a percentage of the work to any person, and it does not describe work that is not recorded.

The TrOCR model is the public pretrained checkpoint `microsoft/trocr-base-handwritten`. It was not trained or fine-tuned for MediScript. No training loop, optimizer step, or saved fine-tuned weights are part of this repository.

## What is confirmed

### ChatGPT

The project owner confirms that ChatGPT assisted with:

- project planning
- architecture decisions
- algorithm selection
- development prompts
- experimental result interpretation
- synthetic image generation

The synthetic image generation produced these two source pages:

- `samples/ai_generated/ai_generated_01.png`
- `samples/ai_generated/ai_generated_02.png`

The 20 evaluation crops in `data/evaluation/images/ai_generated_*.png` were cut from those two files. They are not photographs of human handwriting. The category names are `ai_generated_print` and `ai_generated_cursive`. Print and cursive name generated styles. They do not identify a human writer.

The computer-font page `samples/synthetic_three_lines.png` is separate. It was drawn with Bradley Hand Bold during implementation. It is not one of the ChatGPT source pages.

The complex page `samples/synthetic_complex_prescription.png` is also separate. It was drawn during the later implementation work with computer fonts: printed Arial for the header and form rules, and blue Bradley Hand Bold for three medication lines, plus a gray watermark and a signature. It is not a ChatGPT source page, and it is not a photograph of human handwriting. The drawing script was not added to the repository. Its smoke-test strings are in `results/complex_synthetic/smoke_test.json`.

The project owner also stated that the proposed medication names match the intended text. Those names are the `ground_truth` column in `data/evaluation/ai_generated_ground_truth.csv`.

### Cursor Agent

Cursor Agent, in the session that built this prototype from the owner's stage specifications, assisted with:

- project layout, module implementation, and unit tests
- debugging of recognition, segmentation, the Streamlit page, and the evaluation metrics
- the evaluation run on the computer-font lines and the run on the 20 generated lines
- the charts in `results/ai_generated/`
- this documentation
- the optional manual rectangle, the configurable HSV blue-ink mask, horizontal projection on an optional mask, and full-line medication matching with token windows
- the unit tests for those functions, and the controlled smoke test on `samples/synthetic_complex_prescription.png`
- the documentation update that records those additions and the measured predictions

That later assistance did not train or fine-tune TrOCR. It did not replace the earlier evaluation numbers. The smoke test is reported as a change in which regions were selected. It is not reported as a consistent improvement in OCR accuracy.

The agent visually checked that each saved crop showed the corresponding full word before the generated-image evaluation was run. That check is an agent inspection of the image files. It is not a separate clinical review.

The three-line computer-font page, `samples/synthetic_three_lines.png`, was drawn in that implementation work with Bradley Hand Bold. The drawing script was not added to the repository. The same is true of the later complex computer-font page.

### Git history

`git log` records the implementation commits with author name Iulian Igas and email `igasiulian@gmail.com`. The commit subjects through the documentation commit are:

- Initialize MediScript project structure
- Implement image preprocessing and unit tests
- Implement TrOCR handwriting recognition with MPS support
- Add medication name matching and dictionary tests
- Implement automatic text line segmentation
- Integrate MediScript Streamlit interface
- Add reproducible OCR evaluation pipeline
- Evaluate preprocessing on AI-generated handwriting samples
- Finalize technical documentation and AI disclosure

The optional region, blue-ink mask, full-line matching, complex-page image, and smoke-test file are later working-tree changes. They are not a commit in this list.

The author field identifies the git author. It does not, by itself, say which lines were typed by hand and which were accepted from Cursor Agent.

## Needs confirmation from the project owner

The following points are not established by the files in this repository. They should be corrected by the project owner if they are wrong.

- Which parts of each commit were written independently by the student, edited after an agent draft, or accepted unchanged from Cursor Agent. The ChatGPT roles listed above do not record that split.
- Whether anyone other than the agent inspected every line crop visually. The owner confirmed the intended medication names. Confirmation of the names is not the same statement as a pixel-level inspection of every crop.
- Whether any additional human handwriting, not stored in this repository, was collected and then excluded.
- Whether the Bradley Hand page was reviewed by the owner before it was used as the font smoke test, beyond the ground truth stored in `data/evaluation/ground_truth.csv`.

Until those points are confirmed, this disclosure should not be read as a claim that the implementation was produced without AI assistance, or as a claim that it was produced only by AI assistance.

## What the tools did not do

- The recognizer was not trained or fine-tuned.
- Predictions were not replaced by fuzzy dictionary matches in the evaluation.
- Human handwriting samples were not invented to fill the manifest.
- Evaluation numbers in `results/evaluation_summary.json` and `results/ai_generated/evaluation_summary.json` were computed by `evaluate.py` from the saved images and were not typed in as target scores. The complex-page predictions in `results/complex_synthetic/smoke_test.json` were recorded from a separate recognition run and were not edited to look closer to the drawn text.
- This disclosure does not authorize clinical use of the prototype.
