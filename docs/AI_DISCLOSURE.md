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

The project owner also stated that the proposed medication names match the intended text. Those names are the `ground_truth` column in `data/evaluation/ai_generated_ground_truth.csv`.

### Cursor Agent

Cursor Agent, in the session that built this prototype from the owner's stage specifications, assisted with:

- project layout, module implementation, and unit tests
- debugging of recognition, segmentation, the Streamlit page, and the evaluation metrics
- the evaluation run on the computer-font lines and the run on the 20 generated lines
- the charts in `results/ai_generated/`
- this documentation

The agent visually checked that each saved crop showed the corresponding full word before the generated-image evaluation was run. That check is an agent inspection of the image files. It is not a separate clinical review.

The three-line computer-font page, `samples/synthetic_three_lines.png`, was drawn in that implementation work with Bradley Hand Bold. The drawing script was not added to the repository.

### Git history

`git log` records the implementation commits with author name Iulian Igas and email `igasiulian@gmail.com`. The commit subjects through the evaluation commit are:

- Initialize MediScript project structure
- Implement image preprocessing and unit tests
- Implement TrOCR handwriting recognition with MPS support
- Add medication name matching and dictionary tests
- Implement automatic text line segmentation
- Integrate MediScript Streamlit interface
- Add reproducible OCR evaluation pipeline
- Evaluate preprocessing on AI-generated handwriting samples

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
- Evaluation numbers in `results/` were computed by `evaluate.py` from the saved images and were not typed in as target scores.
- This disclosure does not authorize clinical use of the prototype.
