# Low-Resource Uyghur Speech Recognition (ASR) — Deep Learning Fine-Tuning

End-to-end Automatic Speech Recognition (ASR) pipeline fine-tuning Meta's 300M-parameter **Wav2Vec2-XLS-R** (`facebook/wav2vec2-xls-r-300m`) architecture using **Connectionist Temporal Classification (CTC)** loss for low-resource Uyghur speech-to-text transcription.

Developed as part of the **IIT Madras Deep Learning Practice (DLP) Competition**, achieving a final validation **Character Error Rate (CER) of 3.20% (0.0320)**.

---

## Project Overview

Low-resource speech recognition presents challenges around limited labeled audio, variable-length sequences, and domain-specific orthography. This project implements a complete training and inference workflow in PyTorch and Hugging Face Transformers:

- **Phonemic-Aware Preprocessing:** Designed a custom character-level vocabulary (`36` tokens) that strips punctuation while strictly preserving case sensitivity, as mixed-case Latin transliteration encodes distinct Uyghur phonemes.
- **Data Filtering & Augmentation:** Filtered out corrupted audio and duration outliers (`< 0.5s` or `> 20s`), retaining **7,235** clean samples (`6,656` train / `579` validation). Applied on-the-fly acoustic augmentations (`p = 0.5`), including speed perturbation (`0.9x–1.1x`) and SNR-controlled Gaussian noise (`10–25 dB`).
- **Memory-Efficient Fine-Tuning:** Froze the pretrained CNN feature encoder to preserve low-level acoustic representations while fine-tuning the Transformer layers and CTC head on a single NVIDIA T4 GPU using FP16 mixed precision, gradient checkpointing, and gradient accumulation.

---

## Model Architecture & Training Configuration

| Component | Configuration |
| :--- | :--- |
| **Base Checkpoint** | `facebook/wav2vec2-xls-r-300m` (300M parameters) |
| **Objective Function** | Connectionist Temporal Classification (`CTC`, mean reduction) |
| **Sampling Rate** | `16,000 Hz` (mono) |
| **Batch Size** | `4` per device × `4` gradient accumulation steps (Effective batch size: `16`) |
| **Optimizer & LR** | AdamW, `3e-4` learning rate with `500` warmup steps |
| **Precision & Memory** | `FP16` mixed precision, Gradient Checkpointing, Length Grouping |
| **Epochs / Steps** | `30` epochs (`12,480` total optimization steps) |

---

## Results & Progression

Evaluated every 250 steps on the validation split (`579` utterances) using Character Error Rate (CER):

| Training Step | Training Loss | Validation Loss | Validation CER |
| :---: | :---: | :---: | :---: |
| 250 | 12.7955 | 3.2626 | 1.0000 (100.0%) |
| 500 | 5.6422 | 0.7589 | 0.1950 (19.50%) |
| 1,000 | 3.1885 | 0.3425 | 0.0988 (9.88%) |
| 2,500 | 1.9079 | 0.2170 | 0.0654 (6.54%) |
| 5,000 | 1.0582 | 0.1812 | 0.0472 (4.72%) |
| 10,000 | 0.5486 | 0.1788 | 0.0350 (3.50%) |
| **12,250 (Best)** | **0.3217** | **0.1806** | **0.0321 (3.21%)** |
| **Final Eval (30 Epochs)** | — | **0.1806** | **0.0320 (3.20%)** |

---

## Repository Structure

```text
├── uyghur-asr-wav2vec2-finetuning.ipynb   # Complete preprocessing, training, evaluation, and test inference notebook
└── README.md                              # Project documentation and experimental results
```

---

## Tech Stack

- **Deep Learning:** PyTorch, Hugging Face (`transformers`, `datasets`, `accelerate`, `evaluate`)
- **Audio & Signal Processing:** `librosa`, `soundfile`
- **Data & Evaluation:** `numpy`, `pandas`, `scikit-learn`, `jiwer`

---

## How to Run

1. **Install Dependencies:**
   ```bash
   pip install transformers datasets accelerate evaluate jiwer soundfile librosa
   ```
2. **Dataset Setup:**
   Place the competition dataset (`train.csv`, `test.csv`, and `wavs/` directory) in your working data path and update `DATA_DIR` in Cell 2 of the notebook.
3. **Train & Generate Predictions:**
   Run all cells sequentially to build the custom `vocab.json`, fine-tune `Wav2Vec2ForCTC`, evaluate validation CER, and export test set predictions to `submission.csv`.
