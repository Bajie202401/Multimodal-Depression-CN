# Data Preparation

## Data Privacy
Due to strict privacy regulations regarding clinical depression data, we cannot release the original audio and text data (CMDC, EATD, PDCH).

## Expected Data Format
Users must prepare their own datasets in the following CSV format:

| Column | Description | Example |
|String|---|---|
| `audio_path` | Relative path to the .wav file | `data/audio/001.wav` |
| `text` | Transcribed text content | "我最近感觉很累..." |
| `label` | 0 for Control, 1 for Depressed | `1` |
| `split` | Dataset split: train, val, or test | `train` |
| `subject_id` | Unique identifier for the speaker | `sub_001` |

## Sample
A sample manifest is provided in `sample_manifest.csv`.
You can generate this manifest using the `scripts/prepare_data.py` (if applicable) or manually.

