# Student Stress/Depression Detection

A small project that predicts student depression/stress levels using a pre-trained Keras model.

**Project files**

- `depression_model.h5` — Trained Keras model for predicting stress/depression levels.
- `student_depression_dataset.csv` — Dataset used for training/evaluation.
- `student_health.py` — Example script to load the model and run predictions.

## Requirements

- Python 3.8+
- TensorFlow / Keras
- pandas
- numpy

You can install the common dependencies with:

```
pip install -r requirements.txt
```

(If you don't have a `requirements.txt`, install manually: `pip install tensorflow pandas numpy`)

## Quick Start

1. Place all files in the same folder (already provided in this repo).
2. Run the example script to load the model and make a prediction:

```
python student_health.py
```

The script is expected to load `depression_model.h5` from the project root. Modify `student_health.py` to pass input data or to integrate with a UI/service.

## Usage Notes

- `student_health.py` currently contains example code for preprocessing and inference. Inspect and adapt the input processing to match how you collect student responses.
- If you want to retrain the model, use `student_depression_dataset.csv` as the training source and create a training script that saves a new `depression_model.h5`.

## Suggested Next Steps

- Add a `requirements.txt` with pinned package versions.
- Add usage examples or a small CLI/wrapper around `student_health.py` to accept inputs.
- Add unit tests for preprocessing and inference.

## License & Contact

This repository doesn't include a license; add one if you plan to share or publish. For questions, open an issue or contact the maintainer.
