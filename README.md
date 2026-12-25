# Face Mask Detection

Finds every face in an image and classifies it as **with mask**, **without mask** or **mask worn incorrectly**. A YOLO11-nano detector is fine-tuned on a public dataset and served through a Streamlit app that accepts images, photos, videos and a live webcam.

**Demo:** not deployed yet. Follow the steps below to run it locally.

## Results

Measured on 128 test images that were not used for training or tuning:

| Class | Faces | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| With mask | 460 | 0.951 | 0.893 | 0.921 | 0.952 | 0.680 |
| Without mask | 146 | 0.856 | 0.776 | 0.814 | 0.849 | 0.578 |
| Worn incorrectly | 22 | 0.796 | 0.591 | 0.678 | 0.750 | 0.456 |
| **Mean** | **628** | **0.868** | **0.753** | **0.804** | **0.850** | **0.571** |

### Limitations
- *Worn incorrectly* is the weakest class: the training set has only 81 examples, and 22 test faces are too few for a precise score.
- Very small faces are often missed.
- Exact duplicate images were removed before splitting, but some different photos show the same person, so results on new people may be lower.

## Run locally

Requires Python 3.12.

```
git clone https://github.com/Morzak19/face-mask-detection.git
cd face-mask-detection
pip install -r requirements.txt
streamlit run app.py
```

To re-run the training notebook, install `requirements-notebook.txt` and open `notebooks/face_mask_detection.ipynb`. It downloads the dataset itself. A GPU is recommended.

## Dataset

[Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) on Kaggle: 853 images, 4,072 labelled faces, CC0 public domain. After removing 5 duplicates, the 848 images are split 593 / 127 / 128 into train, validation and test. The images in `samples/` come from the test split.

## Project structure

```
app.py                     Streamlit interface
model/preprocess.py        Resizing, padding and box conversion
model/predict.py           Loads the ONNX model; inference(data) returns the detections
model/weights/             Exported model (.onnx used by the app, .pt for PyTorch)
notebooks/                 Data analysis, training, evaluation and export
samples/                   Example images
requirements.txt           Packages for the app
requirements-notebook.txt  Extra packages for the notebook
```

## Team

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## Credits

Built with [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), licensed under AGPL-3.0.
