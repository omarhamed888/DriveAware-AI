# DriveAware AI

A local university project on driver drowsiness detection using TensorFlow/Keras, OpenCV, MediaPipe and Streamlit. The classifiers estimate eye state and yawning. Separate timing rules generate the alerts. This prototype has no on-road validation.

## Start here

- [Project proposal (PDF)](PROJECT_PROPOSAL.pdf) and [editable proposal](PROJECT_PROPOSAL.md)
- [Arabic discussion guide with code links, architecture, worked examples and rehearsal plan](docs/DISCUSSION_AR.md)
- [Evaluation results](models/evaluation_results.json) and [training histories](models/histories)

On a new Windows machine, extract the ZIP first. Open PowerShell in the folder containing this README. With Python 3.11 installed, run the following once. Internet access is required to install packages.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The trained classifiers and face landmark bundle are included. No training or dataset download is required for camera and upload modes. The course submission ZIP also contains two stills in `assets/demo/` for **Sample demo**. A plain GitHub checkout excludes raw dataset images. Use a video or restore the two Yawn-Eye test images listed below.

## Run the demo

On the configured Windows machine, double-click **Run_DriveAware.cmd** in the project directory. The launcher reopens an existing instance or starts Streamlit. Keep its terminal open during the demo. The default address is [127.0.0.1:8501](http://127.0.0.1:8501). For a terminal launch from PowerShell use

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

1. **Dashboard** shows local model files and saved results. Choose a model on the training chart to compare training and validation accuracy by epoch.
2. **Video analysis â†’ Sample demo â†’ Run sample** runs the real classifiers on a five-second staged sequence using two repeated Yawn-Eye test images. With the supplied MobileNetV2 models and defaults, the sample transitions through Normal, Warning, Drowsy and back to Normal. The timeline is illustrative. It cannot validate real driving behavior.
3. **Video analysis â†’ Upload video** accepts MP4, AVI, MOV and MKV with a decoder supported by OpenCV. Prefer a constant frame rate and one well-lit face. Stride 1 samples every frame. Higher strides reduce CPU work and can miss brief blinks. Timestamps use frame index divided by reported FPS. Download CSV for scores, classifications, reasons, tracking and timestamps. Temporary uploads are removed when the decoder closes.
4. **Live monitoring** uses the webcam on the server computer. Start and stop the camera explicitly. Camera index 0 is the default. Switching pages or changing settings ends the session. Test sound before presenting. Browser autoplay policies may affect alerts.
5. **Model performance** contains per-task metrics, ROC curves, training history, confusion matrices, RGB transfer results and Grad-CAM. **Datasets** contains example crops, class counts, original splits and a local rescan. **About project** explains the pipeline and provides an editable team table for the current session.

The first inference can take a little longer while TensorFlow loads the models. The dashboard uses a locally hosted Manrope font (license in `static/LICENSE`) and an illustrative generated road photo. Neither asset enters the prediction pipeline.

## Verified local evaluation

The archived numbers below were reproduced from the current trained weights and local datasets with a classification threshold of 0.50.

| Classifier | Images | Correct | Accuracy |
|---|---|---:|---:|
| MobileNetV2 | MRL infrared eyes | 5,730 / 6,000 | 95.50% |
| Custom CNN | MRL infrared eyes | 5,162 / 6,000 | 86.03% |
| MobileNetV2 | Yawn-Eye RGB eyes | 1,165 / 1,452 | 80.23% |
| Custom CNN | Yawn-Eye RGB eyes | 1,054 / 1,452 | 72.59% |
| Yawn CNN (MobileNetV2) | Yawn-Eye faces | 194 / 215 | 90.23% |

These are image classification results. End-to-end alert precision, missed events and false alarms per hour would require separately annotated videos. The RGB transfer test is particularly relevant to webcam use. Precision, recall and F1 use Open as the positive eye class and Yawn as the positive face class.

- **MRL Eye** (`akashshingha850/mrl-eye-dataset`) has 84,898 eye crops from 37 people. All 37 were shared across the original training and test folders. GroupShuffleSplit with seed 42 partitions them into 25 training, 6 validation and 6 test subjects. The corresponding pools contain 55,330, 6,668 and 22,900 files. The saved runs used 18,000 training and 6,000 test images per eye classifier. Preserve the original order and files to reproduce capped sampling. Missing subject prefixes cause training to stop to avoid an unverified split.
- **Yawn-Eye** (`serenaraju/yawn-eye-dataset-new`) has 2,900 RGB images. Its original test folder supplies 215 yawn classification examples. Identities may overlap across folders. The other 1,452 RGB eye crops form the separate transfer test. The full Yawn-Eye count includes both tasks.

## Pipeline and limitations

- `src/face_detection.py` and `src/eye_detection.py` locate one face with MediaPipe FaceLandmarker. OpenCV Haar cascades are a less precise fallback without landmark ratios.
- `src/data_preprocessing.py` converts the eye crops to luminance, applies CLAHE, stacks three channels and scales pixels to [0, 1]. Each eye model takes 96 Ã— 96 inputs and returns P(Open). The mean of 1 âˆ’ P(Open) estimates closure. The yawn model takes a padded 128 Ã— 128 RGB face.
- `src/drowsiness_detection.py` applies the default 0.50 closure and 0.55 yawn thresholds with an optional eye and mouth aspect ratio guard. Raw probabilities and final classifications can differ.
- `src/temporal_analysis.py` tracks elapsed time. Closures of 0.05â€“0.45 seconds count as blinks on reopening. Eye closure triggers Warning at 0.9 seconds and Drowsy at 1.8 seconds. The corresponding yawn limits are 1.2 and 2.6 seconds. Time-weighted PERCLOS uses a rolling 15-second window, begins contributing after five observed seconds and uses thresholds of 30% and 50%. Missing face or eye measurements produce UNKNOWN and reset ongoing episodes and windows. Session counts remain.
- Risk is a separate heuristic capped at 100, combining up to 60 points for continuous closure, 25 for PERCLOS and 30 for yawning. Alerts use the rules above directly. `src/alert_system.py` implements a five-second default cooldown for drowsy alerts.
- `src/video_analysis.py` handles decoding, sample playback and reports. `app.py` hosts the six pages. `notebooks/driveaware_exploration.ipynb` covers dataset exploration.

## Runtime and datasets

On macOS or Linux use `python3.11 -m venv .venv` and `.venv/bin/python`. The server binds to loopback. The tested Windows environment used Python 3.11, TensorFlow 2.19.1, Keras 3.16.0, MediaPipe 1.5.0, OpenCV 5.1.0.95, NumPy 2.0.2 and Streamlit 1.69.0. If you use uv, install with `uv pip install -r requirements.txt`.

Keep the three `.keras` files and `models/face_landmarker.task` together. If the task bundle is missing, restore the [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) asset with `python -c "from src.face_detection import ensure_face_landmarker_model; print(ensure_face_landmarker_model())"`.

For training, rescanning and verification, extract [MRL Eye](https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset) into `datasets/mrl_eye/` and [Yawn-Eye](https://www.kaggle.com/datasets/serenaraju/yawn-eye-dataset-new) into `datasets/yawn_eye/`. Raw datasets are excluded from Git. The sample demo uses `dataset_new/test/no_yawn/1007.jpg` and `dataset_new/test/yawn/105.jpg` under Yawn-Eye. Uploads and camera mode work without the datasets.

## Checks and training

Use the environment's Python for these commands. On Windows, replace `python` below with `.\.venv\Scripts\python.exe` when the environment is not activated. The tests and model inspection work without raw datasets. Only the last command needs both full datasets. None of these commands overwrites trained files.

```bash
python -m unittest discover -s tests -v
python -m scripts.inspect_models
python -m scripts.inspect_models mobile --layers
python -m scripts.verify_models
```

The following commands regenerate outputs. Back up existing models and plots before training. Training uses a custom convolutional network and ImageNet transfer learning with fine-tuning. Optional EfficientNetB0 is available through `--model efficientnetb0`. The original alert WAV is included and can be regenerated with `python scripts/generate_assets.py`.

```bash
python -m src.train --inspect-only
python -m src.train --model all --max-train-samples 18000 --max-eval-samples 6000 --epochs-custom 8 --epochs-mobilenet 5 --finetune-epochs 4 --epochs-yawn 14
```

Retraining can yield different results. Inspect `models/evaluation_results.json`, `models/histories/` and `models/plots/` after a run.
