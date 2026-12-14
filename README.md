<div align="center">

# AlertVision: Violence Detection System

[![CI](https://github.com/Dhruv-Sharma29/AlertVision-Violence-Detection-System/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhruv-Sharma29/AlertVision-Violence-Detection-System/actions/workflows/ci.yml)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97_Space-Live_demo-blue)](https://huggingface.co/spaces/dhruvsharma29/AlertVision)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97_Model-alertvision--bilstm-yellow)](https://huggingface.co/dhruvsharma29/alertvision-bilstm)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-green)](LICENSE)

**Detects violence in video with a ResNet50 + BiLSTM pipeline, with a Streamlit UI, incident snapshots and email alerts.**

### 🚀 [Try the live demo](https://huggingface.co/spaces/dhruvsharma29/AlertVision)

</div>

---

## Results

Held-out test split of the [Real Life Violence Situations](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) dataset, 264 clips, threshold 0.5:

| Accuracy | Precision | Recall | F1 |
|:-:|:-:|:-:|:-:|
| **0.977** | 0.958 | 0.991 | 0.974 |

|  | Predicted non-violent | Predicted violent |
|:--|:-:|:-:|
| **Non-violent** (150) | 145 | 5 |
| **Violent** (114) | 1 | 113 |

**Read these numbers with care:**

- The test set is small: one or two clips move accuracy by about half a point.
- The split is random per clip. The clips were cut from YouTube videos, so near-duplicates from the same upload may land in both train and test.
- There is no test on other footage (e.g. fixed CCTV, night-time, crowds). Expect lower accuracy there.

These numbers come from the original training run. The notebook in this repo has its outputs cleared, and re-running it writes them to `evaluation/latest.json`. Full details: [model card](https://huggingface.co/dhruvsharma29/alertvision-bilstm).

---

## Architecture

### The pipeline

```text
 TRAINING  (VDS.ipynb, run once)                              INFERENCE  (app.py, every video)

 dataset/{violence,non_violence}/*.mp4                        uploaded file (tempfile)    webcam (local only)
   1,760 clips (760 V_*, 1,000 NV_*)                                │                           │
        │                                                           ▼ every 10th frame          ▼ every frame
        ▼  §4: every 10th frame → RGB → 224×224 JPG                 └─────────────┬─────────────┘
 processed_frames/<class>/<clip>/frame_*.jpg                                      ▼ 224×224
        │                                                     ResNet50 (same weights, loaded once per
        ▼  §5: ResNet50 (ImageNet, avg pool, frozen)          server by @st.cache_resource)
 extracted_features/<class>/<clip>.npy   (T × 2048)                               │
        │                                                                         ▼
        ▼  §6: pad / uniformly sample to 16 × 2048            last 16 feature vectors (sliding window)
   stratified 70 / 15 / 15 split (random_state=42)                                │
        │                                                                         │
        ▼  BiLSTM training, early stopping on val loss                            ▼
 models/best_lstm.keras ──► Hugging Face model repo ───────►  BiLSTM → P(violence) per window
        │                   dhruvsharma29/alertvision-bilstm                      │
        ▼  evaluation.py                                                          ▼ P > threshold (slider, default 0.5)
 evaluation/latest.json                                       "Violent" + middle frame kept as snapshot
   metrics + confusion matrix + split seed                                        │
   + checkpoint SHA-256                                                           ▼
                                                              timestamped snapshots (add_timestamp)
                                                              email (local only): once per video,
                                                              or ≥ 30 s apart on webcam
```

### Three design rules

**Rule 1: freeze the backbone, train only a small head.** ResNet50 stays at its ImageNet weights,
and only the BiLSTM (about 2.2M parameters) is trained. With 1,760 clips, fine-tuning the 24M-parameter
ResNet50 would overfit, and features computed once can be reused for every training run. The cost: the
features only describe what ImageNet taught ResNet50 to see, so the model cannot learn new visual
cues, only how existing ones change over 16 frames.

**Rule 2: a reported number must point to the checkpoint that produced it.** `evaluation.py`
refuses to write results without the model file and records its SHA-256, the split seed and the
threshold in `evaluation/latest.json`. It needs no TensorFlow, so CI tests it on every push
(`tests/test_evaluation.py`).

**Rule 3: features that need the local machine are optional.** Webcam capture and SMTP are
blocked on Hugging Face Spaces, so the upload path depends on neither. Email credentials are read
only from the git-ignored `.streamlit/secrets.toml`; without that file the app still runs, and only
alerts are unavailable.

### Components

| Component | Responsibility | Where | Notes |
|:--|:--|:--|:--|
| Frame extraction | Every 10th frame, RGB, resized to 224×224, saved as JPG | `VDS.ipynb` §4 | Produces `processed_frames/` (git-ignored) |
| Feature extraction | ResNet50 (ImageNet, `include_top=False`, `pooling="avg"`) → 2048-d per frame | `VDS.ipynb` §5 | Frozen; one `.npy` per clip |
| Sequence classifier | `Masking` → `Bidirectional(LSTM(128))` → `Dropout(0.5)` → `Dense(64, relu)` → `Dropout(0.3)` → `Dense(1, sigmoid)` | `VDS.ipynb` §6 | Adam 1e-3, batch 32, ≤ 25 epochs, early stopping (patience 5) |
| Metric export | Accuracy, precision, recall, F1, confusion matrix, bound to the checkpoint hash | `evaluation.py` | Tested in CI without TensorFlow |
| Model hosting | Public weights and model card | [Hugging Face](https://huggingface.co/dhruvsharma29/alertvision-bilstm) | `best_lstm.keras`, 27 MB |
| Model loading | Load the BiLSTM (`.h5` first, then `.keras`) and ResNet50 once per server | `app.py` `load_lstm_model`, `load_feature_extractor` | `@st.cache_resource` |
| Video analysis | Sliding window over an uploaded file; any window above threshold marks the video violent | `app.py` `run_violence_detection` | Keeps up to 3 snapshots (first, middle, last) |
| Live monitoring | The same window over webcam frames, with a per-frame overlay | `app.py` (webcam tab) | Local only; reads every frame; emails in a background thread, at most once per 30 s |
| Alerts | Timestamp snapshots, email them through Gmail SMTP (SSL) | `app.py` `add_timestamp`, `send_alert_email`, `load_secrets` | Local only; credentials from `secrets.toml` |

### Data flow for one uploaded video

```mermaid
sequenceDiagram
    participant U as User
    participant A as Streamlit app
    participant R as ResNet50 (cached)
    participant L as BiLSTM (cached)
    U->>A: upload video
    A->>A: save to a temp file
    U->>A: Analyze Video
    loop every 10th frame
        A->>R: 224×224 frame
        R-->>A: 2048-d feature
        A->>A: push into 16-slot window
        opt window full
            A->>L: 16 × 2048 window
            L-->>A: P(violence)
            A->>A: above threshold? keep middle frame
        end
    end
    A-->>U: Violent / Non-Violent, confidence, timestamped snapshots
```

### Where the app differs from training

The test results above measure the notebook pipeline. Two differences in how the app fed the model
are now fixed. On 60 dataset clips (30 per class), app.py's own `run_violence_detection` went from
40/60 correct (it missed 20 of 30 violent clips) to 59/60, matching the notebook pipeline on the same
clips. The clips were drawn from the whole dataset, so this is a check that the app and the notebook
agree, not a new accuracy figure. Every difference, fixed or not:

| | Training (`VDS.ipynb`) | App (`app.py`) | Effect |
|:--|:--|:--|:--|
| Short videos (fewer than 16 sampled frames, about 5 s at 30 fps) | Zero-padded to 16 and scored | **Fixed:** scored once, zero-padded. Before, the window never filled and the app answered "Non-Violent" without running the model | Most clips in the dataset are this short |
| Colour order into ResNet50 | Frames converted BGR → RGB before `preprocess_input` | **Fixed:** RGB. Before, raw OpenCV BGR frames were passed | Alone, BGR cost 3 of 60 clips |
| Which 16 frames | 16 spread evenly across the whole clip (or zero-padded) | Upload: 16 consecutive sampled frames (about 5 s at 30 fps). Webcam: 16 consecutive raw frames (about 0.5 s) | Upload is close for short clips; the webcam window covers about a tenth of the time the model was trained on |
| Clip decision | One prediction per clip | "Violent" if **any** window crosses the threshold | More false alarms on long videos than the test set suggests |
| Frame encoding | Frames saved as JPG and re-read | Frames used directly | Small |

---

## Features

| Feature | Description |
|:--|:--|
| **Video file analysis** | Upload MP4, AVI, MOV or MKV files for offline detection |
| **Live webcam monitoring** | Real-time detection from a webcam (local only) |
| **Email alerts** | Notifications with incident snapshots (local only) |
| **Adjustable sensitivity** | Threshold slider from 0.1 to 0.9 |
| **Timestamped snapshots** | Frames from detected incidents with burned-in timestamps |

> [!NOTE]
> Hugging Face Spaces blocks camera access and outbound SMTP, so webcam monitoring and email alerts only work when you run the app locally.

---

## Quick start

Requires Python 3.9+.

```bash
git clone https://github.com/Dhruv-Sharma29/AlertVision-Violence-Detection-System.git
cd AlertVision-Violence-Detection-System

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Model weights (27 MB) from Hugging Face
pip install -U huggingface_hub
hf download dhruvsharma29/alertvision-bilstm best_lstm.keras --local-dir models

streamlit run app.py              # opens http://localhost:8501
```

### Email alerts (optional)

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Then fill in `.streamlit/secrets.toml`:

```toml
[email_credentials]
    SENDER_EMAIL = "your-email@gmail.com"
    SENDER_PASSWORD = "your-gmail-app-password"
```

> [!IMPORTANT]
> Use a [Gmail App Password](https://support.google.com/accounts/answer/185833), not your normal Gmail password. `secrets.toml` is git-ignored; never commit it.

---

## Training and evaluation

The full pipeline is in [`VDS.ipynb`](VDS.ipynb) (§ numbers above refer to its section headings): frame extraction → ResNet50 features → BiLSTM training → evaluation → batch classification of your own videos.

1. Download the [Real Life Violence Situations dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) and place the clips in `dataset/violence/` and `dataset/non_violence/`.
2. Set `base_path` / `BASE` in the notebook to the repository folder and run all cells.
3. The training cell saves `models/best_lstm.keras` and writes `evaluation/latest.json`: sample count, metrics, confusion matrix, threshold, split seed and the checkpoint's SHA-256.

The metric export ([`evaluation.py`](evaluation.py)) is tested without TensorFlow, and CI runs the same command:

```bash
python -m unittest discover -s tests
```

---

## Dataset

[Real Life Violence Situations Dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) (Kaggle): 1,000 violent clips (real street fights) and 1,000 non-violent clips (sports, eating, walking, …), collected from YouTube. Training used **760 violent and 1,000 non-violent clips**.

The dataset is published as "Data files © Original Authors", which is not an open license. Its authors ask for this citation:

> M. Soliman, M. Kamal, M. Nashed, Y. Mostafa, B. Chawky, D. Khattab, "Violence Recognition from Videos using Deep Learning Techniques", Proc. 9th International Conference on Intelligent Computing and Information Systems (ICICIS'19), Cairo, pp. 79–84, 2019.

---

## Responsible use

- Built for **education and research**. It is not a production surveillance system.
- **Every alert needs human review.** Never use the output alone to act against a person.
- Expect false alarms on contact sports, dancing, hugging and fast camera motion, and test on your own footage before relying on it.

---

## Project structure

```text
AlertVision-Violence-Detection-System/
├── app.py                        # Streamlit app: upload, webcam, snapshots, email alerts
├── VDS.ipynb                     # Training and evaluation notebook
├── evaluation.py                 # Writes evaluation/latest.json (no TensorFlow needed)
├── tests/
│   └── test_evaluation.py        # Tests for the metric export
├── requirements.txt              # pip dependencies
├── environment.yml               # Conda environment
├── .streamlit/
│   ├── config.toml               # UI theme
│   └── secrets.toml.example      # Email credential template
├── .github/workflows/ci.yml      # Runs the tests on every push
├── models/                       # Weights from Hugging Face (git-ignored)
└── LICENSE                       # MIT (code)
```

---

## Tech stack

| Component | Technology |
|:--|:--|
| **UI** | [Streamlit](https://streamlit.io/) |
| **Feature extraction** | ResNet50 (TensorFlow / Keras) |
| **Temporal classifier** | BiLSTM (TensorFlow / Keras) |
| **Video and images** | OpenCV, Pillow |
| **Training** | Google Colab, Jupyter |
| **Hosting** | Hugging Face Spaces (Docker) |

---

## Team

<div align="center">

| <a href="https://github.com/Dhruv-Sharma29"><img src="https://github.com/Dhruv-Sharma29.png" width="100px;" alt=""/><br /><sub><b>Dhruv Sharma</b></sub></a><br /> | <a href="https://github.com/Shivanshu890"><img src="https://github.com/Shivanshu890.png" width="100px;" alt=""/><br /><sub><b>Shivanshu Bhandari</b></sub></a><br /> | <a href="https://github.com/kartikeykashyap2006"><img src="https://github.com/kartikeykashyap2006.png" width="100px;" alt=""/><br /><sub><b>Kartikey Kashyap</b></sub></a><br /> | <a href="https://github.com/aadiitya26"><img src="https://github.com/aadiitya26.png" width="100px;" alt=""/><br /><sub><b>Aditya Yadav</b></sub></a><br /> |
| :-: | :-: | :-: | :-: |

</div>

---

## License

- **Code:** [MIT](LICENSE).
- **Model weights:** non-commercial research and education only, because the training videos are not openly licensed.
