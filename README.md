<div align="center">

# AlertVision: Violence Detection System

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://python.org/) [![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/) [![Dataset](https://img.shields.io/badge/Dataset-Real_Life_Violence_Situations-green)](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) [![Model](https://img.shields.io/badge/%F0%9F%A4%97_Model-alertvision--bilstm-yellow)](https://huggingface.co/dhruvsharma29/alertvision-bilstm) [![License](https://img.shields.io/badge/License-Educational-blue)](#license)

**A real-time violence detection system powered by deep learning.** <br> AlertVision analyzes video feeds to detect violent activity using a **ResNet50 + BiLSTM** pipeline and sends automated email alerts when incidents are detected.

### 🚀 [Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/dhruvsharma29/AlertVision)

</div>

---

<!-- ## Demo <div align="center"> <img src="demo.gif" alt="AlertVision Demo" width="800"/> </div> --- Uncomment this section once demo.gif is added to the repo root. -->

## Features

|Feature|Description|
|:--|:--|
|**Video File Analysis**|Upload video files (MP4, AVI, MOV, MKV) for offline violence detection|
|**Live Webcam Monitoring**|Real-time detection through live webcam feeds (local deployment only)|
|**Email Alerts**|Automated notifications with incident snapshots (local deployment only)|
|**Configurable Sensitivity**|Adjustable detection threshold via a built-in UI slider (0.1 – 0.9)|
|**Timestamped Snapshots**|Captured frames from detected incidents with burned-in timestamps|

> [!NOTE]
> Live webcam monitoring and email alerts are only available when running locally — Hugging Face Spaces blocks camera access and outbound SMTP ports.

---

## How It Works

```mermaid
graph TD
    A["Video Input"] -->|Read Frames| B("Frame Sampling<br/>Extract every 10th frame")
    B --> C{"ResNet50<br/>Feature Extraction"}
    C -->|2048-dim vectors| D("Sliding Window<br/>16-frame sequences")
    D --> E{"BiLSTM Classifier"}
    E -->|Probability Score| F["Results & Alerts"]
```

1. **Frame Sampling** — Reads every 10th frame from the input video to optimize processing speed.
2. **Feature Extraction** — Each frame is resized to 224×224 and passed through a pre-trained **ResNet50** (ImageNet, `pooling="avg"`), producing a compressed 2048-dimensional feature vector.
3. **Sequence Classification** — A sliding window of 16 consecutive feature vectors is fed to the trained **bidirectional LSTM (BiLSTM) classifier**, which analyzes the temporal motion and outputs a violence probability.
4. **Alerting** — If the probability exceeds the configured threshold, the system flags the sequence, captures incident snapshots, overlays timestamps, and optionally dispatches an email alert.

---

## Dataset: Real Life Violence Situations

The model was trained on the [Real Life Violence Situations Dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) (Kaggle).

- **Dataset size:** 2,000 clips (1,000 violent, 1,000 non-violent)
- **Used for training:** 1,760 clips (760 violent, 1,000 non-violent)
- **Source:** YouTube videos: real street fights, and everyday non-violent actions (sports, eating, walking, …)
- **License:** "Data files © Original Authors", which is not an open license

Dataset citation: M. Soliman, M. Kamal, M. Nashed, Y. Mostafa, B. Chawky, D. Khattab, "Violence Recognition from Videos using Deep Learning Techniques", Proc. ICICIS'19, Cairo, pp. 79–84, 2019.

> [!NOTE] The complete training pipeline is available in the [`VDS.ipynb`](VDS.ipynb) notebook, originally trained on Google Colab.

---

## Results

From the original training run (the notebook in this repo has its outputs cleared). Held-out test split, 264 clips, threshold 0.5:

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.977 | 0.958 | 0.991 | 0.974 |

Confusion matrix (rows = true, cols = predicted): non-violent 145 / 5, violent 1 / 113.

The split is a stratified random 70/15/15 split per clip (`random_state=42`). The clips were cut from YouTube videos, so near-duplicates from the same upload may appear in both train and test. A split grouped by source video would be a stricter test. There is also no evaluation on other footage (e.g. CCTV), so expect lower accuracy there. Full details: [model card on Hugging Face](https://huggingface.co/dhruvsharma29/alertvision-bilstm).

Re-running the notebook writes `evaluation/latest.json` (sample count, metrics, confusion matrix, threshold, split seed and checkpoint SHA-256).

The export utility can be tested without TensorFlow using `python -m unittest discover -s tests`.

## Getting Started

### Prerequisites

- Python 3.9+
- Git

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/Dhruv-Sharma29/AlertVision-Violence-Detection-System.git
cd AlertVision-Violence-Detection-System
```

**2. Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Download model weights** from [Hugging Face](https://huggingface.co/dhruvsharma29/alertvision-bilstm) into `models/`.

```bash
hf download dhruvsharma29/alertvision-bilstm best_lstm.keras --local-dir models
```

### Configure Email Alerts (Optional)

To enable email notifications, create a `secrets.toml` file from the template:

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Edit `.streamlit/secrets.toml` with your credentials:

```toml
[email_credentials]
    SENDER_EMAIL = "your-email@gmail.com"
    SENDER_PASSWORD = "your-gmail-app-password"
```

> [!IMPORTANT] You must use a **[Gmail App Password](https://support.google.com/accounts/answer/185833)**, not your standard Gmail password, to allow the application to send emails.

### Run the Application

```bash
streamlit run app.py
```

The application will launch automatically in your browser at `http://localhost:8501`.

---

## Project Structure

```text
AlertVision/
├── app.py                          # Main Streamlit application
├── VDS.ipynb                       # Training notebook (Google Colab)
├── requirements.txt                # Python pip dependencies
├── environment.yml                 # Conda environment definition
├── models/                         # Trained model weights (not in repo)
│   └── best_lstm.keras
├── .streamlit/
│   ├── config.toml                 # Streamlit UI theme configuration
│   └── secrets.toml.example        # Email credential template
├── .gitignore                      # Ignored files (models, datasets, etc.)
└── README.md                       # Project documentation
```

---

## Tech Stack

|Component|Technology|
|:--|:--|
|**Frontend UI**|[Streamlit](https://streamlit.io/)|
|**Feature Extraction**|ResNet50 (TensorFlow / Keras)|
|**Temporal Classifier**|BiLSTM (TensorFlow / Keras)|
|**Image Processing**|OpenCV, Pillow|
|**Training Environment**|Google Colab|

---

## Team

<div align="center">

| <a href="https://github.com/Dhruv-Sharma29"><img src="https://github.com/Dhruv-Sharma29.png" width="100px;" alt=""/><br /><sub><b>Dhruv Sharma</b></sub></a><br /> | <a href="https://github.com/Shivanshu890"><img src="https://github.com/Shivanshu890.png" width="100px;" alt=""/><br /><sub><b>Shivanshu Bhandari</b></sub></a><br /> | <a href="https://github.com/kartikeykashyap2006"><img src="https://github.com/kartikeykashyap2006.png" width="100px;" alt=""/><br /><sub><b>Kartikey Kashyap</b></sub></a><br /> | <a href="https://github.com/aadiitya26"><img src="https://github.com/aadiitya26.png" width="100px;" alt=""/><br /><sub><b>Aditya Yadav</b></sub></a><br /> |
| :-: | :-: | :-: | :-: |

</div>

---

## License

This project is for educational and research purposes. The training videos are not openly licensed, so the model weights are for non-commercial research and education only.
