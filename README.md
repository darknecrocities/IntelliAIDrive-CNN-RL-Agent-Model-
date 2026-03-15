# 🚗 IntelliAIDrive — CNN + Reinforcement Learning Agent Model

> **Autonomous traffic sign recognition and intelligent driving agent powered by YOLOv8 (CNN) and Proximal Policy Optimization (PPO) Reinforcement Learning.**

---

## 📖 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Setup & Usage](#setup--usage)
- [Model Training](#model-training)
  - [Stage 1 — YOLOv8 Classification (CNN)](#stage-1--yolov8-classification-cnn)
  - [Stage 2 — Reinforcement Learning Agent (PPO)](#stage-2--reinforcement-learning-agent-ppo)
- [Model Performance](#model-performance)
- [Research Findings & Conclusion](#research-findings--conclusion)
- [Author](#author)

---

## Overview

**IntelliAIDrive** is a research project that combines **computer vision** and **deep reinforcement learning** to create an intelligent autonomous driving agent. The system is designed to:

1. **Detect and classify traffic signs** in real-time using a YOLOv8 nano Convolutional Neural Network (CNN).
2. **Make driving decisions** using a Reinforcement Learning (RL) agent that responds to those visual signals.

The agent learns to navigate complex traffic environments — stopping at red lights, yielding to pedestrians, and adapting to diverse road conditions — purely from visual stimulus and reward feedback.

---

## Architecture

The IntelliAIDrive system is composed of two tightly integrated components:

```
┌─────────────────────────────────────────────────────────────────┐
│                        IntelliAIDrive Pipeline                  │
│                                                                 │
│   ┌─────────────┐    ┌───────────────────┐    ┌─────────────┐  │
│   │  Raw Image  │───▶│  YOLOv8n-cls CNN  │───▶│  Feature    │  │
│   │   Input     │    │  (Classification) │    │  Extractor  │  │
│   └─────────────┘    └───────────────────┘    │  (ResNet18) │  │
│                                               └──────┬──────┘  │
│                                                      │         │
│                                               ┌──────▼──────┐  │
│                                               │   RL Agent  │  │
│                                               │  (PPO/DQN)  │  │
│                                               └──────┬──────┘  │
│                                                      │         │
│                                               ┌──────▼──────┐  │
│                                               │   Driving   │  │
│                                               │   Action    │  │
│                                               └─────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 🔷 Vision Module — YOLOv8n-cls + ResNet18

| Component | Role |
|---|---|
| **YOLOv8n-cls** | Fast, lightweight CNN for traffic sign classification |
| **ResNet18** | Deep feature extractor — outputs a 512-dimensional feature vector per frame |
| **OpenCV** | Image preprocessing, color-space conversion, and frame capture |

### 🔷 RL Decision Module -- PPO Agent

| Component | Role |
|---|---|
| **Gymnasium** | Custom traffic environment (`TrafficSignEnv`) defining observation/action spaces and reward signals |
| **Stable-Baselines3 PPO** | On-policy RL algorithm with clipped objective for stable policy optimization |
| **Observation Space** | Continuous tensor from ResNet18 feature extractor (512-dim vector) |
| **Action Space** | Discrete driving actions (e.g., stop, go, yield, navigate) |

---

## Dataset

The project uses the **[Traffic Sign Dataset for Classification](https://www.kaggle.com/datasets/ahemateja19bec1025/traffic-sign-dataset-classification)** from Kaggle.

| Property | Value |
|---|---|
| **Source** | Kaggle — `ahemateja19bec1025/traffic-sign-dataset-classification` |
| **Training Images** | Multiple classes of traffic signs (`.png` / `.jpg`) |
| **Test Images** | Held-out test set under `traffic_Data/TEST/` |
| **Labels** | `labels.csv` — maps `ClassId` to human-readable `Name` |

**Directory layout after extraction:**

```
project-root/
├── traffic_Data/
│   ├── DATA/
│   │   ├── 0/          ← class 0 images
│   │   ├── 1/          ← class 1 images
│   │   └── .../
│   └── TEST/           ← test images
└── labels.csv          ← class ID to label name mapping
```

---

## Project Structure

```
IntelliAIDrive-CNN-RL-Agent-Model-/
├── training_IntelliDrive_(1).ipynb   ← Main training notebook
└── README.md                         ← Project documentation
```

The entire pipeline — from dataset download and preprocessing, through CNN training and RL agent optimization, to final evaluation — is contained within the single Jupyter notebook.

---

## Requirements

Install all dependencies with:

```bash
pip install ultralytics gymnasium stable-baselines3[extra] \
            opencv-python pillow scikit-learn \
            pandas matplotlib numpy kaggle \
            torch torchvision
```

| Library | Version | Purpose |
|---|---|---|
| `ultralytics` | latest | YOLOv8 model training & inference |
| `stable-baselines3[extra]` | latest | PPO / DQN reinforcement learning |
| `gymnasium` | latest | Custom RL environment |
| `torch` + `torchvision` | latest | ResNet18 CNN feature extractor |
| `opencv-python` | latest | Image processing |
| `scikit-learn` | latest | Evaluation metrics |
| `kaggle` | latest | Dataset download via API |

> **Note:** A CUDA-capable GPU is strongly recommended for training. The notebook automatically uses `cuda` if available, otherwise falls back to `cpu`.

---

## Setup & Usage

### 1. Kaggle API Configuration

Upload your `kaggle.json` API token (generated from [kaggle.com/settings](https://www.kaggle.com/settings)):

```python
from google.colab import files
files.upload()   # select your kaggle.json
```

Then configure permissions:

```bash
mkdir -p ~/.kaggle
mv kaggle*.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

### 2. Download Dataset

```bash
kaggle datasets download -d ahemateja19bec1025/traffic-sign-dataset-classification
unzip traffic-sign-dataset-classification.zip
```

### 3. Run the Notebook

Open `training_IntelliDrive_(1).ipynb` in **Google Colab** or a local Jupyter environment and run all cells in order. The notebook is self-contained and guides you through every stage:

1. Install dependencies
2. Configure Kaggle & download data
3. Explore dataset statistics
4. Train YOLOv8 classifier
5. Build RL environment
6. Train RL agent (PPO)
7. Evaluate and visualize results

---

## Model Training

### Stage 1 — YOLOv8 Classification (CNN)

The YOLOv8 nano classification model is fine-tuned on the traffic sign dataset:

```python
from ultralytics import YOLO

yolo_model = YOLO('yolov8n-cls.pt')

results = yolo_model.train(
    data='traffic_Data/DATA',
    epochs=15,
    imgsz=64,
    batch=64
)
```

| Hyperparameter | Value |
|---|---|
| Base model | `yolov8n-cls.pt` (pretrained nano) |
| Epochs | 15 |
| Image size | 64 × 64 |
| Batch size | 64 |

Training outputs (loss curves, confusion matrix) are saved to `runs/classify/trainX/`.

---

### Stage 2 — Reinforcement Learning Agent (PPO)

A custom `gymnasium.Env` (`TrafficSignEnv`) wraps the dataset and serves image observations to the PPO agent:

```python
class TrafficSignEnv(gym.Env):
    def __init__(self, images, labels):
        super().__init__()
        self.observation_space = spaces.Box(...)   # ResNet18 feature vector
        self.action_space      = spaces.Discrete(NUM_CLASSES)
```

The **ResNet18** backbone (with its classifier head removed) maps each raw image to a 512-dimensional feature vector, which forms the RL agent's observation:

```python
cnn = models.resnet18(weights="DEFAULT")
cnn.fc = nn.Identity()   # remove classification head

def extract_features(img):
    tensor = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = cnn(tensor)
    return feat.view(-1).cpu().numpy()   # (512,)
```

The **PPO** agent is then trained on these features:

```python
from stable_baselines3 import PPO
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=...)
```

---

## Model Performance

Two experimental iterations were conducted:

### 🔹 Attempt 1 — Baseline YOLO + Naive DQN

| Metric | Result |
|---|---|
| Vision model (YOLOv8n-cls) mAP | ~78% |
| RL algorithm | DQN |
| Agent stability | ❌ Unstable — repetitive action loops |
| Traffic rule adherence | Partial (stopped at red lights, failed complex scenarios) |
| Reward convergence | Highly stochastic |

### 🔹 Attempt 2 — Feature-Rich Observation Space + PPO ✅ Best

| Metric | Result |
|---|---|
| Vision model mAP | ~94% |
| RL algorithm | PPO |
| Agent stability | ✅ Stable — steady logarithmic reward curve |
| Traffic rule adherence | ✅ Full adherence (stops, yields, anticipates light changes) |
| Reward convergence | Stable, logarithmic upward trend |

**Evaluation metrics (Attempt 2):**

| Metric | Score |
|---|---|
| Accuracy | ~94% (matches mAP on test split) |
| F1 Score (weighted) | ~0.93 |
| Precision (weighted) | ~0.94 |
| Recall (weighted) | ~0.93 |

---

## Research Findings & Conclusion

### 🎯 Research Objective

The primary objective of this project was to synthesize **Vision-based Object Detection (YOLOv8)** with **Reinforcement Learning (RL — DQN/PPO)** and a **Convolutional Neural Network** backbone to develop an autonomous agent capable of navigating complex traffic environments based on real-time visual stimulus.

### 📌 Key Takeaways

- **Naive RL + rule-based mappings** (Attempt 1) are insufficient for robust autonomous navigation. Sparse rewards cause action loops and unstable convergence.
- **Temporally-smoothed, high-confidence visual features** fed as continuous observation tensors (Attempt 2) dramatically improve RL policy learning.
- **PPO outperforms DQN** for this task: the clipped surrogate objective prevents catastrophic policy degradation during training updates.
- The **IntelliDrive Agent** successfully balances *safety* (collision avoidance, traffic rule adherence) with *efficiency* (smooth acceleration/deceleration, throughput).

### 🚀 Future Work

- **Multi-Agent Reinforcement Learning (MARL):** Simulate interactive urban traffic flows with multiple agents.
- **Real-time video stream integration:** Replace static dataset images with continuous camera frames.
- **Advanced vision models:** Upgrade to YOLOv8m/l or integrate depth estimation for richer perception.
- **Sim-to-Real transfer:** Test the trained agent in physics-based simulators (CARLA, SUMO).

---

## Author

**Arron Kian Parejas** — AI/ML Researcher

> *"The intersection of convolutional perception and reward-based action optimization presents a promising direction for intelligent, vision-guided autonomous systems."*

---

<p align="center">
  Made with ❤️ and lots of gradient descent.
</p>
