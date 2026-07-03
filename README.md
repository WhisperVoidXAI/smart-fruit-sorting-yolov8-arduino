# Intelligent Fruit Quality Sorting System

Real-time computer vision system that automates fruit quality inspection and sorting on a production line — detecting, classifying, and physically routing each fruit without human intervention.

## Overview

Manual fruit sorting is slow, inconsistent, and expensive at scale. This system replaces manual visual inspection with an end-to-end pipeline: a live camera feed is analyzed by a trained YOLOv8m model, which classifies each fruit's quality in real time and sends the decision directly to Arduino-controlled servo motors that physically route the fruit to the correct output bin — all synchronized with the speed of the conveyor belt.

A companion management/analytics application gives production supervisors live visibility into quality rates, defect rates, and throughput, turning raw sorting output into data that supports operational decisions.

## Repository Contents

This repository showcases the project's results and design rather than hosting the full training/inference codebase:

- 📊 **Trained model weights** (YOLOv8m, `.pt`) — see [Releases](../../releases) for download (hosted there due to file size)
- 🖼️ **Sample dataset images** illustrating the three quality classes
- 🎥 **Demo videos** of the system running on the physical sorting line — see [Releases](../../releases) or [YouTube link]
- 📑 **Full project presentation** (PDF/slides) covering design, training methodology, and results in detail

The source code (Python training/inference pipeline, Arduino firmware, management app) is not published in this repository. Feel free to reach out if you'd like to discuss the implementation in more depth.

## Repository Contents

This repository showcases the project's results and design rather than hosting the full training/inference codebase:

- 📊 **Trained model weights** (YOLOv8m, `.pt`) — see [Releases](../../releases) for download (hosted there due to file size)
- 🖼️ **Sample dataset images** illustrating the three quality classes
- 📈 **YOLO training/validation result images** (confusion matrix, metric curves, prediction samples on test images)
- 📱 **Management & analytics app (APK)** — Android build of the companion monitoring application, available in [Releases](../../releases)
- 🎥 **Demo videos** of the system running on the physical sorting line — see [Releases](../../releases) or [YouTube link]
- 📑 **Full project presentation** (PDF/slides) covering design, training methodology, and results in detail

The source code (Python training/inference pipeline, Arduino firmware, management app source) is not published in this repository. Feel free to reach out if you'd like to discuss the implementation in more depth.

## System Architecture

The system is built from four integrated modules:

1. **Computer Vision Module** — camera + trained YOLOv8m model responsible for capturing frames, processing them, and extracting the features needed to classify fruit quality.
2. **Control Unit (Arduino)** — receives classification results from the AI model and converts them into real-time control signals for the actuators.
3. **Mechanical System** — conveyor belt, servo motors, and pusher arms that physically route each fruit to the correct bin based on the system's decision.
4. **Management & Analytics Application** — collects operational data (quality ratios, sorted fruit counts, defect rates) and displays it as reports and statistics for decision support.

```
Camera (live feed) → YOLOv8m inference → Classification decision
        → Serial → Arduino Uno (x2, I2C-linked) → Servo control
        → Fruit routed to correct bin
        → Data logged → Management dashboard
```

## Computer Vision & Model

- **Model:** YOLOv8m (medium variant), chosen for its balance between real-time inference speed and accuracy on small/medium object features (e.g. surface defects).
- **Classes:** 3 — Grade A (excellent), Grade B (acceptable), Rotten.
- **Dataset:** ~70,000 real fruit images, manually labeled across all three classes, sourced from a mix of existing datasets and manually captured images under varied lighting and camera angles to improve generalization.
- **Preprocessing:** all images resized/standardized to 350×350px; split 70% train / 20% validation / 10% test to guard against overfitting.

### Training configuration (key parameters)

```python
from ultralytics import YOLO

model = YOLO("yolov8m.pt")

model.train(
    data="data.yaml",
    epochs=60,
    imgsz=350,
    batch=8,
    device="0",
    optimizer="AdamW",
    lr0=0.0005,
    lrf=0.01,
    weight_decay=0.0003,
    warmup_epochs=3,
    patience=20,          # early stopping if no improvement for 20 epochs
    hsv_h=0.02, hsv_s=0.8, hsv_v=0.6,   # color/lighting augmentation
    degrees=10, translate=0.2, scale=0.6, shear=5, perspective=0.001,
    flipud=0.3, fliplr=0.5,
    mosaic=1.0, mixup=0.2,              # combined-image augmentation
    workers=4,
    pretrained=True,
    save_period=1,
)

metrics = model.val()
print(f"mAP50    : {metrics.box.map50:.4f}")
print(f"mAP50-95 : {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall   : {metrics.box.mr:.4f}")
```

Extensive augmentation (hue/saturation/value shifts, rotation, translation, scaling, shear, perspective, flips, mosaic, mixup) was used to help the model generalize across the range of lighting and camera conditions expected on a real production line. A confusion matrix is saved automatically after validation to analyze inter-class errors.

## Hardware Integration

- **Communication:** the AI model (Python) sends classification results as simple integer commands (1 = Grade A, 2 = Grade B, 3 = Rotten) to the Arduino over Serial. The two Arduino Uno boards coordinate with each other via I2C to drive the mechanical arms accurately.
- **Real-time constraint:** inference time per frame and conveyor belt speed are tuned together so that each fruit is classified and routed before the next one arrives, with no backlog or missed items.
- **Components:** camera, 2× Arduino Uno, servo motors, DC motor, cooling fans, LCD display, heat indicator, and supporting electronics.

## Management & Analytics Application

A lightweight dashboard for production management and quality supervisors, showing:
- Number of fruits classified
- Quality distribution (Grade A / Grade B / Rotten)
- Defect/rot rate
- Throughput over time

Designed for clarity over complexity — the goal is fast, non-technical access to production insights that support supplier quality evaluation and process improvement decisions.

## Key Engineering Challenges

- **Lighting sensitivity:** inconsistent lighting/shadows directly affected classification accuracy — addressed with stable, uniform lighting setup.
- **Belt speed vs. inference time:** the conveyor speed had to stay synchronized with model inference time to avoid missed or double-processed fruit.
- **Borderline classification:** distinguishing mid-quality fruit from early-stage rot required careful data curation and augmentation.
- **Software/hardware synchronization:** ensuring the model's decision timing matched the physical arrival of each fruit at the sorting arm.

## Economic Rationale

Compared to manual sorting, the automated system trades a higher upfront cost for materially lower long-term operating cost: faster throughput, consistently high accuracy (vs. variable human performance), reduced agricultural waste from misclassification, reduced labor dependency, and continuous operation unaffected by fatigue — improving both product quality consistency and competitiveness.

## Tech Stack

`Python` · `Ultralytics YOLOv8` · `OpenCV` · `Arduino (C++)` · `Serial / I2C` · Management/analytics application

## Future Development

- Extend to additional fruit types via retraining on new datasets
- Add weight/size sensors for more precise quality scoring
- Replace Arduino with an industrial PLC for large-scale deployment
- Cloud connectivity for remote monitoring and analytics

## Contact

Interested in an automated sorting or visual inspection system for your product line? Reach out via [LinkedIn](www.linkedin.com/in/ibrahim-ai-eng)

---
*Developed as part of an applied engineering project at Zarqa Technical College.*