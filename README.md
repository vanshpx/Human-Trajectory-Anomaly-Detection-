# GeoLife Trajectory Anomaly Detection using LSTM Autoencoder

## Overview

This project implements an **unsupervised trajectory anomaly detection system** using an **LSTM Autoencoder** trained on the Microsoft GeoLife GPS Trajectory Dataset. The model learns patterns of normal human movement and identifies abnormal trajectories based on reconstruction error.

Unlike supervised approaches, the model requires only normal trajectory data during training and can detect previously unseen anomalous movement patterns.

---

## Features

* GPS trajectory preprocessing
* Feature engineering from raw latitude and longitude
* Sliding window sequence generation
* LSTM Encoder–Decoder Autoencoder
* Reconstruction-error-based anomaly detection
* Dynamic anomaly threshold selection
* Trajectory visualization
* Evaluation using reconstruction error statistics

---

## Dataset

### Microsoft GeoLife GPS Trajectory Dataset

The dataset contains GPS trajectories collected from 182 users over five years.

Each trajectory contains:

* Latitude
* Longitude
* Altitude
* Timestamp

From these raw values, additional motion features are computed before training.

---

## Engineered Features

For every GPS point the following features are generated:

* Latitude
* Longitude
* Distance travelled
* Time difference (Δt)
* Speed
* Acceleration
* Heading
* Direction change

These features provide both spatial and temporal information describing user movement.

---

## Model Architecture

```text
Input Trajectory Sequence
            │
            ▼
      Encoder LSTM
            │
            ▼
      Latent Representation
            │
            ▼
      Decoder LSTM
            │
            ▼
Reconstructed Trajectory
            │
            ▼
Mean Squared Error (MSE)
            │
            ▼
     Anomaly Score
```

The encoder compresses a trajectory into a compact latent representation, while the decoder reconstructs the original sequence.

Sequences that cannot be reconstructed accurately produce a higher reconstruction error and are classified as anomalies.

---

## Workflow

```text
Raw GeoLife Dataset
        │
        ▼
Trajectory Cleaning
        │
        ▼
Feature Engineering
        │
        ▼
Normalization
        │
        ▼
Sliding Window Generation
        │
        ▼
LSTM Autoencoder Training
        │
        ▼
Trajectory Reconstruction
        │
        ▼
Reconstruction Error
        │
        ▼
Thresholding
        │
        ▼
Normal / Anomalous Trajectory
```

---

## Project Structure

```
├── data/
│   ├── raw/
│   ├── processed/
│
├── notebooks/
│
├── models/
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── visualization.py
│
├── outputs/
│
├── requirements.txt
└── README.md
```

---

## Training Pipeline

1. Parse GeoLife trajectory files.
2. Remove invalid or incomplete GPS points.
3. Compute motion-based features.
4. Normalize feature values.
5. Generate fixed-length trajectory sequences.
6. Train the LSTM Autoencoder using only normal trajectories.
7. Save the trained model and preprocessing scaler.

---

## Inference Pipeline

For an unseen trajectory:

1. Extract motion features.
2. Normalize using the training scaler.
3. Generate trajectory sequences.
4. Reconstruct each sequence using the trained model.
5. Compute reconstruction error.
6. Compare against the anomaly threshold.
7. Label the sequence as **Normal** or **Anomalous**.

---

## Anomaly Detection

The anomaly score is computed using the Mean Squared Error (MSE) between the original and reconstructed trajectory.

```
Higher Reconstruction Error
            ↓
Higher Anomaly Score
            ↓
Likely Abnormal Behaviour
```

Examples of potential anomalies include:

* Sudden GPS jumps
* Unusually high speed
* Abrupt direction changes
* Irregular movement patterns
* Unexpected trajectory deviations

---

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Pandas
* Scikit-learn
* Matplotlib

---

## Results

The model successfully learns the distribution of normal movement patterns and identifies unusual trajectories using reconstruction error without requiring labeled anomaly data.

This approach demonstrates the effectiveness of LSTM Autoencoders for unsupervised trajectory anomaly detection on large-scale GPS datasets.

---

## Future Improvements

* Attention-based LSTM Autoencoder
* Transformer-based trajectory encoder
* Variational Autoencoder (VAE)
* Graph Neural Networks for road-aware trajectories
* Adaptive anomaly thresholding
* Real-time anomaly detection
* Context-aware anomaly scoring using transportation mode

---

## References

* Microsoft GeoLife GPS Trajectory Dataset
* LSTM Autoencoder for Unsupervised Sequence Anomaly Detection
* Hochreiter & Schmidhuber, Long Short-Term Memory Networks
