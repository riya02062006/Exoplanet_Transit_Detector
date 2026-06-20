# Exoplanet Transit Detection using Neural Networks

This project implements a machine learning pipeline to detect exoplanet transits using **NASA Kepler light curve data**, with automatic fallback to **synthetic data** when real data is unavailable. The system uses the TensorFlow Keras API to build and train a binary classifier capable of distinguishing stars with transit events from stars without them.

---

## Overview

An exoplanet transit occurs when a planet passes in front of its host star, causing a small and temporary dip in brightness. This project automates the full workflow of exoplanet transit detection:

1. **Downloads real Kepler light curve data** using the Lightkurve library (optional)
2. **Processes and normalizes time-series flux data**
3. **Generates fallback synthetic light curves** when NASA data cannot be fetched
4. **Creates fixed-length normalized segments** for neural network training
5. **Builds and trains a neural network classifier**
6. **Visualizes sample light curves and training metrics**
7. **Saves a trained model and dataset cache** for fast reuse

---

## Features

* Real NASA Kepler light-curve ingestion (via MAST)
* Synthetic dataset generator for offline testing
* Segmentation of long light curves into 500-point samples
* Data standardization for stable neural network training
* Neural network architecture with dropout regularization
* Training/validation split using scikit-learn
* Automatic caching of downloaded Kepler datasets
* Clean fallback system when Lightkurve is not available
* Exported graphs and trained model

---

## Output Files

After running the script, the project generates:

* `nasa_sample_light_curves.png` – Example light curves (transit vs non-transit)
* `nasa_training_history.png` – Loss and accuracy curves during training
* `exoplanet_nasa_model.keras` – Trained TensorFlow model
* `nasa_kepler_cache.npz` – Cached and preprocessed Kepler dataset (loaded automatically)

---

## Model Architecture

The neural network is built using **TensorFlow's Keras API (tf.keras)**:

* **Input layer:** 500 time-series points
* **Dense (128, ReLU)** + Dropout (0.3)
* **Dense (64, ReLU)** + Dropout (0.3)
* **Dense (32, ReLU)** + Dropout (0.2)
* **Output:** Sigmoid (binary classification)
* **Optimizer:** Adam (learning rate = 0.001)
* **Loss:** Binary cross-entropy

---

## Performance

Performance varies depending on:

* Real NASA data availability
* Segment quality
* Noise levels
* Number of non-transit light curves

Synthetic mode typically achieves very high accuracy due to balanced and clean signal patterns.

When NASA data is available, accuracy depends heavily on light curve variability from real stars.

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/Skywalker690/nasa-space-apps
cd nasa-space-apps

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python exoplanet_transit_detector.py
```

If Lightkurve is installed, the script will attempt to fetch real Kepler data.
If not, it automatically switches to the synthetic dataset.

---

## Requirements

```
numpy>=1.22,<2.0
matplotlib>=3.4,<3.9
tensorflow>=2.10,<2.15
scikit-learn>=1.0,<1.5
lightkurve>=2.4,<3.0
astropy>=5.0,<6.0
astroquery>=0.4,<0.5
```

## License

This project is for educational and research demonstration purposes.

