# Ultrasound Future Frame Prediction using World Models and Diffusion

This repository presents a **world model–based learning framework** for predicting future frames in **ultrasound image sequences**. The approach learns **latent anatomical dynamics** from temporal ultrasound data and uses a **diffusion-based generative model** to reconstruct high-quality future frames.  

The system is designed to model **physiological motion** such as cardiac or organ movement and enables **self-supervised learning** from unlabeled ultrasound videos.

---

## 🚀 Overview

Ultrasound imaging often involves dynamic anatomical structures such as the **heart or internal organs**. Predicting future frames can help in:

- Modeling physiological motion
- Understanding temporal anatomical dynamics
- Assisting medical decision systems
- Improving robustness in ultrasound-based AI systems

This project leverages **world models**, where a system learns a latent representation of the environment and predicts its future state.

The framework consists of:

1. **Encoder** – Converts ultrasound frames into compact latent representations.
2. **Latent Dynamics Predictor** – Predicts future latent states based on temporal patterns.
3. **Diffusion Generator** – Generates high-quality future frames conditioned on predicted latent states.

---

## 🧠 Key Features

- **World Model Learning**
  - Learns latent anatomical dynamics from ultrasound video sequences.

- **Self-Supervised Training**
  - Does not require explicit frame labels.

- **Encoder–Latent–Predictor Architecture**
  - Captures compact representations of temporal anatomical motion.

- **Diffusion-Based Frame Generation**
  - Generates realistic future frames conditioned on predicted latent states.

- **Robust Future Prediction**
  - Improves over direct regression-based prediction methods.

---

## 🏗️ Architecture
Input Ultrasound Frames

↓

Encoder Network

↓

Latent Representation

↓

Latent Dynamics Predictor

↓

Predicted Future Latent State

↓

Diffusion-based Generator

↓

Reconstructed Future Frame
### Components

#### 1. Encoder
Extracts compact feature representations from ultrasound frames.

#### 2. Latent Dynamics Predictor
Models temporal anatomical motion and predicts the **next latent state**.

#### 3. Diffusion Generator
Uses a **diffusion-based generative model** conditioned on predicted latent states to generate the next frame.
