# Hybrid-QCNN: Variational Quantum-Classical Image Classification

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PennyLane](https://img.shields.io/badge/PennyLane-0.33+-orange.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)

## Overview

This repository implements a **Hybrid Quantum-Classical Neural Network (QCNN)** for binary image classification on the MNIST dataset (digits 0 and 1). The project demonstrates the integration of classical Convolutional Neural Networks (CNNs) with Variational Quantum Circuits (VQCs) using **PyTorch** and **PennyLane**.

The architecture serves as a foundational template for research into Quantum Machine Learning (QML), specifically targeting applications in the Noisy Intermediate-Scale Quantum (NISQ) era.

## Architecture

The model consists of a classical feature extractor and a quantum classification head:

1.  **Classical Backbone**:
    *   2 `Conv2d` layers with ReLU activation and MaxPool.
    *   **Bottleneck**: A dense layer compressing the high-dimensional feature map into **4 classical features**.
2.  **Quantum Circuit (VQC)**:
    *   **Data Encoding**: 4 features are mapped to rotation angles of 4 qubits using `AngleEmbedding`.
    *   **Variational Ansatz**: `StrongEntanglingLayers` provide the learnable quantum parameters.
    *   **Measurement**: Expectation values of Pauli-Z operators.
3.  **Output Head**:
    *   A final linear transformation maps the quantum measurement results to a binary classification logit.

## Mathematical Motivation

### Angle Embedding
Data encoding is critical in QML. We use **Angle Embedding**, where $N$ classical features $x = \{x_1, \dots, x_N\}$ are encoded as rotation angles of qubits:
$$ |\psi(x)\rangle = \bigotimes_{i=1}^N R_x(x_i) |0\rangle $$
This encoding maps classical data into the Hilbert space of the quantum processor. The classical features are pre-processed (via `tanh` and scaling by $\pi$) to ensure they lie within the effective range $[-\pi, \pi]$.

### Variational Ansatz & Entanglement
The quantum circuit uses `StrongEntanglingLayers`, which consists of:
*   **Rotations**: Single-qubit rotations $R(\alpha, \beta, \gamma)$ on each qubit.
*   **Entanglers**: CNOT gates applied in a cyclic pattern to create entanglement between qubits.
This structure is hardware-efficient and expressive enough to capture complex correlations in the quantum feature space.

### Hybrid Backpropagation
Training involves optimizing both classical weights ($W_C$) and quantum parameters ($\theta_Q$).
*   **Classical Gradients**: Calculated via standard backpropagation using PyTorch's autograd.
*   **Quantum Gradients**: PennyLane handles the gradient calculation for the quantum circuit. On a simulator, this is done via backpropagation (adjoint differentiation). On real hardware, this would use the **Parameter-Shift Rule**:
    $$ \frac{\partial f}{\partial \theta_j} = \frac{f(\theta_j + s) - f(\theta_j - s)}{2 \sin(s)} $$
    where $s = \pi/2$. This allows the quantum device to be treated as a differentiable function within the computational graph.

## Research Directions for PhD

This project serves as a starting point for advanced QML research. Key areas of interest include:

### 1. Barren Plateaus
A major challenge in training VQCs is the "Barren Plateau" problem, where the gradient of the cost function vanishes exponentially with the number of qubits.
*   **Investigation**: Analyze how the depth of `StrongEntanglingLayers` affects gradient variance.
*   **Mitigation**: Explore **Local Cost Functions** or **Layer-wise Training** strategies to maintain trainability in deeper circuits.

### 2. NISQ Noise Robustness
Current quantum hardware is noisy.
*   **Error Mitigation**: Implement Zero-Noise Extrapolation (ZNE) or Readout Error Mitigation to improve model performance on real backends (e.g., IBM Quantum).
*   **Noise Models**: Use PennyLane's `default.mixed` device to simulate depolarizing noise and evaluate the hybrid model's resilience compared to purely classical counterparts.

### 3. Data Re-uploading
To increase the expressivity of the quantum circuit without adding more qubits, **Data Re-uploading** techniques can be investigated. This involves repeating the encoding layer interleaved with variational layers:
$$ U(x, \theta) = L(\theta_L) E(x) \dots L(\theta_1) E(x) $$

## Installation & Usage

### Prerequisites
*   Python 3.10+
*   Docker (optional)

### Local Setup
```bash
git clone https://github.com/ShazidNawasShovon/Variational-Quantum-Classical-Image-Classification.git
cd Variational-Quantum-Classical-Image-Classification

# Create and activate a virtual environment
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux/MacOS
# python3 -m venv venv
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Training Script
To train the model on MNIST (digits 0 and 1):
```bash
python -m src.train --epochs 5 --batch-size 64
```

### Running Tests
```bash
pytest tests/
```

### Docker (Reproducible & GPU-Ready)

This project uses Docker to solve the **"it works on my machine"** problem by containerizing the entire research environment, including Python version, dependencies, and CUDA drivers.

#### How to Build and Run
1.  **Build the Image**:
    ```bash
    docker build -t hybrid-qcnn .
    ```
2.  **Run with CPU**:
    ```bash
    docker run hybrid-qcnn
    ```
3.  **Run with GPU (NVIDIA Container Toolkit required)**:
    ```bash
    docker run --gpus all hybrid-qcnn
    ```

#### Why Docker?
*   **Consistency**: Ensures every researcher uses the exact same versions of PyTorch (2.1.0) and CUDA (12.1).
*   **Isolation**: Prevents conflicts with system-wide Python packages.
*   **Portability**: The experiment can be moved from a laptop to a university cluster without changing code.

#### Current Limitations
*   **Image Size**: The CUDA-enabled base image is large (~5GB+), which may be slow to download on limited connections.
*   **GPU Setup**: Requires the host machine to have NVIDIA drivers and the NVIDIA Container Toolkit installed for GPU pass-through. Without this, the container defaults to CPU.
*   **Interactive Development**: The current `Dockerfile` runs the training script and exits. For interactive use (e.g., Jupyter), the container entrypoint needs modification or volume mounting.

## Project Structure
```
.
├── src/
│   ├── dataset.py      # MNIST data loading and filtering
│   ├── model.py        # HybridQCNN class definition
│   └── train.py        # Training loop and evaluation logic
├── tests/              # Unit tests
├── notebooks/          # Jupyter notebooks for experimentation
├── Dockerfile          # Reproducible environment
├── requirements.txt    # Python dependencies
└── README.md           # Documentation
```

## License
MIT
