# Chest X-Ray Pneumonia Classification Lab

An interactive deep learning laboratory demonstrating neural network architectures and chest X-ray pneumonia classification using Python, PyTorch, and Flask.

## Project Overview

The Chest X-Ray Pneumonia Classification Lab is an educational project designed to explore neural network concepts and deep learning architectures through practical demonstrations and a web-based interface.

The project covers:

- **Perceptron:** AND and OR logic gate demonstrations.
- **Multi-Layer Perceptron (MLP):** XOR logic gate demonstration.
- **Convolutional Neural Networks (CNN):** LeNet-5, AlexNet, VGG, and ResNet architectures.
- **Pneumonia Classification:** An image classification application using chest X-ray images.
- **Web Interface:** A Flask-based dashboard for exploring project components.

## Technologies Used

- Python
- PyTorch
- Flask
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- HTML
- CSS
- JavaScript

## Project Structure

```text
Deep_Learning_Lab/
|
|-- main.py
|-- train_resnet.py
|-- evaluate_resnet.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|
|-- perceptron/
|   |-- and_gate.py
|   |-- or_gate.py
|
|-- mlp/
|   |-- xor_gate.py
|
|-- models/
|   |-- cnn/
|       |-- lenet5.py
|       |-- alexnet.py
|       |-- vgg.py
|       |-- resnet.py
|
|-- utils/
|   |-- dataset.py
|
|-- templates/
|   |-- index.html
|   |-- analytics.html
|   |-- prediction.html
|   |-- models/
|
|-- static/
    |-- css/
    |-- js/
```

## Dataset

The project uses a chest X-ray dataset containing two image categories:

- NORMAL
- PNEUMONIA

The dataset is not included in this repository. Download and organize the dataset separately using the directory structure expected by the dataset loader.

### Expected Dataset Structure

```text
dataset/
|-- chest_xray/
    |-- train/
    |   |-- NORMAL/
    |   |-- PNEUMONIA/
    |
    |-- test/
    |   |-- NORMAL/
    |   |-- PNEUMONIA/
    |
    |-- val/
        |-- NORMAL/
        |-- PNEUMONIA/
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/SimhadriAnupriyalakshmi/Chest-X-Ray-Pneumonia-Classification-Lab.git
```

### 2. Navigate to the Project Directory

```bash
cd Chest-X-Ray-Pneumonia-Classification-Lab
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python main.py
```

Open the following URL in your browser:

http://127.0.0.1:5000

## Project Development Roadmap

The project is developed incrementally through version-wise milestones.

- [ ] Version 1.0 – Project initialization and documentation.
- [ ] Version 2.0 – Dataset preparation and preprocessing.
- [ ] Version 3.0 – Perceptron AND and OR demonstrations.
- [ ] Version 4.0 – MLP XOR demonstration.
- [ ] Version 5.0 – CNN architecture implementations.
- [ ] Version 6.0 – Model training and experimentation.
- [ ] Version 7.0 – Model evaluation and performance analysis.
- [ ] Version 8.0 – Web application improvements.
- [ ] Version 9.0 – Prediction integration.
- [ ] Version 10.0 – Final improvements and documentation.

## Disclaimer

This project is intended for educational and experimental purposes only. It is not a medical diagnostic tool and must not be used as a substitute for professional medical advice.

## Author

**Simhadri Anupriyalakshmi**

GitHub: https://github.com/SimhadriAnupriyalakshmi
