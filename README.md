Deep Neural Networks and DDPG for Early ASD Diagnosis and Intervention
This repository contains the code, data, and figures for the study titled "Deep Neural Networks and Deep Deterministic Policy Gradient for Early ASD Diagnosis and Personalized Intervention in Children", submitted to Scientific Reports. The study integrates a deep neural network (DNN) for early Autism Spectrum Disorder (ASD) detection and a Deep Deterministic Policy Gradient (DDPG) framework for adaptive psychosocial interventions.
Repository Structure

code/: Scripts for DNN training (train_dnn.py), DDPG simulation (ddpg_intervention.py), and data preprocessing (preprocess.py).
data/: Datasets including adolescent_ASD.xls, AutismDataset_for_toddlers.xls, Children_ASD.xls, and processed data.csv. Original datasets are available at Kaggle.
figures/: Images used in the manuscript (e.g., 3.jpg for MLP architecture, 11.jpg for ASD risk changes).
docs/: Documentation including this README, LICENSE, and requirements.txt.

Requirements
Install dependencies using:
pip install -r docs/requirements.txt

Usage

Data Preprocessing:
Run code/preprocess.py to process datasets:python code/preprocess.py




DNN Training:
Train the DNN model:python code/train_dnn.py




DDPG Simulation:
Simulate interventions:python code/ddpg_intervention.py





Data Availability
Datasets are derived from:

Training Dataset: University of Arkansas (Kaggle).
Testing Sets: Vaishnavi Sirigiri and Afarin Bargrizan (Kaggle, Kaggle).

Citation
If using this work, cite:

Zheng, Y., Ma, S., Liu, X., et al. (2025). Deep Neural Networks and Deep Deterministic Policy Gradient for Early ASD Diagnosis and Personalized Intervention in Children. Scientific Reports (under review).

License
This project is licensed under the MIT License - see docs/LICENSE for details.
