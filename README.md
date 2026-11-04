# EEG Epilepsy Diagnosis - Pattern Recognition Project

Classifying EEG signals into 5 classes (A-E) from the Bonn epilepsy dataset using hand-crafted features and classical classifiers.
Pattern Recognition course project, Monsoon 2026, IIIT Sri City.

## Files

- `Main.m` - full code, runs everything
- `report/` - project report (PDF)
- `figures/` - result plots

## How to run

1. Download `EEG_Signal.csv` from [Kaggle](https://www.kaggle.com/datasets/peimandaii/epilepsy-diagnosis-dataset).
2. Put it in the same folder as `Main.m`.
3. Run `Main` in MATLAB (needs the Statistics and Machine Learning Toolbox; Deep Learning Toolbox is optional, only for the CNN).

## Result

Best model: hand-crafted features + Random Forest, **87.34% accuracy** and **87.29% macro-F1** (5-fold cross-validation, grouped by recording).

## Team

- Dheeraj Allimalli ([@Dheeraj-Allimalli](https://github.com/Dheeraj-Allimalli))
- Loka Veera Sesha Sai Teja ([@LokaVeeraSaiTeja](https://github.com/LokaVeeraSaiTeja))
- Lakshmi Kanth ([@lakshmikanthreddyj2006](https://github.com/lakshmikanthreddyj2006))
