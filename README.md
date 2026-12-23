# OccuSense – Room Occupancy Estimation

ENG345 Machine Learning term project, Gebze Technical University, Electronics Engineering Department.

We estimate the **number of people in a room (0, 1, 2 or 3)** from low-cost, privacy-friendly environmental sensors (temperature, light, sound, CO2 and PIR motion), so that ventilation and lighting can follow real demand without cameras or microphones that record speech.

## Team

| Member | Student ID | Main responsibilities |
|---|---|---|
| Nisa Bekci | 220102002081 | EDA and visualizations, Random Forest, PCA and sensor-removal tests |
| Orhan Haluk Taşcıoğlu | 220102002014 | Repository and README, data cleaning, feature engineering, baselines, XGBoost, error-cost evaluation |

## Repository structure

```
├── data/                  # raw CSV (+ data dictionary); processed/ is generated
├── notebooks/             # 01 exploration, 02 preprocessing, 03 modelling, 04 PCA, 05 demo
├── src/
│   ├── data_processing.py # loading, segments, causal features
│   ├── models.py          # models and search grids
│   ├── evaluation.py      # day folds, metrics, error cost
│   ├── eda.py tuning.py two_stage.py dimred.py ablation.py final_analysis.py
│   └── plotting.py
├── run_all.py             # rebuilds every result from the raw data
├── demo/                  # live demo and sample days
├── tests/                 # leakage checks
├── results/               # tables written by the scripts
├── models/saved_models/   # demo model (committed); run_all.py rebuilds it
├── reports/               # proposal, progress report, final report, figures
├── presentations/         # slides and Q&A notes
└── archive/               # progress-report snapshot
```

## Setup and run

Tested with Python 3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py          # about 10 minutes
python -m pytest -q tests
```

## Reproducibility check

On 18 December 2026 the repository was cloned into an empty folder, a new virtual environment was created (Python 3.12.3), `pip install -r requirements.txt` finished without errors and `python -m pytest -q tests` reported **3 passed**.

## Demo

The trained demo model is committed (`models/saved_models/occupancy_model.joblib`); `run_all.py` rebuilds it. Then:

```bash
python demo/demo.py                        # 22 December
python demo/demo.py --day 23dec --stream   # replay reading by reading
python demo/demo.py --day 10jan            # the difficult day
python demo/demo.py --csv my_data.csv      # new data with the same columns
```

Each sample day is predicted by a model that was not trained on that day.

A step-by-step list for the demo session is in [demo/DEMO_CHECKLIST.md](demo/DEMO_CHECKLIST.md).

## Method

- **Preprocessing:** timestamp; new segment at gaps > 2 min; scaling and PCA inside pipelines.
- **Features:** 19 causal features (node averages, lamps on, rolling means, changes, lags).
- **Validation:** 3 day-based folds, each with one occupied day; hyperparameters tuned with nested `GridSearchCV`.
- **Metrics:** macro-F1 (main), accuracy, per-class recall, occupied→empty and empty→occupied rates, error cost (miss = 2, false alarm = 1).
- **Advanced option:** PCA (plus a t-SNE view).

## Results

Day-based CV, pooled out-of-fold predictions, engineered features:

| Model | Default macro-F1 | Tuned macro-F1 |
|---|---|---|
| Majority class | 0.224 | – |
| Logistic Regression | 0.715 | 0.698 |
| Gaussian NB | 0.668 | 0.622 |
| KNN | 0.807 | 0.841 |
| Decision Tree | 0.789 | 0.793 |
| SVM (RBF) | 0.820 | 0.699 |
| **Random Forest** | **0.902** | 0.858 |
| XGBoost | 0.862 | 0.792 |

What to keep in mind:

- On 10 January the Random Forest scores only 0.544: three people sit with little light and 184 of 201 readings are predicted empty.
- A two-stage model removes those "empty" errors but lowers overall macro-F1 to 0.836.
- KNN has the lowest error cost (5.8 vs 40.9 per 1,000 readings), although it counts less well.
- Only 3 days contain people, so confidence intervals are wide and the model ranking is not established.

## References

- Room Occupancy Estimation [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation
- Candanedo L. M., Feldheim V. Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models. *Energy and Buildings*, 112, 2016, pp. 28–39.
- Chen T., Guestrin C. XGBoost: A scalable tree boosting system. *KDD*, 2016, pp. 785–794.
- Pedregosa F., et al. Scikit-learn: Machine learning in Python. *JMLR*, 12, 2011, pp. 2825–2830.
