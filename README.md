# US Medical Insurance Costs Analysis

An end-to-end Python analysis of individual medical insurance charges: data cleaning, exploratory data analysis (EDA), and regression modelling. The project asks which personal characteristics are associated with higher charges, and how accurately those charges can be predicted from them.

**Headline result:** a simple linear regression with EDA-driven interaction features predicts charges with a **test R² of 0.924** and a **test MAE of about $2,007**, matching or beating a decision tree and a random forest.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Workflow](#workflow)
- [Key Findings](#key-findings)
- [Modelling Results](#modelling-results)
- [Limitations](#limitations)
- [Possible Next Steps](#possible-next-steps)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)

---

## Project Overview

Medical insurance costs vary widely between individuals. This project investigates how much of that variation can be explained by demographic and lifestyle factors, using a publicly available U.S. medical insurance dataset.

The analysis is split into three notebooks that run in order, each one saving or loading a well-defined output so the workflow is reproducible.

Questions addressed:

1. How are insurance charges distributed across the dataset?
2. How are age and BMI associated with charges?
3. How do charges differ between smokers and non-smokers?
4. Do charges vary by region or sex?
5. How accurately can regression models estimate charges from the available features?

## Dataset

One row per individual, 1,338 raw records and 7 columns (1,337 after removing one duplicate).

| Variable | Type | Description |
|---|---|---|
| `age` | Numeric | Age of the primary beneficiary (years) |
| `sex` | Categorical | `female` / `male` |
| `bmi` | Numeric | Body mass index (kg/m²) |
| `children` | Numeric | Number of dependents covered by the insurance |
| `smoker` | Categorical | `yes` / `no` |
| `region` | Categorical | `northeast` / `northwest` / `southeast` / `southwest` |
| `charges` | Numeric | Individual medical costs billed by health insurance (**target**) |

After cleaning, `children` is renamed `no_of_children` and `charges` is renamed `insurance_charges`.

**Source:** [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance/data) on Kaggle.

> The raw file is expected at `data/raw/insurance.csv`. <!-- TODO: add any licence terms from the Kaggle page. -->

## Workflow

| # | Notebook | What it does |
|---|---|---|
| 1 | [`01_data_inspection_and_preparation.ipynb`](notebooks/01_data_inspection_and_preparation.ipynb) | Inspects structure, types and summary statistics; checks for missing values, duplicates and inconsistent categories; standardises text and column names; saves `data/cleaned/insurance_cleaned.csv`. |
| 2 | [`02_exploratory_data_analysis.ipynb`](notebooks/02_exploratory_data_analysis.ipynb) | Explores each feature's relationship with charges using scatter plots, boxplots, group statistics and crosstabs; tests interactions; derives feature-engineering decisions for modelling. |
| 3 | [`03_regression_model.ipynb`](notebooks/03_regression_model.ipynb) | Builds interaction features, compares three regression models with 5-fold cross-validation, and evaluates the chosen model once on a held-out test set. |

### Data quality summary (Notebook 01)

- No missing values and no impossible values (e.g. negative ages or charges).
- No whitespace or spelling inconsistencies in `sex`, `smoker` or `region` (0 values changed).
- **1 exact duplicate row** found and removed (1,338 → 1,337 rows).
- Raw data is never modified; cleaning is applied to a copy and the result is saved separately.

## Key Findings

From the exploratory analysis (Notebook 02), ordered by importance:

1. **Smoking is the dominant driver of charges.** Smokers are about 20% of records (274 of 1,337) but account for roughly half of all charges. Their mean charge is **$32,050 vs $8,441** for non-smokers (about 3.8× higher), and every charge above about $37k belongs to a smoker.
2. **Age has a steady positive effect** on charges, following a tight, near-linear trend for non-smokers.
3. **BMI matters mainly for smokers, and mainly above BMI 30.** Smokers show a step up in charges near BMI 30, while non-smokers stay roughly flat across the BMI range. This `smoker × bmi` interaction, together with smoking itself, explains the three distinct charge bands visible in the age plot.
4. **The apparent sex effect is mostly smoker share.** Males have a higher mean charge ($13,975 vs $12,570) but nearly identical medians ($9,378 vs $9,413). A higher share of smokers among males (23.6% vs 17.4%) accounts for nearly all of the mean gap in a rough check.
5. **The apparent region effect is mostly smoker share too.** The southeast has the highest mean charge ($14.7k) and the highest smoker share (25.0%). Differences between regions are small compared with the spread within each region.
6. **Number of children shows no consistent relationship** with charges, and the 4- and 5-children groups are too small (25 and 18 records) to draw conclusions.
7. **Charges are right-skewed**, so both mean and median are reported throughout.

### Selected visualisations

**Smoking separates charges into distinct bands.** Plotted by sex, charges form three bands that sex does not explain; coloured by smoker status, the bottom band is almost entirely non-smokers and the top band almost entirely smokers.

<p align="center">
  <img src="images/age_vs_charges_by_sex.png" alt="Insurance charges vs age, coloured by sex" width="48%">
  <img src="images/age_vs_charges_by_smoker.png" alt="Insurance charges vs age, coloured by smoker status" width="48%">
</p>

**BMI matters mainly for smokers, with a step near BMI 30.** Non-smokers stay roughly flat across the BMI range, while smokers jump to the top charge band at BMI 30 and above. The same step appears for both sexes, so sex does not change the BMI relationship.

<p align="center">
  <img src="images/bmi_vs_charges_by_smoker.png" alt="Insurance charges vs BMI, coloured by smoker status" width="48%">
  <img src="images/bmi_vs_charges_by_sex.png" alt="Insurance charges vs BMI, coloured by sex" width="48%">
</p>

**Region shows only small differences.** Medians are close across the four regions and the boxes overlap heavily; the southeast's higher mean comes from its upper tail.

<p align="center">
  <img src="images/charges_by_region.png" alt="Boxplot of insurance charges by region" width="60%">
</p>

## Modelling Results

**Features used:** `age`, `bmi`, `smoker` (selected from the EDA findings; `sex`, `region` and `no_of_children` were excluded).

**Interaction features** (linear model only; tree-based models learn these by splitting):

| Feature | Meaning |
|---|---|
| `obese` | 1 if BMI ≥ 30 |
| `smoker_x_bmi` | smoker (0/1) × BMI |
| `smoker_x_obese` | smoker (0/1) × `obese` |
| `smoker_x_age` | smoker (0/1) × age |

**Method:** an 80/20 train/test split stratified on `smoker`; 5-fold cross-validation on the training data only; all preprocessing inside scikit-learn `Pipeline`s to avoid data leakage; fixed `RANDOM_STATE = 42`; the test set is used exactly once, for the final check of the selected model.

### Cross-validated comparison (training data)

| Model | CV RMSE | CV MAE | CV R² | Train RMSE |
|---|---|---|---|---|
| **Linear + interactions** | **$4,732** | **$2,661** | **0.84** | $4,724 |
| Decision tree (`max_depth=4`, `min_samples_leaf=20`) | $4,903 | $2,897 | 0.83 | $4,667 |
| Random forest (300 trees, `min_samples_leaf=5`) | $4,961 | $2,877 | 0.82 | $4,022 |

The fold-to-fold spread in RMSE (about $590–$690) is larger than the gaps between models, so the ranking is not clear-cut. The linear model was selected because it has the lowest CV RMSE, shows no overfitting, and is the easiest to interpret. The random forest overfits (training RMSE $4,022 vs CV RMSE $4,961).

### Final evaluation (held-out test set)

| Metric | Linear + interactions |
|---|---|
| RMSE | $3,313 |
| MAE | $2,007 |
| R² | 0.924 |

The test score is better than the CV estimate, most likely because the test set is small, so the CV figure is the more conservative one.

**Takeaway:** the EDA findings were enough to build a strong model. Smoker status, age, and the smoker × BMI interaction explain most of the variation in charges, and a simple, interpretable model performs as well as more flexible ones.

## Limitations

- Findings describe **associations in observational data, not causal effects**, and the dataset is small (1,337 records).
- EDA relationships were judged mainly from plots and summary tables, not formal statistical tests.
- No plain linear baseline (without interactions) is included, so the benefit of the interaction features is not directly measured.
- `sex`, `region` and `no_of_children` were excluded based on EDA evidence alone, not tested by adding them back.
- Hyperparameters are fixed rather than tuned, and results come from a single split and one set of folds.
- The raw (skewed) target is used; a log transform was not tested.
- A group of non-smokers with mid-range charges (roughly $15k–$37k) is not explained by the available features, and model residuals were not inspected.
- This is an analytical exercise, not a production-ready pricing model.

## Possible Next Steps

- Add a plain linear baseline and a model using all six features to measure what the interactions and dropped features contribute.
- Tune tree and forest hyperparameters with cross-validated search.
- Compare raw and log-transformed targets.
- Plot predicted vs actual values and inspect residuals, especially for the unexplained non-smoker group.

## Repository Structure

```
.
├── data/
│   ├── raw/
│   │   └── insurance.csv                # original data (never modified)
│   └── cleaned/
│       └── insurance_cleaned.csv        # output of notebook 01
├── images/                              # figures from notebook 02, used in this README
├── notebooks/
│   ├── 01_data_inspection_and_preparation.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   └── 03_regression_model.ipynb
├── README.md
└── requirements.txt
```

> Adjust the paths above to match your repository layout. The notebooks load data using relative paths (`../data/raw/` and `../data/cleaned/`), so they are expected to live one folder below the project root.

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/TekMasterSciences/us-medical-insurance-analysis.git
   cd <your-repo>
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add the raw data:** download `insurance.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/mirichoi0218/insurance/data) and place it at `data/raw/insurance.csv`.

4. **Run the notebooks in order** (01 → 02 → 03). Notebook 01 creates `data/cleaned/insurance_cleaned.csv`, which notebooks 02 and 03 read.
   ```bash
   jupyter notebook
   ```

## Tech Stack

- **Python**
- **pandas**, **NumPy**: data handling and numerical operations
- **Matplotlib**, **Seaborn**: visualisation
- **scikit-learn**: pipelines, preprocessing, regression models, cross-validation and evaluation
- **Jupyter**: notebooks
