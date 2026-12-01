# Semiconductor Bandgap Prediction

## Project Overview

This project focuses on predicting the bandgap of materials using machine learning techniques and material composition-based features.

The project uses the Materials Project Band Gap dataset from MatBench and applies Magpie elemental property features to train and evaluate regression models.

The main objective is to explore how machine learning can help estimate material bandgaps from their compositional properties.

## Dataset Information

- **Dataset:** MatBench MP Gap
- **Total Records:** 106,113 materials
- **Original Columns:**
  - `structure`: Crystal structure information of materials.
  - `gap pbe`: PBE-calculated bandgap value in electron volts (eV).

The target variable for this project is `gap pbe`, which represents the bandgap of each material in eV.

## Project Workflow

The project follows these major steps:

1. **Data Collection:** Loaded the MatBench MP Gap dataset.
2. **Data Cleaning:** Checked missing values, duplicate records, and data quality.
3. **Exploratory Data Analysis (EDA):** Analyzed bandgap distribution, elemental frequency, and material properties.
4. **Feature Extraction:** Extracted 132 Magpie elemental property features.
5. **Feature Analysis:** Examined feature correlations, multicollinearity, and feature importance.
6. **Data Preparation:** Split the dataset into training and testing sets and applied feature scaling.
7. **Model Training:** Trained and compared multiple regression models.
8. **Model Evaluation:** Evaluated model performance using MAE, RMSE, and R² score.
9. **Hyperparameter Tuning:** Optimized the Random Forest model using RandomizedSearchCV.

## Model Performance

The regression models were evaluated using three metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error while giving higher weight to larger errors.
- **R² Score:** Measures how well the model explains the variation in the target variable.

### Tuned Random Forest Results

| Metric | Score |
|---|---:|
| MAE | 0.3258 eV |
| RMSE | 0.5947 eV |
| R² Score | 0.8615 |

The tuned Random Forest model achieved an R² score of approximately 0.86 on the head-out test set.

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Matminer
- Pymatgen
- XGBoost
- Joblib

## Project Structure

Semiconductor_Bandgap_Project/
│
├── data/
│   ├── magpie_unique_features.csv
│   └── merged_magpie_dataset.csv
│
├── figures/
│
├── models/
│   └── best_random_forest_model.pkl
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── reports/
│
├── src/
│   └── predict.py
│
├── README.md
└── requirements.txt

## Future Improvements

- Explore additional material composition and structural features.
- Experiment with other machine learning algorithms.
- Improve prediction accuracy through further hyperparameter optimization.
- Develop an interactive web application using Streamlit.
- Make material bandgap prediction easier through a user-friendly interface.
- Enhance the Streamlit application with additional features.

## Streamlit Application

This project includes an interactive web application built using Streamlit.

Users can:
- Enter a chemical formula (e.g. SiO2 or LiFePO4).
- Extract Magpie elemental property features automatically.
- Predict the material's bandgap using the trained Random Forest model.
- View the predicted bandgap in electron volts (eV).

### Run the Application Locally

1. Open the project folder in the terminal.
2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit application:

   ```bash
   python -m streamlit run app.py