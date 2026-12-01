# Import joblib to load the saved machine learning model
import joblib

# Load the trained Random Forest model package
model_package = joblib.load("../models/best_random_forest_model.pkl")

# Extract the trained model
model = model_package["model"]

# Extract the feature names used during training
feature_names = model_package["feature_names"]

# Display confirmation and basic model information
print("Model loaded successfully!")
print("Number of features:", len(feature_names))
print("Model type:", type(model).__name__)


# Import Composition to convert a chemical formula into a composition object
from pymatgen.core import Composition

# Import Magpie featurizer to extract elemental properties
from matminer.featurizers.composition import ElementProperty

# Create the Magpie featurizer
magpie_featurizer = ElementProperty.from_preset("magpie")

# Define a sample chemical formula
formula = "LiFePO4"

# Convert the formula into a pymatgen Composition object
composition = Composition(formula)

# Display the parsed composition
print(composition)

# Extract Magpie features from the sample composition
sample_features = magpie_featurizer.featurize(composition)

# Convert the extracted features into a DataFrame
import pandas as pd

sample_df = pd.DataFrame([sample_features], columns=magpie_featurizer.feature_labels())

# Reorder features to match the model's training feature order
sample_df = sample_df[feature_names]

# Display the extracted feature shape
print("Extracted feature shape:", sample_df.shape)

# Predict the bandgap using the trained Random Forest model
predicted_bandgap = model.predict(sample_df)

# Display the prediction in electron volts (eV)
print(f"Chemical Formula: {formula}")
print(f"Predicted Bandgap: {predicted_bandgap[0]:.4f} eV")