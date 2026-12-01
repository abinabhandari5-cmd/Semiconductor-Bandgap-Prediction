# Import required libraries
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Import tools for chemical composition and Magpie features
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty

# Define project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_random_forest_model.pkl"

# Load the trained model package
model_package = joblib.load(MODEL_PATH)

# Extract model and feature names
model = model_package["model"]
feature_names = model_package["feature_names"]

# Initialize Magpie featurizer
magpie_featurizer = ElementProperty.from_preset("magpie")

# Display app title
st.title("Semiconductor Bandgap Prediction")

st.write(
    "Predict material bandgap using chemical composition "
    "and a trained Random Forest model."
)

# Create an input field for chemical formula
formula = st.text_input(
    "Enter Chemical Formula",
    placeholder="Example: LiFePO4"
)

# Create a button to predict bandgap
if st.button("Predict Bandgap"):

    try:
        # Convert formula into a pymatgen Composition object
        composition = Composition(formula)

        # Extract Magpie features
        sample_features = magpie_featurizer.featurize(composition)

        # Convert features into a DataFrame
        sample_df = pd.DataFrame(
            [sample_features],
            columns=magpie_featurizer.feature_labels()
        )

        # Arrange features in the same order used during model training
        sample_df = sample_df[feature_names]

        # Predict bandgap
        predicted_bandgap = model.predict(sample_df)[0]

        # Display the prediction
        st.success(f"Predicted Bandgap: {predicted_bandgap:.4f} eV")

        # Display the entered chemical formula
        st.write(f"Chemical Formula: {composition.reduced_formula}")

    except Exception as e:
        # Display an error if the formula or prediction fails
        st.error(f"Error: {e}")


        