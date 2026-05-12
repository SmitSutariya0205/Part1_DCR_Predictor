import streamlit as st
import torch
import numpy as np
import joblib

from model import (
    PyG_GCN,
    create_edge_index
)

# --------------------------------------------------
# Load Model
# --------------------------------------------------

model = PyG_GCN(
    in_features=12
)

model.load_state_dict(
    torch.load(
        'gcn_model.pth',
        map_location=torch.device('cpu')
    )
)

model.eval()

# --------------------------------------------------
# Load Scalers
# --------------------------------------------------

frp_scaler = joblib.load(
    'frp_scaler.pkl'
)

geom_scaler = joblib.load(
    'geom_scaler.pkl'
)

# --------------------------------------------------
# Load edge_index
# --------------------------------------------------

edge_index = create_edge_index()

# --------------------------------------------------
# Streamlit UI
# --------------------------------------------------

st.title("FRP DCR Predictor")

st.write(
    "Predict retrofitted DCR using GCN"
)

# --------------------------------------------------
# Geometry Inputs
# --------------------------------------------------

st.header("Column Geometry")

L = st.number_input(
    "Length L (mm)",
    value=1200.0
)

D = st.number_input(
    "Depth D (mm)",
    value=200.0
)

b = st.number_input(
    "Width b (mm)",
    value=150.0
)

current_dcr = st.number_input(
    "Current DCR",
    value=1.73
)

# --------------------------------------------------
# FRP Inputs
# --------------------------------------------------

st.header("FRP Configuration")

thickness = st.number_input(
    "Fiber Thickness (mm)",
    value=0.129
)

strength = st.number_input(
    "Tensile Strength",
    value=4000.0
)

modulus = st.number_input(
    "Tensile Modulus",
    value=230000.0
)

elongation = st.number_input(
    "Elongation (%)",
    value=1.7
)

layers = st.number_input(
    "Number of Layers",
    value=1
)

direction = st.selectbox(
    "Direction",
    ["Unidirectional"]
)

orientation = st.selectbox(
    "Orientation",
    ["0°", "90°"]
)

# --------------------------------------------------
# Predict Button
# --------------------------------------------------

if st.button("Predict DCR"):

    # ----------------------------------------------
    # Create FRP Features
    # ----------------------------------------------

    frp_num = np.array([[
        thickness,
        strength,
        modulus,
        elongation,
        layers
    ]])

    # Direction encoding

    direction_encoded = [1]

    # Orientation encoding

    if orientation == "0°":

        orientation_encoded = [1,0]

    else:

        orientation_encoded = [0,1]

    frp_features = np.hstack([

        frp_num,
        np.array([direction_encoded]),
        np.array([orientation_encoded])
    ])

    # ----------------------------------------------
    # Scale FRP Features
    # ----------------------------------------------

    frp_scaled = frp_scaler.transform(
        frp_features
    )

    # ----------------------------------------------
    # Geometry Features
    # ----------------------------------------------

    geom = np.array([[
        L,
        D,
        b,
        current_dcr
    ]])

    geom_scaled = geom_scaler.transform(
        geom
    )

    # ----------------------------------------------
    # Create Node Features
    # ----------------------------------------------

    num_nodes = 61

    x_nodes = np.tile(
        frp_scaled,
        (num_nodes,1)
    )

    geom_nodes = np.tile(
        geom_scaled,
        (num_nodes,1)
    )

    x_combined = np.hstack([

        x_nodes,
        geom_nodes
    ])

    # ----------------------------------------------
    # Convert to Tensor
    # ----------------------------------------------

    x_tensor = torch.tensor(
        x_combined,
        dtype=torch.float32
    )

    # ----------------------------------------------
    # Predict
    # ----------------------------------------------

    with torch.no_grad():

        pred = model(
            x_tensor,
            edge_index
        )

    predicted_dcr = pred.mean().item()

    # ----------------------------------------------
    # Display Result
    # ----------------------------------------------

    st.subheader("Prediction Result")

    st.write(
        f"Predicted DCR: {predicted_dcr:.3f}"
    )

    # ----------------------------------------------
    # Safety Check
    # ----------------------------------------------

    if predicted_dcr < 1:

        st.success(
            "SAFE STRUCTURE"
        )

    else:

        st.error(
            "UNSAFE STRUCTURE"
        )