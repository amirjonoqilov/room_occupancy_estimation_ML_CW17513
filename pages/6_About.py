import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from occupancy_ml import ui

ui.setup("About", "ℹ️")
st.title("ℹ️ About this project")

st.subheader("Goal")
st.write("Estimate how many people (0-3) are in a room from non-intrusive sensors (temperature, light, sound, CO2 and motion). "
         "No camera is used, which is a privacy advantage. Possible uses: saving energy (ventilation, heating, lighting) and comfort.")

st.subheader("Data")
st.markdown(
    "- **Dataset:** *Room Occupancy Estimation*, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation\n"
    "- **Paper:** Singh, A. P., et al. *Machine Learning-based Occupancy Estimation Using Multivariate Sensor Nodes*, IEEE Globecom Workshops, 2018. "
    "https://ieeexplore.ieee.org/document/8644432\n"
    "- 10,129 readings, one every 30 seconds, from a 6 m × 4.6 m room over 4 days, with the true count written down by hand.\n"
    "- The dataset has its own licence (listed on the UCI page, CC BY 4.0). The *code* of this project is under the MIT licence.")

st.subheader("Method in short")
st.markdown(
    "1. Checked data quality; **kept outliers** (they are real events).\n"
    "2. Built **aggregate features** (e.g. mean light). Tested rolling features and best-correlated selection - they did not help.\n"
    "3. **Split by whole days** (a random split leaks information because neighbouring readings are nearly identical).\n"
    "4. Compared **7 algorithms**; tuned on the validation day; `class_weight` tuned per model.\n"
    "5. Chose the final model by validation macro F1; scored it **once** on the test days.")

st.subheader("Main finding and limitations")
st.markdown(
    "- Validation scores are near perfect, but on the test days (3 weeks later) the final model reaches macro F1 ≈ 0.50. "
    "In January, 3 people were in a much **dimmer** room, and the models rely mostly on light - a *distribution shift*.\n"
    "- Only 3 days contain people; one room; the test set has no 'one person' class and few occupied rows.\n"
    "- Labels were noted by hand.")

st.subheader("Ethics")
st.markdown(
    "- No images or identities, but sound and occupancy patterns can still reveal behaviour: store data securely and tell people.\n"
    "- A wrong count can matter in an emergency: **do not use this for safety-critical decisions.**\n"
    "- The model is valid only for the conditions it was trained on; re-check before using it in another room.")

st.caption("Code licence: MIT. Please cite the dataset authors if you use the data.")
