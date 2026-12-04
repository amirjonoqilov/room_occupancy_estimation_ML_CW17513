# Room Occupancy Estimation with Machine Learning

**Machine Learning module coursework.**
The project predicts **how many people (0, 1, 2 or 3) are in a room** using non-intrusive sensors (temperature, light, sound, CO2 and motion). No camera is used.

* **Dataset:** *Room Occupancy Estimation*, UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation>
  (paper: <https://ieeexplore.ieee.org/document/8644432>)



## 1. How to run the Streamlit app

You need **Python 3.11 or 3.12**. Open a terminal in the project folder.

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install the libraries for the app
pip install -r requirements.txt

# 3. Start the app (opens at http://localhost:8501)
streamlit run Home.py
```

Always start it with `streamlit run Home.py` from the project folder.

**What the pages do**

| Page | Purpose |
|---|---|
| Home | Summary and key results of the final model |
| 1 Data Exploration | Shape, statistics, class balance, distributions, correlations, time plots, outliers, PCA |
| 2 Preprocessing | Choose feature set, scaler, outlier handling and train/validation/test split; the effect is shown at once |
| 3 Train & Evaluate | Train any of the 7 algorithms with your own hyper-parameters; see metrics, confusion matrices, feature importance; compare runs |
| 4 Predict | Use the saved **final model** (or the other saved models) on sliders or on an uploaded CSV file |
| 5 Top 3 Models | The three best models with validation and test scores |
| 6 About | Data source, method, limitations, ethics |

**Suggested quick demo (2 minutes):** open *Predict*, choose the preset "3 people - bright room (like December)" and then "3 people - DIM room (like 10 Jan)". The second case shows the model's main weakness (see section 4).

---

## 3. How to run the notebook

```bash
# with the virtual environment activated
pip install -r requirements-notebook.txt
jupyter lab                         # then open Room_Occupancy_ML.ipynb
```

* Use **Kernel -> Restart & Run All**. It takes a few minutes (the grid search is the slowest part).
* The notebook is **already executed**, so all tables and charts can be read without running anything.
* It finds the CSV automatically (`data/Occupancy_Estimation.csv` or `Occupancy_Estimation.csv` in the same folder).
* All random seeds are fixed (`RANDOM_STATE = 42`), so the results are repeatable.
* It also runs on Google Colab: upload the notebook and the CSV, then run all cells.


