# Bawang Merah Dashboard

This Streamlit app displays the price for the 6 days before a selected date using the `bawang_merah_bappebti.csv` dataset.

Prerequisites

- Python 3.8+

Quick start

1. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install requirements:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit app:

   ```bash
   streamlit run streamlit_app.py
   ```

Notes

- The CSV must be in the same folder and must have columns `date` (YYYY-MM-DD) and `price`.
- The app by default shows the 6 calendar days immediately before the chosen date; you may enable "Include selected date" in the sidebar to include it.
