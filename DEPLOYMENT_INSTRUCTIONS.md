# Deployment Instructions — Acacus MNVR Relocation Simulator

## Files included

- `app.py` — Streamlit application and financial/sensitivity model
- `requirements.txt` — Python dependencies for Streamlit Community Cloud

## Run locally

1. Install Python 3.10 or newer.
2. Place `app.py` and `requirements.txt` in the same project folder.
3. From that folder, install dependencies:

```bash
pip install -r requirements.txt
```

4. Start the simulator:

```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository for the simulator.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. Go to Streamlit Community Cloud and choose **New app**.
4. Select the repository, branch, and set the main file path to:

```text
app.py
```

5. Click **Deploy**.

## Presenter notes

- Use the sidebar to change price, COGS, contract mix, capex, tax, and discount-rate assumptions live.
- Use the Executive Dashboard for the headline go/no-go readout.
- Use the Tornado Sensitivity section to explain which assumption has the greatest effect on NPV.
- Use Scenario Analysis to compare conservative, base, and optimistic relocation cases.
