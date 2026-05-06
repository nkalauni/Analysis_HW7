# Analysis_HW7 — Verde River Streamflow Forecasting

5-day daily streamflow forecast for USGS Gauge 09506000 (Verde River near Camp Verde, AZ).

---

## Environment Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage the Python environment.

**Install uv** (if not already installed):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Create the environment and install all dependencies:**
```bash
uv sync
```

All dependencies (numpy, pandas, matplotlib, hf-hydrodata, scikit-learn) are pinned in `uv.lock`.

---

## HydroFrame Registration

The workflow downloads data from [HydroFrame](https://hydroframe.org). You need a free account and PIN:

1. Register at https://hydrogen.princeton.edu/pin
2. Note your email and PIN — you'll be prompted when you run the workflow.

---

## How to Run

Make the shell script executable (one-time):
```bash
chmod +x run_workflow.sh
```

Run the full workflow:
```bash
./run_workflow.sh
```

You will be prompted for your HydroFrame email and PIN. Edit the `USER OPTIONS` block at the top of `run_workflow.sh` to change the model, forecast date, or date ranges.

---

## Model Choices

| Model | `MODEL=` value | Description |
|---|---|---|
| Long-term Average | `longterm_avg` | Predicts the training-period mean flow for every forecast day. Simple baseline. |
| Monthly Average | `monthly_avg` | Uses a separate historical mean for each calendar month. Slightly smarter baseline. |
| **Linear Regression** | `linear_regression` | Fits a `sklearn` LinearRegression using the past `AR_ORDER` days of log-streamflow and watershed-averaged CW3E precipitation as predictors. Recursive 5-day forecast. |

### Linear Regression model details

- **Inputs:** lags 1–10 of log(streamflow+1) and lags 1–10 of spatially-averaged CW3E daily precipitation over the Verde watershed (20 features total).
- **Target:** log(streamflow+1) for the current day (predicted from the previous 10 days).
- **Training period:** 1990-01-01 – 2022-12-31  
- **Test period:** 2023-01-01 – 2024-12-31
- **Recursive forecast:** predicted flow values are fed back as inputs for subsequent days. Future precipitation (days 2–5) is approximated as the mean of the last 10 observed days.

---

## Output Files

| File | Description |
|---|---|
| `saved_model.pkl` | Serialised model (re-used if `REFIT_MODEL=False`) |
| `validation_plot.png` | Time-series + scatter validation plot (generated when `RUN_VALIDATION=True`) |
| `forecast_plot.png` | 5-day forecast plot overlaid on the last 30 days of observed flow |
