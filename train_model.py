"""
train_model.py
--------------
Fits the chosen model on the training period and optionally validates on the
test period. Run via run_workflow.sh, or directly:

    python train_model.py --email YOU@EMAIL.COM --pin 1234 [--other-options]
"""

import os
import argparse
import numpy as np
import pandas as pd
import hf_hydrodata
from forecast_functions import (
    get_training_test_data,
    fit_longterm_avg_model,
    fit_monthly_avg_model,
    get_forcing_data,
    build_lr_features,
    fit_lr_model,
    compute_metrics,
    plot_validation,
    save_model,
    load_model,
)

parser = argparse.ArgumentParser()
parser.add_argument('--email',       required=True)
parser.add_argument('--pin',         required=True)
parser.add_argument('--gauge-id',    default='09506000')
parser.add_argument('--ar-order',    type=int, default=10)
parser.add_argument('--train-start', default='1990-01-01')
parser.add_argument('--train-end',   default='2022-12-31')
parser.add_argument('--test-start',  default='2023-01-01')
parser.add_argument('--test-end',    default='2024-12-31')
parser.add_argument('--model',       default='longterm_avg',
                    choices=['longterm_avg', 'monthly_avg', 'linear_regression'])
parser.add_argument('--refit',       default='True')
parser.add_argument('--validate',    default='True')
args = parser.parse_args()

REFIT_MODEL    = args.refit.lower()    == 'true'
RUN_VALIDATION = args.validate.lower() == 'true'

hf_hydrodata.register_api_pin(email=args.email, pin=args.pin)

print("\n--- Step 1: Download streamflow data ---")
train, test = get_training_test_data(
    args.gauge_id, args.train_start, args.train_end,
    args.test_start, args.test_end
)

# ── Long-term average model ───────────────────────────────────────────────────
if args.model == 'longterm_avg':
    print("\n--- Step 2: Fit long-term average model ---")
    if REFIT_MODEL or not os.path.exists('saved_model.pkl'):
        mean_flow = fit_longterm_avg_model(train)
        print(f"  Long-term mean: {mean_flow:.2f} cfs")
        save_model(mean_flow)
    else:
        mean_flow = load_model()
        if not isinstance(mean_flow, float):
            raise TypeError(
                "saved_model.pkl does not contain a longterm_avg model. "
                "Re-run with --refit True --model longterm_avg to train one."
            )

    if RUN_VALIDATION:
        print("\n--- Step 3: Validate on test period ---")
        train_fitted    = pd.Series(mean_flow, index=train.index)
        forecast_series = pd.Series(mean_flow, index=test.index)

        metrics = compute_metrics(test['streamflow_cfs'].values, forecast_series.values)
        print("\n  Validation metrics:")
        for name, val in metrics.items():
            print(f"    {name:<12}: {val:.4f}")
        print("\n  NSE guide: >0.75 very good | 0.65–0.75 good | "
              "0.50–0.65 satisfactory | <0.50 poor")

        print("\n  Generating validation plot ...")
        plot_validation(
            train['streamflow_cfs'], test['streamflow_cfs'],
            forecast_series, metrics, 'Long-term Average',
            train_forecast_cfs=train_fitted
        )

# ── Monthly average model ─────────────────────────────────────────────────────
elif args.model == 'monthly_avg':
    print("\n--- Step 2: Fit monthly average model ---")
    if REFIT_MODEL or not os.path.exists('saved_model.pkl'):
        monthly_means = fit_monthly_avg_model(train)
        print(f"  Monthly means (cfs): { {k: round(v, 2) for k, v in monthly_means.items()} }")
        save_model(monthly_means)
    else:
        monthly_means = load_model()
        if not isinstance(monthly_means, dict):
            raise TypeError(
                "saved_model.pkl does not contain a monthly_avg model. "
                "Re-run with --refit True --model monthly_avg to train one."
            )

    if RUN_VALIDATION:
        print("\n--- Step 3: Validate on test period ---")
        train_fitted    = pd.Series([monthly_means[d.month] for d in train.index], index=train.index)
        forecast_series = pd.Series([monthly_means[d.month] for d in test.index],  index=test.index)

        metrics = compute_metrics(test['streamflow_cfs'].values, forecast_series.values)
        print("\n  Validation metrics:")
        for name, val in metrics.items():
            print(f"    {name:<12}: {val:.4f}")
        print("\n  NSE guide: >0.75 very good | 0.65–0.75 good | "
              "0.50–0.65 satisfactory | <0.50 poor")

        print("\n  Generating validation plot ...")
        plot_validation(
            train['streamflow_cfs'], test['streamflow_cfs'],
            forecast_series, metrics, 'Monthly Average',
            train_forecast_cfs=train_fitted
        )

# ── Linear Regression model ───────────────────────────────────────────────────
elif args.model == 'linear_regression':
    print("\n--- Step 2: Download forcing data (CW3E precipitation) ---")
    all_precip   = get_forcing_data(args.train_start, args.test_end)
    train_precip = all_precip.loc[args.train_start:args.train_end]
    test_precip  = all_precip.loc[args.test_start:args.test_end]

    print("\n--- Step 3: Fit linear regression model ---")
    if REFIT_MODEL or not os.path.exists('saved_model.pkl'):
        lr_dict = fit_lr_model(train, train_precip, ar_order=args.ar_order)
        save_model(lr_dict)
    else:
        lr_dict = load_model()
        if not isinstance(lr_dict, dict) or 'lr_model' not in lr_dict:
            raise TypeError(
                "saved_model.pkl does not contain a linear_regression model. "
                "Re-run with --refit True --model linear_regression to train one."
            )

    if RUN_VALIDATION:
        print("\n--- Step 4: Validate on test period ---")
        ar_order = lr_dict['ar_order']
        model    = lr_dict['lr_model']

        X_train, y_train, idx_train = build_lr_features(train, train_precip, ar_order)
        X_test,  y_test,  idx_test  = build_lr_features(test,  test_precip,  ar_order)

        train_fitted    = pd.Series(np.exp(model.predict(X_train)) - 1, index=idx_train)
        forecast_series = pd.Series(np.exp(model.predict(X_test))  - 1, index=idx_test)

        metrics = compute_metrics(test['streamflow_cfs'].loc[idx_test].values,
                                  forecast_series.values)
        print("\n  Validation metrics:")
        for name, val in metrics.items():
            print(f"    {name:<12}: {val:.4f}")
        print("\n  NSE guide: >0.75 very good | 0.65–0.75 good | "
              "0.50–0.65 satisfactory | <0.50 poor")

        print("\n  Generating validation plot ...")
        plot_validation(
            train['streamflow_cfs'], test['streamflow_cfs'].loc[idx_test],
            forecast_series, metrics, 'Linear Regression (10-day lags)',
            train_forecast_cfs=train_fitted
        )

print("\nTraining complete.")
