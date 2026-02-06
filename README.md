# Airline Passenger Demand Forecasting with ARIMA

## Problem Statement

An airline company seeks to forecast monthly passenger demand to optimize aircraft allocation, workforce planning, and route scheduling. Historical passenger data demonstrates a long-term growth trend, making the series non-stationary. Forecasting models built without addressing this non-stationarity produce unreliable predictions and inaccurate demand estimates, negatively impacting operational efficiency and revenue planning.

## Description

This project implements a complete ARIMA forecasting pipeline by:
- Identifying non-stationarity in passenger data
- Applying appropriate differencing techniques
- Selecting optimal ARIMA parameters (p, d, q)
- Evaluating model performance using statistical accuracy metrics
- Generating future passenger demand forecasts

This demonstrates how ARIMA models effectively handle real-world non-stationary time series data in the aviation industry.

## System Requirements

- Python 3.x
- Statsmodels
- Pandas
- Matplotlib
- NumPy
- Scikit-learn

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the forecasting script:

```bash
python airline_forecast.py
```

## Features

- **Stationarity Testing**: Uses Augmented Dickey-Fuller (ADF) test to check for stationarity
- **Differencing**: Applies first-order differencing to achieve stationarity
- **ARIMA Modeling**: Implements ARIMA(1,1,1) model for forecasting
- **Performance Metrics**: Evaluates using RMSE, MAE, and MAPE
- **Visualization**: Generates plots comparing actual vs forecasted values
- **Future Forecasting**: Predicts next 12 months of passenger demand

## Output

The script generates:
- Stationarity test results
- Model summary statistics
- Performance metrics (RMSE, MAE, MAPE)
- Forecast visualization (saved as `forecast_results.png`)
- 12-month future forecast

## Dataset

Uses the classic airline passengers dataset from 1949-1960, containing monthly totals of international airline passengers.

## License

MIT License
