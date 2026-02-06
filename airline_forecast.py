import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Load dataset
url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv'
df = pd.read_csv(url, parse_dates=['Month'], index_col='Month')
df.columns = ['Passengers']

# Split data
train_size = int(len(df) * 0.8)
train, test = df[:train_size], df[train_size:]

# Check stationarity
def adf_test(series):
    result = adfuller(series)
    print(f'ADF Statistic: {result[0]:.4f}')
    print(f'p-value: {result[1]:.4f}')
    print(f'Stationary: {"Yes" if result[1] < 0.05 else "No"}')
    return result[1] < 0.05

print("Original Series:")
adf_test(train['Passengers'])

# Apply differencing
train_diff = train['Passengers'].diff().dropna()
print("\nAfter 1st Differencing:")
adf_test(train_diff)

# Fit ARIMA model
model = ARIMA(train['Passengers'], order=(1, 1, 1))
fitted_model = model.fit()
print(f"\n{fitted_model.summary()}")

# Forecast
forecast = fitted_model.forecast(steps=len(test))
test['Forecast'] = forecast.values

# Evaluate
rmse = np.sqrt(mean_squared_error(test['Passengers'], test['Forecast']))
mae = mean_absolute_error(test['Passengers'], test['Forecast'])
mape = np.mean(np.abs((test['Passengers'] - test['Forecast']) / test['Passengers'])) * 100

print(f"\nModel Performance:")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
print(f"MAPE: {mape:.2f}%")

# Visualize
plt.figure(figsize=(12, 6))
plt.plot(train.index, train['Passengers'], label='Train', color='blue')
plt.plot(test.index, test['Passengers'], label='Actual', color='green')
plt.plot(test.index, test['Forecast'], label='Forecast', color='red', linestyle='--')
plt.title('Airline Passenger Demand Forecast')
plt.xlabel('Date')
plt.ylabel('Passengers')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('forecast_results.png', dpi=300)
plt.show()

# Future forecast
future_model = ARIMA(df['Passengers'], order=(1, 1, 1))
future_fitted = future_model.fit()
future_forecast = future_fitted.forecast(steps=12)

print("\nNext 12 Months Forecast:")
for i, val in enumerate(future_forecast, 1):
    print(f"Month {i}: {val:.0f} passengers")
