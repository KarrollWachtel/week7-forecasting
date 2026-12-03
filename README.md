# Week 7: Daily Order Forecasting
#Karroll Wachtel

This program generates the seeded 365-day order-volume series, plots the full
year and its first 30 days, and compares simple baselines with two regression
models on a held-out 65-day test set.

## Run

Install the dependencies and run the program:

```powershell
python -m pip install -r requirements.txt
python forecast.py
```

The terminal reports each model's test-set mean absolute error (MAE), followed
by answers to the interpretation questions. Two plots are displayed: the
full-year series with the train/test split and a separate view of the first
30 days.

## Findings

The full-year chart emphasizes the gradual upward trend; the 30-day view makes
the repeating weekly cycle easier to see. Seasonal naive is the strongest
baseline because it uses the matching weekday from the previous week. A
regression on time alone cannot capture that cycle, while the regression with
weekday indicators can.

With the fixed random seed, MAEs are approximately 28.59 (average), 14.25
(naive), 8.99 (seasonal naive), 14.58 (time regression), and 6.59 (weekday
regression). The last result is close to the irreducible noise MAE: Gaussian
noise with standard deviation 8 has expected absolute error
`8 * sqrt(2 / pi)`, about 6.38 orders.
