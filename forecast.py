import numpy as np
import matplotlib.pyplot as plt


DAYS = 365
SPLIT = 300


def make_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    day = np.arange(DAYS)
    trend = 100 + 0.15 * day
    weekly = 20 * np.sin(2 * np.pi * day / 7)
    noise = rng.normal(0, 8, DAYS)
    return day, trend + weekly + noise


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Return the mean absolute forecast error."""
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def forecast_models(
    day: np.ndarray, volume: np.ndarray
) -> dict[str, np.ndarray]:
    train = volume[:SPLIT]
    test_days = day[SPLIT:]

    predictions = {
        "Average": np.full(len(test_days), np.mean(train)),
        "Naive": volume[SPLIT - 1 : -1],
        "Seasonal naive": volume[SPLIT - 7 : -7],
    }

    coef = np.polyfit(day[:SPLIT], train, 1)
    predictions["Time regression"] = np.polyval(coef, test_days)

    weekday_features = [
        (day[:SPLIT] % 7 == weekday).astype(float) for weekday in range(7)
    ]
    x_train = np.column_stack([day[:SPLIT], *weekday_features])
    beta, *_ = np.linalg.lstsq(x_train, train, rcond=None)

    test_weekday_features = [
        (test_days % 7 == weekday).astype(float) for weekday in range(7)
    ]
    x_test = np.column_stack([test_days, *test_weekday_features])
    predictions["Weekday regression"] = x_test @ beta
    return predictions


def plot_data(day: np.ndarray, volume: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(day, volume, linewidth=1)
    ax.axvline(SPLIT, color="tab:red", linestyle="--", label="Train/test split")
    ax.set(title="Daily order volume: full year", xlabel="Day", ylabel="Orders")
    ax.legend()
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(day[:30], volume[:30], marker="o", linewidth=1)
    ax.set(
        title="Daily order volume: first 30 days",
        xlabel="Day",
        ylabel="Orders",
        xticks=day[:30],
    )
    fig.tight_layout()
    plt.show()


def print_report(
    volume: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> None:
    test = volume[SPLIT:]
    print(f"Training days: {SPLIT}; test days: {len(test)}")
    print("\nTest-set MAE (orders):")
    for name, predicted in predictions.items():
        print(f"{name:<20} {mae(test, predicted):.2f}")

    noise_mae = 8 * np.sqrt(2 / np.pi)
    print("\nWhat the plots show:")
    print(
        "The 30-day plot reveals a repeating weekly cycle: volume rises and falls "
        "with the weekday. The full-year scale emphasizes the gradual upward "
        "trend, making those weekly swings less visible."
    )
    print(
        "The last 65 days are held out to measure forecasts on data the models "
        "did not use for fitting; using all 365 days for training would leave "
        "no independent test period."
    )
    print(
        "Seasonal naive wins among the baselines because it carries forward "
        "the same weekday's volume from the prior week, capturing weekly "
        "patterns that the average and one-day naive forecasts miss."
    )
    print(
        "Time regression sees a steady increase over time but has no weekday "
        "feature, so it cannot represent the repeating weekly cycle. The "
        "weekday regression adds that missing information."
    )
    weekday_mae = mae(test, predictions["Weekday regression"])
    print(
        f"Gaussian noise with standard deviation 8 has expected MAE "
        f"{noise_mae:.2f} (about 6 orders). Weekday regression is "
        f"{weekday_mae - noise_mae:.2f} orders above that theoretical floor, "
        "so little room remains for improvement."
    )


def main() -> None:
    day, volume = make_data()
    predictions = forecast_models(day, volume)
    print_report(volume, predictions)
    plot_data(day, volume)


if __name__ == "__main__":
    main()
