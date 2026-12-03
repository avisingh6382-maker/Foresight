import pandas as pd


def forecast_monthly_spending(
    monthly_spending,
    periods=1
):
    """
    Forecast monthly spending using the Naive benchmark.

    Parameters
    ----------
    monthly_spending : pandas.Series
        Historical monthly spending values.
        Index should contain monthly Period values or dates.

    periods : int
        Number of future months to forecast.

    Returns
    -------
    pandas.DataFrame
        Forecast values indexed by future months.

    Notes
    -----
    Naive forecasting repeats the latest observed monthly
    spending value for each future month.

    This is a baseline method, not a model that learns
    spending behaviour or predicts unusual events.
    """

    if not isinstance(monthly_spending, pd.Series):
        raise TypeError(
            "monthly_spending must be a pandas Series."
        )

    if periods < 1:
        raise ValueError(
            "periods must be at least 1."
        )

    historical = monthly_spending.dropna().sort_index()

    if historical.empty:
        raise ValueError(
            "No valid historical spending observations."
        )

    last_value = float(historical.iloc[-1])

    if last_value < 0:
        raise ValueError(
            "Historical spending cannot be negative."
        )

    last_index = historical.index[-1]

    if isinstance(last_index, pd.Period):
        future_index = pd.period_range(
            start=last_index + 1,
            periods=periods,
            freq="M"
        )
    else:
        last_month = pd.Timestamp(last_index).to_period("M")

        future_index = pd.period_range(
            start=last_month + 1,
            periods=periods,
            freq="M"
        )

    forecast = pd.DataFrame(
        {
            "Forecast_Spending": [
                last_value
            ] * periods
        },
        index=future_index
    )

    forecast.index.name = "Month"

    return forecast
