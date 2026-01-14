from typing import Tuple
import polars as pl
from sklearn import impute


def get_data() -> pl.DataFrame:

    return pl.read_csv(
        "data/global_climate_energy_2020_2024.csv", schema_overrides={"date": pl.Date}
    )


def get_avg_tempurature_estimates(data: pl.DataFrame) -> pl.DataFrame:

    estimated_data: pl.DataFrame = (
        data.select(
            pl.col("date"),
            pl.col("country"),
            pl.col("date")
            .dt.month_start()
            .dt.offset_by("-1d")
            .alias("last_day_previous_month"),
            pl.col("date")
            .dt.month_end()
            .dt.offset_by("1d")
            .alias("first_day_next_month"),
        )
        .join(
            data.select(
                pl.col("date"),
                pl.col("country"),
                pl.col("avg_temperature").alias("avg_tempurature_previous_month"),
            ),
            left_on=[pl.col("last_day_previous_month"), pl.col("country")],
            right_on=[pl.col("date"), pl.col("country")],
            how="left",
        )
        .join(
            data.select(
                pl.col("date"),
                pl.col("country"),
                pl.col("avg_temperature").alias("avg_tempurature_next_month"),
            ),
            left_on=[pl.col("first_day_next_month"), pl.col("country")],
            right_on=[pl.col("date"), pl.col("country")],
            how="left",
        )
        .with_columns(
            (pl.col("first_day_next_month") - pl.col("last_day_previous_month")).alias(
                "days_between"
            ),
            (
                pl.col("avg_tempurature_next_month")
                - pl.col("avg_tempurature_previous_month")
            ).alias("temp_difference"),
        )
        .with_columns(
            (
                pl.col("temp_difference")
                / (pl.col("days_between") / (1000000 * 60 * 60 * 24)).cast(pl.Float16())
            ).alias("temp_change_per_day")
        )
        .with_columns(
            (
                pl.col("avg_tempurature_previous_month")
                + pl.col("temp_change_per_day") * pl.col("date").dt.day()
            ).alias("estimated_avg_temperature")
        )
        .filter(pl.col("date").dt.month().is_in([6, 12]))
        .select(pl.col("date"), pl.col("country"), pl.col("estimated_avg_temperature"))
    )
    imputer = impute.KNNImputer(n_neighbors=3)
    pivoted_estimated_temps_df = (
        estimated_data.with_columns(
            [
                pl.col("date").dt.year().alias("year"),
                pl.col("date").dt.month().alias("month"),
            ]
        )
        .drop("date")
        .to_dummies(["country", "month"])
    )
    imputed_array = imputer.fit_transform(pivoted_estimated_temps_df.to_numpy())

    return estimated_data.drop("estimated_avg_temperature").hstack(
        pl.DataFrame(imputed_array, schema=pivoted_estimated_temps_df.schema).select(
            "estimated_avg_temperature"
        )
    )


def process_data(df: pl.DataFrame) -> pl.DataFrame:

    def min_max_scale(col: pl.Expr) -> pl.Expr:
        col_min: pl.Expr = col.min()
        col_max: pl.Expr = col.max()

        return (col - col_min) / (col_max - col_min)

    avg_temperature_estimates: pl.DataFrame = get_avg_tempurature_estimates(df)
    processed_data: pl.DataFrame = (
        df.join(
            avg_temperature_estimates,
            on=["country", "date"],
            how="left",
        )
        .with_columns(
            [
                pl.coalesce(
                [pl.col("estimated_avg_temperature"), pl.col("avg_temperature")]
            ).alias("avg_temperature"),
            pl.col('energy_consumption').mul(pl.col('renewable_share')).alias('renewable_consumption')
            
            ]
        )
        .drop(["estimated_avg_temperature", 'renewable_share'])
        .with_columns(
            [
                min_max_scale(pl.col("date").dt.year()).alias("year"),
                pl.col("date").dt.month().alias("month"),
                *[
                    min_max_scale(pl.col(column)).alias(f"{column}")
                    for column in df.columns
                    if column
                    in [
                        "avg_temperature",
                        "date",
                        "humidity",
                        "co2_emission",
                        "renewable_consumption",
                        "urban_population",
                        "industrial_activity_index",
                        "energy_price",
                    ]
                ],
            ]
        )
        .drop(["date"])
        .to_dummies(["country", "month"], drop_first=True)
    )

    return processed_data
