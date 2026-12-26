from __future__ import annotations

import random
import statistics

import pandas as pd
import pytest

import daft
from daft import Window, col, lit
from tests.conftest import assert_df_equals


def test_partition_order_by_literal():
    """Test window functions with ORDER BY literal."""
    df = daft.from_pydict({"a": [1, 1, 1, 2], "b": [3, 3, 4, 4]})

    res = df.with_column("c", col("a").count(mode="all").over(Window().partition_by("a", "b").order_by(lit(1))))

    assert res.sort(["a", "b"]).to_pydict() == {"a": [1, 1, 1, 2], "b": [3, 3, 4, 4], "c": [2, 2, 1, 1]}


def test_partition_order_by_agg(make_df):
    """Test partition by + order by + agg functions."""
    random.seed(70)

    data = []
    expected_data = []

    for category in ["A", "B", "C"]:
        values = [random.randint(1, 100) for _ in range(10)]

        for ts, value in enumerate(values):
            data.append({"category": category, "ts": ts, "value": value})

            expected_data.append({"category": category, "ts": ts, "value": value, "part_sum": sum(values[: ts + 1])})

    df = make_df(data)

    window_spec = Window().partition_by("category").order_by("ts", desc=False)

    result = df.select(
        col("category"), col("ts"), col("value"), col("value").sum().over(window_spec).alias("part_sum")
    ).collect()

    assert_df_equals(result.to_pandas(), pd.DataFrame(expected_data), sort_key=["category", "ts"], check_dtype=False)


def test_partition_order_by_agg_default_window(make_df):
    """Test partition by + order by + agg functions without explicit window bounds."""
    random.seed(71)

    data = []
    expected_data = []

    for category in ["A", "B"]:
        values = [random.randint(1, 100) for _ in range(10)]

        for ts, value in enumerate(values):
            data.append({"category": category, "ts": ts, "value": value})

            so_far = values[: ts + 1]
            expected_data.append(
                {
                    "category": category,
                    "ts": ts,
                    "value": value,
                    "part_sum": sum(so_far),
                    "part_min": min(so_far),
                    "part_max": max(so_far),
                    "part_count": len(so_far),
                    "part_avg": sum(so_far) / len(so_far),
                }
            )

    df = make_df(data)

    window_spec = Window().partition_by("category").order_by("ts", desc=False)

    result = df.select(
        col("category"),
        col("ts"),
        col("value"),
        col("value").sum().over(window_spec).alias("part_sum"),
        col("value").min().over(window_spec).alias("part_min"),
        col("value").max().over(window_spec).alias("part_max"),
        col("value").count().over(window_spec).alias("part_count"),
        col("value").mean().over(window_spec).alias("part_avg"),
    ).collect()

    assert_df_equals(result.to_pandas(), pd.DataFrame(expected_data), sort_key=["category", "ts"], check_dtype=False)


def test_partition_order_by_agg_desc(make_df):
    """Test partition by + order by + agg functions with descending order."""
    random.seed(72)

    data = []
    expected_data = []

    for category in ["A", "B", "C"]:
        values = [random.randint(1, 100) for _ in range(10)]

        for ts, value in enumerate(values):
            data.append({"category": category, "ts": ts, "value": value})
            so_far = values[ts:]  # the order is descending
            expected_data.append(
                {
                    "category": category,
                    "ts": ts,
                    "value": value,
                    "part_sum": sum(so_far),
                    "part_min": min(so_far),
                    "part_max": max(so_far),
                    "part_count": len(so_far),
                    "part_avg": sum(so_far) / len(so_far),
                }
            )

    df = make_df(data)

    window_spec = Window().partition_by("category").order_by("ts", desc=True)

    result = df.select(
        col("category"),
        col("ts"),
        col("value"),
        col("value").sum().over(window_spec).alias("part_sum"),
        col("value").min().over(window_spec).alias("part_min"),
        col("value").max().over(window_spec).alias("part_max"),
        col("value").count().over(window_spec).alias("part_count"),
        col("value").mean().over(window_spec).alias("part_avg"),
    ).collect()

    assert_df_equals(result.to_pandas(), pd.DataFrame(expected_data), sort_key=["category", "ts"], check_dtype=False)


def test_partition_order_by_agg_with_nulls(make_df):
    """Test partition by + order by + agg functions with null values."""
    random.seed(73)

    data = []
    expected_data = []

    for category in ["A", "B"]:
        values = []
        for _ in range(10):
            if random.random() < 0.3:
                values.append(None)
            else:
                values.append(random.randint(1, 100))

        for ts, value in enumerate(values):
            data.append({"category": category, "ts": ts, "value": value})

            so_far = [v for v in values[: ts + 1] if v is not None]
            expected_data.append(
                {
                    "category": category,
                    "ts": ts,
                    "value": value,
                    "part_sum": sum(so_far) if so_far else None,
                    "part_min": min(so_far) if so_far else None,
                    "part_max": max(so_far) if so_far else None,
                    "part_count": ts + 1,
                    "part_valid_count": len(so_far),
                    "part_avg": sum(so_far) / len(so_far) if so_far else None,
                }
            )

    df = make_df(data)

    window_spec = Window().partition_by("category").order_by("ts", desc=False)

    result = df.select(
        col("category"),
        col("ts"),
        col("value"),
        col("value").sum().over(window_spec).alias("part_sum"),
        col("value").min().over(window_spec).alias("part_min"),
        col("value").max().over(window_spec).alias("part_max"),
        col("value").count("all").over(window_spec).alias("part_count"),
        col("value").count("valid").over(window_spec).alias("part_valid_count"),
        col("value").mean().over(window_spec).alias("part_avg"),
    ).collect()

    assert_df_equals(result.to_pandas(), pd.DataFrame(expected_data), sort_key=["category", "ts"], check_dtype=False)


def test_partition_order_by_agg_before_offset(make_df):
    """Test that an Agg window expression followed by an Offset on the same window spec works.

    Regression test: when Agg (sum/mean/etc.) comes before Offset (lag/lead) on the same
    window spec, a SchemaMismatch error was raised due to the Agg branch using append_column
    with the full output schema instead of union.

    Input (partition "a", ordered by time):
        | contestant | time | chocolates |
        |------------|------|------------|
        | a          | 1    | 10         |
        | a          | 2    | 20         |

    Expected output:
        | contestant | time | chocolates | total | prev |
        |------------|------|------------|-------|------|
        | a          | 1    | 10         | 10    | 0    |  <- sum so far=10, no prev row so default=0
        | a          | 2    | 20         | 30    | 10   |  <- sum so far=30, prev row's chocolates=10
    """
    data = [
        {"contestant": "a", "time": 1, "chocolates": 10},
        {"contestant": "a", "time": 2, "chocolates": 20},
    ]
    expected_data = [
        {"contestant": "a", "time": 1, "chocolates": 10, "total": 10, "prev": 0},
        {"contestant": "a", "time": 2, "chocolates": 20, "total": 30, "prev": 10},
    ]

    df = make_df(data)
    window = Window().partition_by("contestant").order_by("time", desc=False)

    result = df.select(
        col("contestant"),
        col("time"),
        col("chocolates"),
        col("chocolates").sum().over(window).alias("total"),
        col("chocolates").lag(1, default=0).over(window).alias("prev"),
    ).collect()

    assert_df_equals(
        result.to_pandas(), pd.DataFrame(expected_data), sort_key=["contestant", "time"], check_dtype=False
    )


@pytest.mark.parametrize("desc", [False, True])
def test_default_window_gives_rows_that_tie_the_same_value(desc):
    """Without a frame, a window ends at the current row and every row that ties with it."""
    df = daft.from_pydict(
        {
            "g": ["a"] * 5 + ["b"],
            "o": [1, 2, 2, 3, None, 1],
            "v": [5, 1, 4, 1, 9, None],
        }
    )
    window = Window().partition_by("g").order_by("o", desc=desc)
    aggregates = ["sum", "count", "mean", "min", "max", "count_distinct", "stddev"]

    result = df.select("g", "o", *[getattr(col("v"), name)().over(window).alias(name) for name in aggregates])

    # Nulls sort last ascending and first descending, as in Daft's sort.
    order = [None, 3, 2, 1] if desc else [1, 2, 3, None]
    values = {1: [5], 2: [1, 4], 3: [1], None: [9]}
    expected = []
    for i, o in enumerate(order):
        so_far = [v for peer in order[: i + 1] for v in values[peer]]
        for _ in values[o]:
            expected.append(
                (
                    "a",
                    o,
                    sum(so_far),
                    len(so_far),
                    statistics.fmean(so_far),
                    min(so_far),
                    max(so_far),
                    len(set(so_far)),
                    statistics.pstdev(so_far),
                )
            )
    expected.append(("b", 1, None, 0, None, None, None, 0, None))

    rows = result.sort(["g", "o"], desc=[False, desc]).to_pydict()
    assert list(zip(*rows.values())) == [pytest.approx(row) for row in expected]


def test_default_window_in_sql():
    df = daft.from_pydict({"g": ["a", "a", "a"], "o": [1, 2, 3], "v": [1, 2, 3]})

    result = daft.sql("SELECT o, sum(v) OVER (PARTITION BY g ORDER BY o) AS s FROM df ORDER BY o", df=df)

    assert result.to_pydict() == {"o": [1, 2, 3], "s": [1, 3, 6]}
