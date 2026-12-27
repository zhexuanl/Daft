"""Which plan shapes hand a Python function the wrong column, on a released Daft."""

import os
from collections.abc import Iterator

import daft
from daft import DataType, Series, col
from daft.functions import monotonically_increasing_id, to_struct, when


@daft.func
def same(value: int) -> int:
    return value


@daft.func
def times(value: int, k: int) -> int:
    return value * k


@daft.func
def shout(text: str) -> str:
    return text.upper()


@daft.func.batch(return_dtype=DataType.int64())
def same_batch(values: Series) -> Series:
    return values


@daft.func
async def same_async(value: int) -> int:
    return value


@daft.func(max_retries=2, on_error="ignore")
def same_retry(value: int) -> int:
    return value


@daft.func
def same_gen(value: int) -> Iterator[int]:
    yield value


@daft.func
def of_struct(row: dict) -> int:
    return row["x"]


@daft.cls
class Same:
    def __call__(self, value: int) -> int:
        return value


@daft.func(return_dtype=DataType.struct({"a": DataType.int64(), "b": DataType.int64()}), unnest=True)
def pair(value: int):
    return {"a": value, "b": value}


def frame():
    return daft.from_pydict({"x": [1, 2, 3], "y": [4, 5, 6], "l": [[1], [2], [3]]})


def names():
    return daft.from_pydict({"first": ["ada"], "last": ["lovelace"]})


OLD = [1, 2, 3]
NEW = [101, 102, 103]
new_x = col("x") + 100


def overwrite(fn):
    return lambda: frame().select(fn(col("x")).alias("r"), new_x.alias("x"))


def sql():
    daft.attach_function(same, "same")
    df = frame()
    return daft.sql("SELECT same(x) AS r, x + 100 AS x FROM df", df=df)


def two_fns(expr):
    return lambda: frame().select(expr.alias("r"))


f = times(col("x"), 10)
g = times(col("x"), 1000)
SUM = [1011, 2021, 3031]


def full_name(fix_a=False, fix_b=False, drop=True):
    df = names().with_column("a", shout(col("first")))
    if fix_a:
        df = df.with_column("a", col("a").fill_null(col("a")))
    df = df.with_column("b", shout(col("last")))
    if fix_b:
        df = df.with_column("b", col("b").fill_null(col("b")))
    df = df.with_column("full", col("a") + " " + col("b"))
    return df.select("full") if drop else df.select("a", "b", "full")


def numbers():
    return (
        frame()
        .with_column("a", times(col("x"), 1))
        .with_column("b", times(col("x"), 1000))
        .with_column("r", col("a") + col("b"))
        .exclude("a", "b", "x", "y", "l")
    )


def user_column(internal):
    def build():
        df = daft.from_pydict({"x": [1, 2, 3], internal: [7, 8, 9]})
        return df.select((same(col("x") + 1) if "Root" in internal else same(col("x")) + 1).alias("r"), col(internal))

    return build


BIG = [1001, 2002, 3003]
FULL = ["ADA LOVELACE"]
CASES = [
    # name, plan, expected (only the named columns are compared)
    ("select", overwrite(same), {"r": OLD, "x": NEW}),
    ("with_column", lambda: frame().with_column("r", same(col("x"))).with_column("x", new_x), {"r": OLD}),
    ("with_columns", lambda: frame().with_columns({"r": same(col("x")), "x": new_x}), {"r": OLD}),
    ("sql", sql, {"r": OLD}),
    ("batch", overwrite(same_batch), {"r": OLD}),
    ("async", overwrite(same_async), {"r": OLD}),
    ("class", overwrite(Same()), {"r": OLD}),
    ("retries", overwrite(same_retry), {"r": OLD}),
    ("generator", overwrite(same_gen), {"r": OLD}),
    ("renamed argument", overwrite(lambda c: same(c.alias("z"))), {"r": OLD}),
    ("computed argument x+1", overwrite(lambda c: same(c + 1)), {"r": [2, 3, 4]}),
    ("no-op cast argument", overwrite(lambda c: same(c.cast(DataType.int64()))), {"r": OLD}),
    ("to_struct argument", overwrite(lambda c: of_struct(to_struct(c))), {"r": OLD}),
    ("function in function", overwrite(lambda c: same(same(c))), {"r": OLD}),
    ("expression over function", lambda: frame().select(same(col("x")).alias("r"), (same(col("x")) + 100).alias("x")), {"r": OLD}),
    ("monotonic id overwrites", lambda: frame().select(same(col("x")).alias("r"), monotonically_increasing_id().alias("x")), {"r": OLD}),
    ("monotonic id as argument", lambda: frame().select(same(monotonically_increasing_id()).alias("x"), col("x").alias("r")), {"r": OLD}),
    ("earlier function writes", lambda: frame().select(same(col("y")).alias("x"), same(col("x")).alias("r")), {"r": OLD}),
    ("later function writes", lambda: frame().select(same(col("x")).alias("r"), same(col("y")).alias("x")), {"r": OLD}),
    ("swap", lambda: frame().select(same(col("x")).alias("y"), same(col("y")).alias("x")), {"y": OLD, "x": [4, 5, 6]}),
    ("overwriter dropped later", lambda: overwrite(same)().select("r"), {"r": OLD}),
    ("function column dropped later", lambda: overwrite(same)().exclude("r"), {"x": NEW}),
    ("filter, then overwrite", lambda: frame().where(same(col("x")) > 1).with_column("x", new_x), {"x": [102, 103]}),
    ("coalesce(function)", lambda: frame().select(daft.functions.coalesce(same(col("x")), daft.lit(0)).alias("r"), new_x.alias("x")), {"r": OLD}),
    ("unnest", lambda: frame().select(pair(col("x")), new_x.alias("x")), {"a": OLD}),
    ("function inside list.map", lambda: frame().select(daft.functions.list_map(col("l"), same(daft.element())).alias("r"), new_x.alias("x")), {"r": [[1], [2], [3]]}),
    ("list.map beside function", lambda: frame().select(to_struct(daft.functions.list_map(col("l"), daft.element() + 1), col("y"), same(col("x"))).alias("r"), col("x")), {"x": OLD}),
    ("workaround: rename later", lambda: frame().select(same(col("x")).alias("r"), new_x.alias("t")).with_column_renamed("t", "x"), {"r": OLD}),
    ("workaround: collect between", lambda: frame().with_column("r", same(col("x"))).collect().with_column("x", new_x), {"r": OLD}),
    # two calls in one expression
    ("f + g", two_fns(f + g), {"r": [1010, 2020, 3030]}),
    ("(f + 1) + g", two_fns((f + 1) + g), {"r": SUM}),
    ("f.alias + g.alias", two_fns(f.alias("a") + g.alias("b")), {"r": [1010, 2020, 3030]}),
    ("when(f > 15, g)", two_fns(when(f > 15, g).otherwise(0)), {"r": [0, 2000, 3000]}),
    ("same call twice", two_fns((same(col("x")) + 1) + same(col("x"))), {"r": [3, 5, 7]}),
    ("to_struct(f, g)", two_fns(to_struct(f.alias("a"), g.alias("b"))), {"r": [{"a": 10, "b": 1000}, {"a": 20, "b": 2000}, {"a": 30, "b": 3000}]}),
    ("function of (f + 1) + g", two_fns(same((f + 1) + g)), {"r": SUM}),
    ("one filter", lambda: frame().where((f > 15) & (g < 2500)), {"x": [2]}),
    ("two filters", lambda: frame().where(f > 15).where(g < 2500), {"x": [2]}),
    ("sql (f + 1) + g", lambda: (daft.attach_function(times, "times"), daft.sql("SELECT times(x, 10) + 1 + times(x, 1000) AS r FROM df", df=frame()))[1], {"r": SUM}),
    ("with_column chain, inputs dropped", full_name, {"full": FULL}),
    ("with_column chain, inputs kept", lambda: full_name(drop=False), {"full": FULL}),
    ("numbers chain, inputs dropped", numbers, {"r": BIG}),
    ("workaround: fill_null both", lambda: full_name(True, True), {"full": FULL}),
    ("workaround: fill_null first only", lambda: full_name(True, False), {"full": FULL}),
    ("workaround: fill_null second only", lambda: full_name(False, True), {"full": FULL}),
    ("workaround: collect", lambda: names().with_column("a", shout(col("first"))).with_column("b", shout(col("last"))).collect().select((col("a") + " " + col("b")).alias("full")), {"full": FULL}),
    ("workaround: to_struct arguments", two_fns((of_struct(to_struct(col("x"))) + 1) + of_struct(to_struct(col("y").alias("x")))), {"r": [6, 8, 10]}),
    # a column of the user's own with a name the rule makes up
    ("user column __TruncateRootUDF_0-0-0__", user_column("__TruncateRootUDF_0-0-0__"), {"r": [2, 3, 4], "__TruncateRootUDF_0-0-0__": [7, 8, 9]}),
    ("user column __TruncateAnyUDFChildren_0-0-0__", user_column("__TruncateAnyUDFChildren_0-0-0__"), {"r": [2, 3, 4], "__TruncateAnyUDFChildren_0-0-0__": [7, 8, 9]}),
]

print("daft", daft.__version__, os.environ.get("DAFT_RUNNER"))
for name, plan, expected in CASES:
    try:
        out = plan().to_pydict()
        got = {k: out.get(k) for k in expected}
        verdict = "right" if got == expected else f"WRONG {got}"
    except BaseException as e:  # a Rust panic is not an Exception
        verdict = "ERROR " + " ".join(str(e).split())[:200]
    print(f"SHAPE | {name} | {verdict}")
