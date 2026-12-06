import pytest

from src.kmeans import load_points
from src.spark_utils import get_spark


@pytest.fixture(scope="session")
def spark():
    s = get_spark("tests", cores=2, memory="1g", shuffle_partitions=4)
    yield s
    s.stop()


@pytest.fixture
def make_points(spark):
    made = []

    def _make(X, parts=4):
        rows = [(i, [float(v) for v in x]) for i, x in enumerate(X)]
        df = spark.createDataFrame(rows, "id long, features array<double>")
        p = load_points(df, parts)
        made.append(p)
        return p

    yield _make
    for p in made:
        p.unpersist()
