#!/usr/bin/env python3
"""
Тест производительности форматов через Spark: Parquet, Avro, ORC, CSV.

Запуск:
    python spark_bench.py
"""

import os
import shutil
import time

os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

import pyspark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


N_ROWS = 150_000_000 # ~10 GB в CSV;
OUT_DIR = "spark_data"
FILTER_COUNTRY = "US"

COUNTRIES = ["US", "DE", "FR", "RU", "IN", "BR", "JP", "GB", "CN", "ES"]
EVENT_TYPES = ["click", "view", "purchase", "login", "logout", "scroll", "share"]
DEVICES = ["mobile", "desktop", "tablet"]

_SCALA = "2.13" if int(pyspark.__version__.split(".")[0]) >= 4 else "2.12"
AVRO_PKG = f"org.apache.spark:spark-avro_{_SCALA}:{pyspark.__version__}"


def build_spark():
    return (
        SparkSession.builder
        .appName("format-benchmark")
        .master("local[*]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.jars.packages", AVRO_PKG)
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def make_dataframe(spark, n_rows):
    """Генерирует датасет средствами Spark (распределённо, без pandas)."""

    def pick(values, col):
        # element_at индексируется с 1.
        arr = F.array([F.lit(v) for v in values])
        return F.element_at(arr, (col * len(values)).cast("int") + 1)

    return (
        spark.range(0, n_rows)
        .withColumnRenamed("id", "event_id")
        .withColumn("user_id", (F.rand() * 5_000_000).cast("int"))
        .withColumn("ts", (F.lit(1_700_000_000) + F.rand() * 10_000_000).cast("long"))
        .withColumn("event_type", pick(EVENT_TYPES, F.rand()))
        .withColumn("country", pick(COUNTRIES, F.rand()))
        .withColumn("device", pick(DEVICES, F.rand()))
        .withColumn("value", F.rand() * 1000.0)
        .withColumn("session_id", (F.rand() * 50_000_000).cast("long"))
    )


FORMATS = {
    "parquet": {"compression": "snappy"},
    "avro": {"compression": "snappy"},
    "orc": {"compression": "snappy"},
    "csv": {"header": "true"},
}


def dir_size_mb(path):
    """Суммарный размер part-файлов (без служебных _SUCCESS/.crc)."""
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            if f.endswith(".crc") or f == "_SUCCESS":
                continue
            total += os.path.getsize(os.path.join(root, f))
    return total / (1024 ** 2)


def timeit(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def main():
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR)

    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    # Генерируем один раз в parquet-источник, чтобы стоимость генерации
    # не повторялась для каждого формата.
    source_path = os.path.join(OUT_DIR, "_source")
    make_dataframe(spark, N_ROWS).write.mode("overwrite").parquet(source_path)
    source = spark.read.parquet(source_path)
    print(f"Источник готов: {N_ROWS:,} строк\n")

    results = {}
    for fmt, opts in FORMATS.items():
        path = os.path.join(OUT_DIR, fmt)

        write_sec = timeit(
            lambda: source.write.format(fmt).options(**opts).mode("overwrite").save(path)
        )
        size_mb = dir_size_mb(path)

        # Чтение. Каждый сценарий завершаем действием, иначе Spark ленив.
        df = spark.read.format(fmt).options(**opts).load(path)
        full_sec = timeit(lambda: df.agg(F.sum("value")).collect())
        filter_sec = timeit(lambda: df.filter(F.col("country") == FILTER_COUNTRY).count())
        agg_sec = timeit(lambda: df.groupBy("event_type").agg(F.sum("value")).collect())

        results[fmt] = (size_mb, write_sec, full_sec, filter_sec, agg_sec)
        print(f"{fmt} готов: запись {write_sec:.2f}s, размер {size_mb:.1f} MB")

    # Итоговая таблица
    print("\nформат     размер,MB   запись,s   full,s   filter,s   agg,s")
    print("-" * 60)
    for fmt, (size_mb, write_sec, full_sec, filter_sec, agg_sec) in results.items():
        print(
            f"{fmt:8s} {size_mb:9.2f} {write_sec:10.2f} "
            f"{full_sec:8.2f} {filter_sec:9.2f} {agg_sec:8.2f}"
        )

    spark.stop()


if __name__ == "__main__":
    main()
