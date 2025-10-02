# /app/src/pipelines/bronze_ingest.py
import sys, json, time
from pathlib import Path
import yaml
from pyspark.sql import SparkSession, functions as F, types as T
from pyspark.sql.functions import current_timestamp

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_spark(app_name: str, master: str, extra_conf: dict | None = None) -> SparkSession:
    b = (SparkSession.builder.master(master)
         .appName(app_name)
         .config("spark.sql.session.timeZone", "UTC")
         .config("spark.sql.shuffle.partitions", "200")
         .config("spark.sql.adaptive.enabled", "true"))
    if extra_conf:
        for k, v in extra_conf.items():
            b = b.config(k, v)
    return b.getOrCreate()

def read_csv(spark: SparkSession, path: str):
    schema = T.StructType([
        T.StructField("step", T.IntegerType(), False),
        T.StructField("type", T.StringType(), False),
        T.StructField("amount", T.DoubleType(), False),
        T.StructField("nameOrig", T.StringType(), False),
        T.StructField("oldbalanceOrg", T.DoubleType(), False),
        T.StructField("newbalanceOrig", T.DoubleType(), False),
        T.StructField("nameDest", T.StringType(), False),
        T.StructField("oldbalanceDest", T.DoubleType(), False),
        T.StructField("newbalanceDest", T.DoubleType(), False),
        T.StructField("isFraud", T.IntegerType(), False),
        T.StructField("isFlaggedFraud", T.IntegerType(), False),
    ])
    return (spark.read
            .option("header", True)
            .schema(schema)
            .csv(path))

def apply_basic_dq(df, cfg: dict):
    dq = cfg.get("data_quality", {})
    valid_types = set(dq.get("valid_transaction_types", []))

    # Null kontrolleri
    required_cols = ["step", "type", "amount"]
    for c in required_cols:
        df = df.filter(F.col(c).isNotNull())

    # Domain min/max
    dom = dq.get("domain_rules", {})
    if "amount" in dom:
        df = df.filter((F.col("amount") >= float(dom["amount"]["min"])) &
                       (F.col("amount") <= float(dom["amount"]["max"])))

    if "balance_orig" in dom:
        df = df.filter((F.col("oldbalanceOrg") >= float(dom["balance_orig"]["min"])) &
                       (F.col("oldbalanceOrg") <= float(dom["balance_orig"]["max"])))

    if "balance_dest" in dom:
        df = df.filter((F.col("oldbalanceDest") >= float(dom["balance_dest"]["min"])) &
                       (F.col("oldbalanceDest") <= float(dom["balance_dest"]["max"])))

    if "step" in dom:
        df = df.filter((F.col("step") >= int(dom["step"]["min"])) &
                       (F.col("step") <= int(dom["step"]["max"])))

    if valid_types:
        df = df.filter(F.col("type").isin(list(valid_types)))

    return df

def write_partitioned(df, out_path: str, partition_col: str, mode: str = "overwrite"):
    (df.write
       .mode(mode)
       .partitionBy(partition_col)
       .parquet(out_path))

def main():
    args = sys.argv[1:]
    cfg_path = "/config/config.yaml"
    for i, a in enumerate(args):
        if a == "--config" and i + 1 < len(args):
            cfg_path = args[i+1]

    cfg = load_config(cfg_path)
    data_cfg = cfg["data"]
    spark_cfg = cfg["spark"]
    part_cfg = cfg.get("partitioning", {})

    input_csv = data_cfg["input_csv"]
    bronze_path = data_cfg["lake"]["bronze"]
    partition_col = part_cfg.get("primary_column", "step")

    spark = build_spark(
        app_name=spark_cfg.get("app_name", "FraudDetectionETL-Bronze"),
        master=spark_cfg.get("master", "local[*]"),
        extra_conf=spark_cfg.get("conf", {})
    )
    spark.sparkContext.setLogLevel("WARN")

    t0 = time.time()
    print(f"[INFO] Reading CSV from {input_csv}")
    df = read_csv(spark, input_csv)
    input_rows = df.count()
    print(f"[INFO] Input rows: {input_rows:,}")

    print("[INFO] Applying basic data quality rules...")
    bronze_df = apply_basic_dq(df, cfg)
    out_rows = bronze_df.count()
    print(f"[INFO] After DQ: {out_rows:,}")

    bronze_df = bronze_df.withColumn("bronze_ingestion_timestamp", current_timestamp())

    print(f"[INFO] Writing bronze to {bronze_path} partitioned by {partition_col} ...")
    write_partitioned(bronze_df, bronze_path, partition_col)

    dur = time.time() - t0
    print(json.dumps({
        "stage": "bronze_ingest",
        "input_rows": int(input_rows),
        "output_rows": int(out_rows),
        "partition_by": partition_col,
        "output_path": bronze_path,
        "duration_sec": round(dur, 2)
    }, ensure_ascii=False))
    print("[SUCCESS] Bronze ingest completed.")

if __name__ == "__main__":
    main()
