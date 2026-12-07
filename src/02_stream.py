"""Step 2: Spark Structured Streaming over out/landing (one JSON file = one day = one micro-batch).
For every day: store labeled/unlabeled rows in the lake, score all rows for fraud alerts,
and from day 7 on retrain a candidate model and promote it only if it passes the gate."""
import datetime as dt, os, time
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, LongType, TimestampType, StringType, IntegerType
from common import OUT, RESULTS, FRAUD, get_spark, norm_text, make_pipeline, score, evaluate

RETRAIN_FROM_DAY, MAX_STREAM_ROWS, DAY1 = 7, 40_000, dt.date(2026, 10, 1)
LAKE = f"{OUT}/lake"
os.makedirs(RESULTS, exist_ok=True)
spark = get_spark("02_stream")

orig_train = spark.read.parquet(f"{OUT}/history/orig_train")
history = orig_train.select("text_norm", "label").cache()
test = spark.read.parquet(f"{OUT}/test/orig_test").cache()
fraud_ids = sorted(r.label for r in orig_train.filter(F.col("label_text").isin(FRAUD)).select("label").distinct().collect())

# model v1: trained on the labeled history only
t = time.time()
model = make_pipeline().fit(history)
state = {"model": model, "version": 1, "metrics": evaluate(model, test, fraud_ids)}
print(f"v1 trained in {time.time()-t:.0f}s, test metrics {state['metrics']}", flush=True)
gate_rows, batch_rows = [], []


def process(batch, batch_id):
    t0 = time.time()
    batch = norm_text(batch).withColumn("date", F.to_date("received")).persist()
    day = batch.select("date").first().date
    day_num = (day - DAY1).days + 1

    # a) the lake: labeled and unlabeled rows kept apart, partitioned by date
    labeled = batch.filter(F.col("label").isNotNull())
    labeled.write.mode("append").partitionBy("date").parquet(f"{LAKE}/labeled")
    batch.filter(F.col("label").isNull()).write.mode("append").partitionBy("date").parquet(f"{LAKE}/unlabeled")

    # b) score every message with the model that is live today
    (score(state["model"], batch, fraud_ids)
     .select("msg_id", "received", "date", "source", F.col("label").isNotNull().alias("is_labeled"),
             "prediction", "max_prob", "fraud_score", "alert", F.lit(state["version"]).alias("model_version"))
     .write.mode("append").partitionBy("date").parquet(f"{LAKE}/predictions"))

    # c) from day 7: candidate = history + all labeled stream rows so far (capped), then the gate
    retrained = False
    if day_num >= RETRAIN_FROM_DAY:
        stream_lab = norm_text(spark.read.parquet(f"{LAKE}/labeled")).select("text_norm", "label")
        n_lab = stream_lab.count()
        if n_lab > MAX_STREAM_ROWS:
            stream_lab = stream_lab.orderBy(F.rand(seed=day_num)).limit(MAX_STREAM_ROWS)
        train = history.unionByName(stream_lab).cache()
        cand = make_pipeline().fit(train)
        train.unpersist()
        cur_m, cand_m = state["metrics"], evaluate(cand, test, fraud_ids)
        promote = cand_m["accuracy"] >= cur_m["accuracy"] and cand_m["fraud_recall"] >= cur_m["fraud_recall"]
        gate_rows.append({"day": day_num, "date": str(day), "stream_labeled_total": n_lab,
                          "stream_rows_used": min(n_lab, MAX_STREAM_ROWS), "current_version": state["version"],
                          **{f"current_{k}": v for k, v in cur_m.items()},
                          **{f"candidate_{k}": v for k, v in cand_m.items()}, "promoted": promote})
        pd.DataFrame(gate_rows).to_csv(f"{RESULTS}/model_gate.csv", index=False)
        if promote:
            state.update(model=cand, version=state["version"] + 1, metrics=cand_m)
        retrained = True
        print(f"  gate day {day_num}: current {cur_m} vs candidate {cand_m} -> promote={promote}", flush=True)

    n, n_l = batch.count(), labeled.count()
    batch.unpersist()
    batch_rows.append({"batch_id": batch_id, "date": str(day), "rows": n, "labeled_rows": n_l,
                       "retrained": retrained, "seconds": round(time.time() - t0, 1)})
    pd.DataFrame(batch_rows).to_csv(f"{RESULTS}/stream_batches.csv", index=False)
    print(f"batch {batch_id} ({day}): {n} rows, {n_l} labeled, {time.time()-t0:.0f}s", flush=True)


schema = StructType([StructField("msg_id", LongType()), StructField("received", TimestampType()),
                     StructField("text", StringType()), StructField("source", StringType()),
                     StructField("label", IntegerType()), StructField("label_text", StringType())])
stream = spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).json(f"{OUT}/landing")
(stream.writeStream.foreachBatch(process)
 .option("checkpointLocation", f"{OUT}/checkpoint")
 .trigger(availableNow=True).start().awaitTermination())
print("final live model: v%d %s" % (state["version"], state["metrics"]))
