"""Step 1: simulate new OLTP traffic from the synthetic rows.
Each message gets a random `received` time in a 14-day window, 70% of labels are hidden,
and the stream is dropped into out/landing/ as one JSON file per day, in date order."""
import glob, os, shutil, time
from pyspark.sql import functions as F
from common import SRC, OUT, get_spark, norm_text

DAYS, START, HIDE = 14, "2026-10-01 00:00:00", 0.70
t0 = time.time()
spark = get_spark("01_make_stream")
df = (spark.read.option("header", True).option("multiLine", True).option("escape", '"').csv(SRC)
      .withColumn("label", F.col("label").cast("int")))

# history (labeled) and fixed test set: the real Banking77 messages
norm_text(df.filter("source='orig_train'")).write.mode("overwrite").parquet(f"{OUT}/history/orig_train")
norm_text(df.filter("source='orig_test'")).write.mode("overwrite").parquet(f"{OUT}/test/orig_test")

# synthetic rows -> simulated stream with a timestamp and partial labels
start = F.unix_timestamp(F.lit(START))
syn = (df.filter("source LIKE 'synthetic%'")
       .withColumn("msg_id", F.monotonically_increasing_id())
       .withColumn("received", F.timestamp_seconds(start + (F.rand(seed=1) * DAYS * 86400).cast("long")))
       .withColumn("date", F.to_date("received"))
       .withColumn("is_labeled", F.rand(seed=2) >= HIDE))
syn.write.mode("overwrite").partitionBy("date").parquet(f"{OUT}/staging")   # written once -> fixed randomness
syn = spark.read.parquet(f"{OUT}/staging")

# answer key: the true label of every stream message
syn.select("msg_id", "date", "label", "label_text").write.mode("overwrite").parquet(f"{OUT}/truth")

# what the bank actually sees: label is null unless the message was manually labeled
landing = syn.select("msg_id", "received", "text", "source",
                     F.when(F.col("is_labeled"), F.col("label")).alias("label"),
                     F.when(F.col("is_labeled"), F.col("label_text")).alias("label_text"), "date")
os.makedirs(f"{OUT}/landing", exist_ok=True)
for d in sorted(r.date for r in syn.select("date").distinct().collect()):
    tmp = f"{OUT}/tmp_day"
    landing.filter(F.col("date") == d).drop("date").coalesce(1).write.mode("overwrite").json(tmp)
    shutil.move(glob.glob(f"{tmp}/part-*.json")[0], f"{OUT}/landing/{d}.json")
    print("wrote day", d, flush=True)
shutil.rmtree(f"{OUT}/tmp_day", ignore_errors=True)

n = syn.groupBy().agg(F.count("*").alias("n"), F.avg(F.col("is_labeled").cast("int")).alias("lab")).first()
print(f"stream rows={n.n} labeled share={n.lab:.3f}  done in {time.time()-t0:.0f}s")
