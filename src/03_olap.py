"""Step 3: OLAP with Spark SQL over the lake -> one row per day (results/daily_summary.csv).
Alert precision/recall use the answer key (out/truth), which the live system never sees."""
from common import OUT, RESULTS, FRAUD_SQL, get_spark

spark = get_spark("03_olap")
for name in ["labeled", "unlabeled", "predictions"]:
    spark.read.parquet(f"{OUT}/lake/{name}").createOrReplaceTempView(name)
spark.read.parquet(f"{OUT}/truth").createOrReplaceTempView("truth")

daily = spark.sql(f"""
WITH lake AS (SELECT date, 1 AS lab FROM labeled UNION ALL SELECT date, 0 FROM unlabeled),
     lake_day AS (SELECT date, COUNT(*) AS lake_rows, AVG(lab) AS labeled_share FROM lake GROUP BY date),
     scored AS (SELECT p.*, t.label_text IN {FRAUD_SQL} AS is_fraud FROM predictions p JOIN truth t USING (msg_id))
SELECT s.date,
       COUNT(*)                                                     AS messages,
       ROUND(FIRST(l.labeled_share), 4)                             AS labeled_share,
       SUM(CAST(alert AS INT))                                      AS alerts,
       ROUND(AVG(CAST(alert AS INT)), 4)                            AS alert_rate,
       ROUND(AVG(CASE WHEN max_prob < 0.5 THEN 1 ELSE 0 END), 4)    AS low_conf_share,
       ROUND(SUM(CAST(alert AND is_fraud AS INT)) / SUM(CAST(alert AS INT)), 4)    AS alert_precision,
       ROUND(SUM(CAST(alert AND is_fraud AS INT)) / SUM(CAST(is_fraud AS INT)), 4) AS alert_recall,
       MAX(model_version)                                           AS model_version
FROM scored s JOIN lake_day l ON s.date = l.date
GROUP BY s.date ORDER BY s.date""")
daily.show(20, truncate=False)
daily.toPandas().to_csv(f"{RESULTS}/daily_summary.csv", index=False)   # 14 rows -> pandas is fine
