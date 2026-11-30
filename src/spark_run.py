import sys, time
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
src, out = sys.argv[1], sys.argv[2]
spark = SparkSession.builder.appName("banking77").config("spark.driver.memory","4g").config("spark.sql.shuffle.partitions","16").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
T={}
def tic(k): T[k]=time.time()
def toc(k): T[k]=round(time.time()-T[k],1); print(k, T[k], "s", flush=True)
tic("read_csv+write_parquet")
df = (spark.read.option("header",True).option("multiLine",True).option("escape",'"').csv(src)
      .withColumn("label", F.col("label").cast("int"))
      .withColumn("text_norm", F.regexp_replace(F.col("text"), "’", "'")))
print("rows", df.count(), "partitions", df.rdd.getNumPartitions())
df.write.mode("overwrite").partitionBy("source").parquet(out+"/raw_parquet")
toc("read_csv+write_parquet")
tic("olap")
p = spark.read.parquet(out+"/raw_parquet"); p.createOrReplaceTempView("msgs")
fraud = "('compromised_card','lost_or_stolen_card','card_payment_not_recognised','cash_withdrawal_not_recognised','lost_or_stolen_phone','direct_debit_payment_not_recognised','declined_card_payment')"
spark.sql(f"""SELECT source, label_text, COUNT(*) n, AVG(size(split(text,' '))) avg_words,
  MAX(CASE WHEN label_text IN {fraud} THEN 1 ELSE 0 END) is_fraud_intent FROM msgs GROUP BY source, label_text""").write.mode("overwrite").parquet(out+"/olap_intent_by_source")
spark.sql(f"SELECT source, AVG(CASE WHEN label_text IN {fraud} THEN 1.0 ELSE 0 END) fraud_share, COUNT(*) n FROM msgs GROUP BY source ORDER BY n DESC").show(truncate=False)
toc("olap")
tok = RegexTokenizer(inputCol="text_norm", outputCol="tok", pattern="[^a-z']+", toLowercase=True)
pipe = Pipeline(stages=[tok, HashingTF(inputCol="tok", outputCol="tf", numFeatures=1<<14), IDF(inputCol="tf", outputCol="features"),
                        LogisticRegression(maxIter=30, regParam=0.001, elasticNetParam=0.0)])
test = p.filter("source='orig_test'").cache()
frl = [r[0] for r in spark.sql(f"SELECT DISTINCT label FROM msgs WHERE label_text IN {fraud}").collect()]
def evaluate(name, train):
    tic("train_"+name); m = pipe.fit(train); toc("train_"+name)
    pr = m.transform(test).select("label","prediction").cache()
    acc = pr.filter("label=prediction").count()/pr.count()
    isf = F.col("label").isin(frl); pf = F.col("prediction").isin(frl)
    tp = pr.filter(isf & pf).count(); fn = pr.filter(isf & ~pf).count(); fp = pr.filter(~isf & pf).count(); tn = pr.filter(~isf & ~pf).count()
    print(f"{name}: n_train={train.count()} acc={acc:.3f} fraud_recall={tp/(tp+fn):.3f} fraud_FPR={fp/(fp+tn):.3f}", flush=True)
evaluate("orig_train", p.filter("source='orig_train'"))
syn = p.filter("source like 'synthetic%'").sample(fraction=0.2, seed=42)
evaluate("synthetic_20pct", syn)
evaluate("orig+synthetic_20pct", syn.unionByName(p.filter("source='orig_train'")))
print(T)
