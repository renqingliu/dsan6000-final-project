"""Shared settings used by every step: Spark session, paths, fraud intents, model pipeline."""
from functools import reduce
from operator import add
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.functions import vector_to_array

SRC = "s3a://dsan6000-final/banking77/banking77_expanded.csv"
OUT, RESULTS = "out", "results"
FRAUD = ["compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone", "card_payment_not_recognised",
         "cash_withdrawal_not_recognised", "direct_debit_payment_not_recognised", "declined_card_payment"]
FRAUD_SQL = "(" + ",".join(f"'{x}'" for x in FRAUD) + ")"


def get_spark(name):
    spark = (SparkSession.builder.appName(name)
             .config("spark.driver.memory", "4g")
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.5.0")
             # read keys from ~/.aws/credentials (or env vars / instance role)
             .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                     "software.amazon.awssdk.auth.credentials.DefaultCredentialsProvider")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def norm_text(df):
    """Synthetic rows use the curly apostrophe; real rows never do (EDA finding 5)."""
    return df.withColumn("text_norm", F.regexp_replace("text", "’", "'"))


def make_pipeline():
    """Same model as src/spark_run.py."""
    return Pipeline(stages=[
        RegexTokenizer(inputCol="text_norm", outputCol="tok", pattern="[^a-z']+", toLowercase=True),
        HashingTF(inputCol="tok", outputCol="tf", numFeatures=1 << 14),
        IDF(inputCol="tf", outputCol="features"),
        LogisticRegression(maxIter=30, regParam=0.001, elasticNetParam=0.0)])


def score(model, df, fraud_ids):
    """Add fraud_score (sum of the 7 fraud-intent probabilities), max_prob and alert."""
    p = model.transform(df).withColumn("p", vector_to_array("probability"))
    return (p.withColumn("fraud_score", reduce(add, [F.col("p")[i] for i in fraud_ids]))
             .withColumn("max_prob", F.array_max("p"))
             .withColumn("alert", F.col("fraud_score") >= 0.5)
             .withColumn("prediction", F.col("prediction").cast("int"))
             .drop("p", "tok", "tf", "features", "rawPrediction", "probability"))


def evaluate(model, test, fraud_ids):
    """Accuracy, fraud recall and fraud false-positive rate on the fixed test set (one pass)."""
    pr = model.transform(test).select("label", "prediction")
    isf, pf = F.col("label").isin(fraud_ids), F.col("prediction").isin(fraud_ids)
    r = pr.agg(F.avg((F.col("label") == F.col("prediction")).cast("int")).alias("acc"),
               F.sum((isf & pf).cast("int")).alias("tp"), F.sum((isf & ~pf).cast("int")).alias("fn"),
               F.sum((~isf & pf).cast("int")).alias("fp"), F.sum((~isf & ~pf).cast("int")).alias("tn")).first()
    return {"accuracy": round(r.acc, 4), "fraud_recall": round(r.tp / (r.tp + r.fn), 4),
            "fraud_fpr": round(r.fp / (r.fp + r.tn), 4)}
