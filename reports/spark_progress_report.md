# Spark Progress Report

**DSAN 6000 Final Project** · Ryan (individual) · Banking77

## Summary

The batch part of my pipeline is written fully in PySpark (4.3) and runs end to end: raw CSV → Parquet → OLAP tables → an MLlib intent classifier. The current file (295 MB, 1.18M rows) still fits in RAM, so I ran everything in Spark local mode (2 vCPU, 7 GB RAM). Nothing in the code depends on the data fitting in memory. The input path is a command-line argument, there is no pandas or `.collect()` on the full data, and the Spark master is not hard-coded. So a larger file can be dropped in with `spark-submit --master <cluster> src/spark_run.py s3a://dsan6000-final/banking77/<new file> <output path>`.

## What the Spark code does

| Step | Spark API | Output | Time (local) |
|---|---|---|---:|
| Read CSV, normalize text, write Parquet partitioned by `source` | DataFrame | 82 MB Parquet (from 295 MB) | 28 s |
| Count / avg length / fraud flag by `source` × intent | Spark SQL | 539-row OLAP table | 11 s |
| Intent classifier: tokenizer → HashingTF → IDF → logistic regression (77 classes) | MLlib `Pipeline` | model + test metrics | 31–207 s |

## Wrestling with Spark

- **The CSV has to be read with `multiLine=True`.** About 10 messages have line breaks inside quotes (1,175,681 lines for 1,175,670 rows). With `multiLine` on, Spark can't split the file, so the read runs as one task. I do this read once and write Parquet, and every step after that runs in parallel. With a much bigger file, this one-time conversion is the step I expect to become slow.
- **The driver ran out of memory.** My first try with 2^16 hashed features crashed the JVM. Multinomial LR with 77 classes keeps 77 × 65,536 coefficients plus the optimizer history. I went down to 2^14 features and 30 iterations. With more driver memory I would try 2^16 again.
- **Curly apostrophes.** I replace `’` with `'` before tokenizing, because only the synthetic rows use that character (see EDA report).

## First classifier results (test set = real `orig_test`, 3,076 messages)

| Training data | Accuracy | Fraud recall | Fraud FPR |
|---|---:|---:|---:|
| orig_train only (9,993 rows) | **0.874** | **0.925** | **0.009** |
| synthetic only (20% sample, 232,878 rows) | 0.380 | 0.471 | 0.025 |
| orig_train + synthetic 20% | 0.785 | 0.846 | 0.017 |

"Fraud" means the 7 fraud-related intents grouped together. A model trained only on the current synthetic data does badly on real messages, and adding it to the real data makes the model worse. I think the reason is that the synthetic messages are mostly template filler around a short question, so the model learns the template. For my product this is a good argument for the "only replace the model if it is not worse" check in my proposal.

## Next steps

1. Add a simulated `received` column and use Structured Streaming to write micro-batches, keeping labeled and unlabeled rows separate.
2. Retrain on each new labeled batch, and only promote the model if fraud recall on `orig_test` does not drop.
3. Dashboard: intent counts, fraud alerts, and the share of low-confidence predictions per batch.
