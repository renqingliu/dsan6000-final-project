# Results: Banking77 fraud-intent streaming pipeline

**DSAN 6000 Final Project** · Ryan (individual) · Product-oriented

## The product in one paragraph

A bank receives customer messages all day. A small share of them are about fraud (a stolen card, a payment
the customer does not recognise). The product reads each day's messages, flags the fraud-related ones as
**alerts**, and keeps the data in a simple lake so analysts can look back. Only some messages get a label from a
human, so labeled and unlabeled data are kept apart. Once a week of labels has built up, the system retrains
every day, but it only swaps in the new model if it is **not worse** on a fixed set of real messages.

## Pipeline (`bash run_all.sh`)

```
s3a://.../banking77_expanded.csv
   │  01_make_stream.py  (Spark batch)
   ▼
out/landing/2026-10-01.json … 2026-10-14.json   +  out/truth/ (answer key)  +  orig_train / orig_test
   │  02_stream.py  (Spark Structured Streaming, 1 file = 1 day = 1 micro-batch)
   ▼
out/lake/labeled/   out/lake/unlabeled/   out/lake/predictions/   results/model_gate.csv
   │  03_olap.py  (Spark SQL)
   ▼
results/daily_summary.csv  ──  04_figures.py (pandas + matplotlib)  ──►  results/fig*.png
```

### What each step does

1. **`01_make_stream.py`: make the "new" data.** The real file has no timestamps and no missing labels (see EDA
   report), so I simulate them. I take only the synthetic rows (1,162,601 messages) and give each one a random
   `received` time between 2026-10-01 and 2026-10-14. Then I hide 70% of the labels (set them to null), as if
   only 30% had been checked by a person. The true labels go to a separate answer key (`out/truth/`) that the
   live system never reads. The stream is written as **one JSON file per day**, day by day in date order, into
   `out/landing/`. The real Banking77 data is saved as Parquet: `orig_train` (9,993 rows) is the labeled history
   and `orig_test` (3,076 rows) is the fixed test set.
2. **`02_stream.py`: the streaming job.** Before the stream starts, model **v1** is trained on `orig_train`, using
   the same pipeline as `spark_run.py` (RegexTokenizer → HashingTF 2^14 → IDF → LogisticRegression, 30
   iterations). Spark then reads `out/landing/` with `readStream` and `maxFilesPerTrigger=1` plus
   `trigger(availableNow=True)`, so every micro-batch is exactly one day. For each day, `foreachBatch`:
   - **a)** appends labeled rows to `out/lake/labeled/` and unlabeled rows to `out/lake/unlabeled/` (Parquet,
     partitioned by date);
   - **b)** scores every message with the live model. `fraud_score` = sum of the predicted probabilities of the
     7 fraud intents. `alert` = `fraud_score ≥ 0.5`. It also stores the max class probability. Output goes to
     `out/lake/predictions/`;
   - **c)** from day 7 on, trains a **candidate** on `orig_train` + all labeled stream rows so far (randomly cut
     to 40,000 stream rows). Both models are scored on `orig_test`. The candidate is promoted only if its
     accuracy **and** fraud recall are both ≥ the live model's. Every comparison is saved to
     `results/model_gate.csv`.
3. **`03_olap.py`: daily summary with Spark SQL.** One row per day: messages, labeled share, alerts, alert rate,
   low-confidence share (max probability < 0.5), and alert precision/recall checked against the answer key.
4. **`04_figures.py`: three figures** from the two small CSV tables.

## Key numbers

| | Value |
|---|---:|
| Messages streamed (14 days) | 1,162,601 (≈ 83,000 per day) |
| Labeled share | 30.0% (as designed) |
| Labeled rows in lake at day 14 | 348,745 |
| Model v1 on `orig_test`: accuracy / fraud recall / fraud FPR | **0.874 / 0.925 / 0.009** |
| Alerts raised (all 14 days) | 183,355 (alert rate 15.8%, true fraud share is 9.1%) |
| Alert precision on the stream (answer key) | ≈ 0.47 (daily 0.461–0.473) |
| Alert recall on the stream (answer key) | ≈ 0.81 (daily 0.803–0.824) |
| Low-confidence share (max prob < 0.5) | 21.4% (daily 21.1–21.5%) |
| Candidates trained / promoted | 8 / **0** |

### Model gate (`results/model_gate.csv`)

| Day | Stream rows used | Live acc | Candidate acc | Live fraud recall | Candidate fraud recall | Candidate fraud FPR | Promoted |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 7 | 40,000 | 0.874 | 0.848 | 0.925 | 0.896 | 0.010 | no |
| 8 | 40,000 | 0.874 | 0.847 | 0.925 | 0.896 | 0.010 | no |
| 9 | 40,000 | 0.874 | 0.848 | 0.925 | 0.900 | 0.011 | no |
| 10 | 40,000 | 0.874 | 0.849 | 0.925 | 0.896 | 0.010 | no |
| 11 | 40,000 | 0.874 | 0.849 | 0.925 | 0.900 | 0.011 | no |
| 12 | 40,000 | 0.874 | 0.851 | 0.925 | 0.900 | 0.010 | no |
| 13 | 40,000 | 0.874 | 0.847 | 0.925 | 0.896 | 0.010 | no |
| 14 | 40,000 | 0.874 | 0.849 | 0.925 | 0.904 | 0.010 | no |

(Live model fraud FPR = 0.009 at every gate.)

### What the numbers say

- **The gate did its job.** Every candidate was about 2.5 points worse in accuracy and 2–3 points worse in fraud
  recall on real messages, so v1 stayed live for all 14 days. This matches the progress report: the template
  synthetic text does not help a model on real Banking77 messages. Without the gate, the product would have
  quietly replaced a better model with a worse one on day 7.
- **The live model over-alerts on the synthetic stream.** It flags 15.8% of messages, but only 9.1% are really
  fraud-related, so about half the alerts are false (precision ≈ 0.47) and it still misses about 19% of fraud
  messages. On real messages (`orig_test`) the same model has fraud recall 0.925 and FPR 0.009. The gap is
  drift: the stream text is longer and full of filler (EDA finding 4), which is also why 21% of stream
  predictions are low-confidence.
- **Everything is flat over time** (figures 1–2). This is expected, because the timestamps are random and the
  classes are balanced (EDA finding 3). The daily numbers are a working monitoring setup, not a trend finding.

## Figures

**Figure 1: messages and fraud alerts per day.**
![daily messages and alerts](results/fig1_daily_messages_alerts.png)

**Figure 2: share of low-confidence predictions per day.**
![low confidence share](results/fig2_low_confidence.png)

**Figure 3: model gate, live model (v1) vs. retrained candidate on `orig_test`.**
![model gate](results/fig3_model_gate.png)

## Runtimes

Spark 4.3.0 in local mode on the course EC2 instance (2 vCPU, 7 GB RAM, 4 GB driver memory), full data,
`bash run_all.sh` (`results/runtimes.csv`). Each step includes Spark start-up.

| Step | Seconds |
|---|---:|
| 01_make_stream (read 295 MB CSV from S3, write Parquet + 14 daily JSON files) | 78 |
| 02_stream (train v1 + 14 micro-batches) | 768 |
| 03_olap | 39 |
| 04_figures | 3 |
| **Total** | **888 (≈ 15 min)** |

Inside `02_stream` (`results/stream_batches.csv`): training v1 takes about 35 s. A normal day (lake writes +
scoring ≈ 83,000 messages) takes **19 s** on average. A day with retraining + gate takes **74 s** on average
(8 days, 589 s in total).

## Simplifications (said plainly)

- **The time order is simulated.** `received` is random over 14 days, and the 70% hidden labels are chosen at
  random. Real traffic would have daily cycles and a delay before labels arrive.
- **Size reduction:** each candidate uses at most 40,000 labeled stream rows (a random sample of all labeled
  rows so far) plus `orig_train`. Without this cap, day 14 would train on about 350,000 rows; in the progress
  report, 243,000 rows already took 207 s to train, so the 7 retrain days would not fit the time budget. Nothing else was cut: all 1,162,601 synthetic messages are streamed and scored.
- The gate compares models only on `orig_test`, because that is the only real labeled test data.
- Alert precision/recall use the answer key, which a real bank would not have. In the product, these would be
  estimated from the labeled 30% only.

## Cluster run (optional part)

I ran the earlier batch script `src/spark_run.py` once on a real multi-node cluster, without changing the code.
Only the input/output paths and the master changed: the script never hard-codes them.

- **Cluster:** Amazon EMR 7.14.0 (Spark 3.5.8-amzn), 1 master + 2 core nodes, all `m5.xlarge` (4 vCPU,
  16 GB). YARN gave the job 2 executors, one on each core node, with 4 cores each (8 cores in total).
- **Command:** an EMR step running
  `spark-submit --deploy-mode client spark_run.py s3://dsan6000-final/banking77/banking77_expanded.csv s3://<my bucket>/final-project/emr-out`.
  Event logging was on, so the Spark UI can be opened after the cluster shuts down.
- The cluster was set to **auto-terminate** after the step. It ran for about 9 minutes, including about 4
  minutes of start-up, so the cost was well under $1.
- For comparison, I ran the same script again on this EC2 machine (local mode, 2 vCPU) on the same day.

| Step (`spark_run.py` timers) | EC2 local, 2 cores (s) | EMR, 2 × 4 cores (s) | Speed-up |
|---|---:|---:|---:|
| read CSV + write Parquet | 44.7 | 26.0 | 1.7× |
| OLAP (Spark SQL) | 11.1 | 9.2 | 1.2× |
| train on orig_train (9,993 rows) | 27.4 | 22.8 | 1.2× |
| train on synthetic 20% (≈ 233,000 rows) | 198.9 | 89.8 | 2.2× |
| train on orig + synthetic 20% (≈ 243,000 rows) | 198.9 | 86.8 | 2.3× |
| **Whole job (wall clock)** | **508** | **264** (Spark app) / 276 (EMR step) | **1.9×** |

Accuracy, fraud recall and FPR matched the local run to within 0.004. The small differences come from
`sample()`: the 20% sample is not exactly the same when the data is split into different partitions.

**What this shows:** the big training jobs got about 2.2× faster with 4 times as many cores. The read step
barely benefits from more nodes, because a `multiLine` CSV cannot be split and is read by **one task** (see
the progress report). Its speed-up comes from a faster machine, not from parallelism. The small jobs
(OLAP, training on 10,000 rows) are dominated by fixed overhead. So, for this data size, a cluster mainly helps
model training. If the data grows, the one-time CSV → Parquet conversion is the step to fix first, for example
by writing the raw data as several files.

**Spark UI** (EMR event log opened in a Spark History Server):

![Spark UI executors](results/cluster/spark_ui_executors.png)

![Spark UI jobs](results/cluster/spark_ui_jobs.png)

Raw outputs: `results/cluster/emr_stdout.txt` (EMR) and `results/cluster/local_stdout.txt` (local).
