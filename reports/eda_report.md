# EDA Report: Banking77 (expanded)

**DSAN 6000 Final Project** · Ryan (individual) · Product-oriented

## Data I actually got

The course file is `s3://dsan6000-final/banking77/banking77_expanded.csv` (295 MB, 1,175,670 rows). I read it with pandas first because I wanted a quick look before building anything in Spark.

There are four columns: `text`, `label`, `label_text`, `source`. This does not match what I assumed in the proposal. **There is no `received` timestamp and no location field**, and none of the labels are NA. My plan to "replay messages by timestamp" needs to change (see the last section).

| source | rows | avg words | vocab size |
|---|---:|---:|---:|
| orig_train | 9,993 | 12.0 | 2,353 |
| orig_test | 3,076 | 11.0 | 1,421 |
| synthetic_v3 | 7,660 | 15.4 | 529 |
| synthetic_natural_expanded | 77,000 | 29.6 | 577 |
| synthetic_natural_expanded_5k | 308,000 | 40.7 | 606 |
| synthetic_natural_augmented | 384,941 | 30.5 | 577 |
| synthetic_fresh_2026 | 385,000 | 42.9 | 621 |

So only 13,069 rows (1.1%) are the real Banking77 messages. The other 98.9% are synthetic.

## What I found

**1. Data is clean.** No missing values, no exact duplicate texts (only 68 duplicates after lowercasing), and no text has more than one label. The synthetic texts never copy an original sentence.

**2. Classes are almost perfectly balanced.** Every intent has between 15,174 and 15,326 rows (max/min = 1.01). The original training set is not like this (35 to 187 per intent). This means accuracy on the full file will look better than it would on real traffic, so I will keep `orig_test` as my main test set.

**3. Fraud share is fixed at about 9%.** I group 7 intents as "fraud-related" (`compromised_card`, `lost_or_stolen_card`, `lost_or_stolen_phone`, `card_payment_not_recognised`, `cash_withdrawal_not_recognised`, `direct_debit_payment_not_recognised`, `declined_card_payment`). They are 9.09% of rows in every source, which is just 7/77. With balanced classes, a "fraud share over time" chart would be flat by construction.

**4. The synthetic text is template-based.** Synthetic messages are 3 to 4 times longer than real ones, but their vocabulary is much smaller (about 600 words vs. 2,353). Most of the extra length is filler. In a 300k sample, the 50 most common sentences make up 37% of all sentences, for example "I'm not sure what to try next." (32k times) and "It's getting frustrating." (30k). A typical message is greeting + filler + the real question + filler:

> *"Can someone from support help? The digital card details aren't working at checkout. It happened this morning. I've already looked in the app."*

**5. There is a formatting leak.** 88% of synthetic texts use the curly apostrophe (’) and 0% of original texts do. A model could learn "synthetic vs. real" from this one character. I replace ’ with ' before tokenizing.

## What this changes in my plan

- **Streaming:** Without a real timestamp, I will create a `received` column myself by shuffling rows and giving them times over a simulated period. I will also hold back part of the labels as NA to copy the vignette's "labeled later" situation. I will say clearly in the final report that this time order is simulated.
- **Evaluation:** Train on synthetic (+ orig_train), test on `orig_test` only. The real question is whether the synthetic data helps on real messages.
- **Drift:** Because the sources differ so much (length, vocab, punctuation), I can use them as natural "batches" to test drift detection, e.g. train on `orig_train` and stream in `synthetic_fresh_2026`.
