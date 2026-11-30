import sys, re, pandas as pd
df = pd.read_csv(sys.argv[1], keep_default_na=True)
print(df.shape); print(df.dtypes); print(df.isna().sum())
print(df.source.value_counts())
print("label NA by source:\n", df.groupby('source').label.apply(lambda s: s.isna().sum()))
print("n distinct labels", df.label.nunique(), df.label_text.nunique())
vc = df.label_text.value_counts()
print("per-intent count: min/median/max", vc.min(), vc.median(), vc.max()); print(vc.head(5)); print(vc.tail(5))
print("ratio max/min", vc.max()/vc.min())
df['nchar']=df.text.astype(str).str.len(); df['nword']=df.text.astype(str).str.split().str.len()
print(df.groupby('source')[['nchar','nword']].describe().T)
print("empty/very short text <3 words:", (df.nword<3).sum())
d = df.text.duplicated().sum(); print("exact dup texts:", d, d/len(df))
dl = df.text.str.lower().str.strip().duplicated().sum(); print("dup normalized:", dl)
# conflicting labels for same text
g = df.dropna(subset=['label']).groupby('text').label.nunique(); print("texts with >1 label:", (g>1).sum())
orig = set(df[df.source.str.startswith('orig')].text)
syn = df[~df.source.str.startswith('orig')]
print("synthetic rows whose text is in orig:", syn.text.isin(orig).sum())
# vocab
tok = lambda s: re.findall(r"[a-z']+", s.lower())
ov = set(w for t in orig for w in tok(t))
from collections import Counter
sc = Counter(w for t in syn.text.sample(200000, random_state=0) for w in tok(t))
new = {w:c for w,c in sc.items() if w not in ov}
print("orig vocab", len(ov), "synthetic sample vocab", len(sc), "new words", len(new), "share of tokens new", sum(new.values())/sum(sc.values()))
print(sorted(new.items(), key=lambda x:-x[1])[:30])
fraud = ['compromised_card','lost_or_stolen_card','card_payment_not_recognised','cash_withdrawal_not_recognised','lost_or_stolen_phone','direct_debit_payment_not_recognised','declined_card_payment']
fr = df.label_text.isin(fraud)
print("fraud share overall", fr.mean()); print(df.assign(fr=fr).groupby('source').fr.mean())
print(df[fr].label_text.value_counts())
print(syn.sample(8, random_state=1)[['text','label_text','source']].to_string())
# share by source per intent
ct = pd.crosstab(df.label_text, df.source); print(ct.describe())
