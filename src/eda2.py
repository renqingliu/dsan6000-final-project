import sys, re, pandas as pd
from collections import Counter
df = pd.read_csv(sys.argv[1])
df['nword']=df.text.str.split().str.len()
print(df.groupby('source').nword.agg(['mean','median','min','max']).round(1))
tok = lambda s: re.findall(r"[a-z]+(?:['’][a-z]+)?", s.lower())
for src, g in df.groupby('source'):
    v=set(); [v.update(tok(t)) for t in g.text]
    print(src, "vocab", len(v))
syn = df[~df.source.str.startswith('orig')]
sents = Counter()
for t in syn.text.sample(300000, random_state=0):
    for s in re.split(r'(?<=[.?!])\s+', t.strip()): sents[s.lower()]+=1
print("distinct sentences in 300k sample", len(sents))
print(sents.most_common(15))
top50 = sum(c for _,c in sents.most_common(50))/sum(sents.values()); print("top50 sentence share", top50)
print("curly apostrophe share syn", syn.text.str.contains('’').mean(), "orig", df[df.source.str.startswith('orig')].text.str.contains('’').mean())
print("lowercase-start sentence after period (i’ve etc) syn:", syn.text.str.contains(r'\. [a-z]').mean())
for s in ['orig_train','synthetic_v3','synthetic_natural_expanded']:
    print(s, df[df.source==s].sample(3,random_state=2).text.tolist())
