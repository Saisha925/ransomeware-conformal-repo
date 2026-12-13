"""Create a small fake dataset so you can smoke-test the whole pipeline (NOT for results)."""
import numpy as np
import pandas as pd

rng = np.random.RandomState(0)
n_feat, n_fam = 300, 26
shared = rng.rand(n_feat) < 0.15                      # features common to all ransomware
rows, labels, fams, cats = [], [], [], []
for f in range(n_fam):
    own = rng.rand(n_feat) < 0.10                     # family-specific behaviours
    size = rng.randint(25, 120) if f < 24 else 4   # last two families are tiny
    p = np.full(n_feat, 0.05)
    p[shared] = 0.45
    p[own] = np.maximum(p[own], 0.6)
    for _ in range(size):
        rows.append((rng.rand(n_feat) < p).astype(int)); labels.append("ransomware"); fams.append(f"fam{f:02d}"); cats.append("")
for k in range(5):                                    # benign comes from 5 loose behaviour types
    pb = np.full(n_feat, 0.05); pb[rng.rand(n_feat) < 0.2] = 0.35
    pb[shared] = np.maximum(pb[shared], 0.15)
    for _ in range(300):
        rows.append((rng.rand(n_feat) < pb).astype(int)); labels.append("benign"); fams.append(""); cats.append(f"cat{k}")
df = pd.DataFrame(rows, columns=[f"f{i}" for i in range(n_feat)])
df.insert(0, "category", cats); df.insert(0, "family", fams); df.insert(0, "label", labels)
df.sample(frac=1, random_state=0).to_csv("data/synthetic.csv", index=False)
print(df.shape, df.label.value_counts().to_dict())
