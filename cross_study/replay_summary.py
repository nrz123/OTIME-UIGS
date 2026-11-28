from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parent
rows=[]
for p in sorted(ROOT.glob('*-4096_7_info.json')):
    info=json.loads(p.read_text());f=pd.read_csv(str(p).replace('_info.json','_rating.csv'));assert len(f)==10000 and f.event.tolist()==list(range(1000,11000));rows.append(info)
pd.DataFrame(rows).to_csv(ROOT/'replay_sensitivity.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
