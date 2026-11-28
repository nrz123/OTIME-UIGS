"""Sensitivity: grow replay reservoir to 4096 and use identical LR for both policies.
No post-test selection. LR taken from MEGG's prefix validation, not test RMSE.
The larger reservoir may carry more information than the 1000-record main pilot.
"""
from recent import ROOT,Replay,rows,load_csv,np,pd,json,time,argparse
from pathlib import Path

def run(name,kind,seed):
    ds=load_csv(ROOT/f'{name}.csv' if name!='ML1MTail' else ROOT.parent/'final_study/ML1MTail.csv');X=rows(ds);warm=1000
    info=json.loads((ROOT/f'{name}_MEGG-NFM_{seed}_info.json').read_text());lr=info['lr'];m=Replay(ds.num_users,ds.num_items,seed,lr,kind,4096,128);t=time.process_time();m.fit(X[:warm]);warm_s=time.process_time()-t;out=[]
    for j,(u,i,r) in enumerate(X[warm:],warm):
        u,i=int(u),int(i);t=time.process_time();p=m.predict(u,i);m.observe(u,i,r);out.append((j,r,p,1000*(time.process_time()-t)))
    f=pd.DataFrame(out,columns=['event','rating','prediction','step_cpu_ms']);prefix=ROOT/f'{name}_{kind}-4096_{seed}';f.to_csv(str(prefix)+'_rating.csv',index=False);result=dict(dataset=name,method=kind+'-4096',seed=seed,test=len(f),lr=lr,warm_cpu_s=warm_s,capacity=4096,final_reservoir=len(m.X),rmse=float(np.sqrt(np.mean((f.rating-f.prediction)**2))),cpu_ms=float(f.step_cpu_ms.mean()));Path(str(prefix)+'_info.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['ML100KTail','ML1MTail','AmazonBeautyTail']);p.add_argument('--seed',type=int,default=7);a=p.parse_args()
    for n in a.datasets:
        for m in ('MEGG-NFM','RandomReplay-NFM'):run(n,m,a.seed)
