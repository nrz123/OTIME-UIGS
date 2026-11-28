"""Render KAIS manuscript Tables 2–8 from freshly computed aggregate CSVs.
The reference is the displayed manuscript, not a source of rerun values.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'paper_results' / 'manuscript_tables'
DATASETS = [('ML-100K','ML100K'), ('ML-1M','ML1M'), ('Beauty','AmazonBeauty')]
GEOMETRY = [('OTIME','UIGS'), ('Frozen-UIGS','Frozen-UIGS'), ('Sliding-PCA','Sliding-PCA'), ('Incremental-PCA','Incremental-PCA')]
RATING = GEOMETRY + [('SGD-MF','MF'), ('RLS-MF','RLSMF'), ('MEGG-NFM (adapt.)','MEGG-NFM'), ('Random replay NFM','RandomReplay-NFM'), ('TDTL-Trust (adapt.)','TDTL-Trust'), ('TDTL-BiGRU (adapt.)','TDTL-BiGRU')]
SOURCES = {2:'cross_study/geometry_summary.csv', 3:'final_study/known_replication_summary.csv', 4:'results/main_summary.csv; results/noninferiority.csv', 5:'cross_study/rating_summary.csv', 6:'raw_study/summary_rating.csv', 7:'controlled_study/summary.csv', 8:'raw_study/summary_scale.csv'}

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.reader(f))

def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        csv.writer(f).writerows(rows)

def source(root, rel):
    with (root / rel).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def pick(rows, **key):
    matches = [r for r in rows if all(r.get(k)==str(v) for k,v in key.items())]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one row for {key}; got {len(matches)}')
    return matches[0]

def num(row,key):
    x=float(row[key])
    if not math.isfinite(x): raise ValueError(f'Nonfinite {key}: {row}')
    return x

def fmt(v,n=5): return f'{v:.{n}f}'.replace('-', '−')
def pct(v): return f'{100*v:.2f}%'

def tables(root):
    """Yield the original display layout; all numbers come from root, never REF."""
    g=source(root,SOURCES[2]); rows=[]
    for label,d in DATASETS:
        for label_m,m in GEOMETRY:
            r=pick(g,dataset=d+'Tail',method=m)
            rows.append([label,label_m,*[fmt(num(r,k)) for k in ('query_stress','fresh_stress','history_stress')]])
    yield 2,rows
    g=source(root,SOURCES[3]);rows=[]
    for seed in (7,13,23):
        f=pick(g,seed=seed,method='Frozen-UIGS');o=pick(g,seed=seed,method='UIGS')
        a,b=num(f,'query_stress'),num(o,'query_stress')
        if any(int(r['n'])!=1006 for r in (f,o)): raise ValueError('Incomplete known-entity trial')
        rows.append([str(seed),fmt(a),fmt(b),pct(1-b/a),fmt(num(f,'rmse')),fmt(num(o,'rmse'))])
    yield 3,rows
    g=source(root,'results/main_summary.csv');ni=source(root,'results/noninferiority.csv');rows=[]
    for label,d in DATASETS:
        s=pick(g,dataset=d,method='coupled');f=pick(g,dataset=d,method='full');n=pick(ni,dataset=d,metric='rmse',block=60)
        a,b=num(s,'post_ms'),num(f,'post_ms')
        rows.append([label,fmt(a,3),fmt(b,3),pct(1-a/b),pct(1-num(s,'step_ms')/num(f,'step_ms')),fmt(num(n,'delta'))+' / '+fmt(num(n,'upper'))])
    yield 4,rows
    g=source(root,SOURCES[5]);rows=[]
    for label,m in RATING:
        row=[label]
        for _,d in DATASETS:
            r=pick(g,dataset=d+'Tail',method=m)
            if int(r['n'])!=10000: raise ValueError('Incomplete matched tail')
            row += [fmt(num(r,'rmse')),fmt(num(r,'cpu_ms'),2)]
        rows.append(row)
    yield 5,rows
    g=source(root,SOURCES[6]);rows=[]
    for label,m in [('Bias','Bias'),('UserKNN','UserKNN'),('ItemKNN','ItemKNN'),('SGD-MF','MF'),('OTIME','OTIME')]:
        row=[label]
        for _,d in DATASETS:
            r=pick(g,dataset=d,method=m)
            if int(r['seeds'])!=3 or int(r['events'])!=1800: raise ValueError('Incomplete raw interval trial')
            row.append(fmt(num(r,'rmse')))
        rows.append(row)
    yield 6,rows
    g=source(root,SOURCES[7]);rows=[]
    for label,m in [('Fixed PCA','Fixed-PCA'),('Sliding PCA','Sliding-PCA'),('Incremental PCA','Incremental-PCA'),('Frozen UIGS','Frozen-UIGS'),('OTIME','UIGS')]:
        row=[label]
        for s in ('Stable','Abrupt','Gradual','Cyclic'):
            r=pick(g,scenario=s,method=m,interval=128)
            if int(r['seeds'])!=3 or int(r['predictions'])!=3456: raise ValueError('Incomplete controlled trial')
            row.append(fmt(num(r,'rmse'),4))
        rows.append(row)
    yield 7,rows
    g=source(root,SOURCES[8]);rows=[]
    for n in (1000,10000,50000,100000):
        r=pick(g,dataset='ML1M',active=n)
        if int(r['queries'])!=10: raise ValueError('Incomplete scale trial')
        rows.append([f'{n:,}',*[fmt(num(r,k),2) for k in ('flat_total','h_total','kd_total')],pct(num(r,'ratio'))])
    yield 8,rows

def timing(table,col):
    return (table==4 and col in (1,2,3,4)) or (table==5 and col in (2,4,6)) or (table==8 and col in (1,2,3))

def parts(s):
    return [float(x.strip().replace('−','-').replace('%','').replace(',','')) for x in s.split('/')]

# Stable row identifiers for original aggregate tables. Source tags identify
# storage locations in legacy scripts, not whether this invocation is fresh.
AGGREGATE_KEYS = {
    'raw_study/summary_lifecycle.csv':'dataset method',
    'raw_study/summary_scale.csv':'dataset input_events',
    'raw_study/summary_rating.csv':'dataset method',
    'cross_study/targeted_summary.csv':'method',
    'cross_study/rating_paired.csv':'dataset baseline block',
    'cross_study/cold_subgroups.csv':'dataset method group',
    'cross_study/geometry_paired.csv':'dataset baseline mode block_queries',
    'cross_study/geometry_phases.csv':'dataset method phase',
    'cross_study/rating_summary.csv':'dataset method',
    'cross_study/geometry_summary.csv':'dataset method',
    'results/paired.csv':'dataset reference block',
    'results/baseline_summary.csv':'dataset method',
    'results/main_summary.csv':'dataset method',
    'results/warmup_study.csv':'dataset mode',
    'results/noninferiority.csv':'dataset block metric',
    'results/scale_all.csv':'dataset input_events query',
    'final_study/paired.csv':'baseline block',
    'final_study/summary.csv':'method',
    'final_study/geometry_paired.csv':'baseline block_queries',
    'final_study/known_replication_paired.csv':'seed',
    'final_study/known_replication_summary.csv':'seed method',
    'final_study/geometry_summary.csv':'method',
    'controlled_study/paired.csv':'scenario baseline',
    'controlled_study/summary.csv':'scenario method interval',
    'controlled_study/real_paired.csv':'baseline calendar_block_days',
}


def aggregate_index(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in result:
            raise ValueError(f'Duplicate aggregate key: {key}')
        result[key] = row
    return result


def aggregate_differences(root, out):
    """Unrounded source-table values, joined by identifiers, no forced equality."""
    details=[];issues=[]
    for rel,key_names in AGGREGATE_KEYS.items():
        ref=ROOT/'paper_results'/rel; src=root/rel
        if not src.is_file(): issues.append(rel+' (missing)'); continue
        head=read(ref)[0]
        if read(src)[0]!=head: issues.append(rel+' (schema differs)');continue
        keys=key_names.split()
        a=aggregate_index(source(ROOT/'paper_results',rel),keys)
        b=aggregate_index(source(root,rel),keys)
        dest=out/'aggregate_reproduced'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
        for key in sorted(a.keys()|b.keys()):
            key_text=' | '.join(f'{k}={v}' for k,v in zip(keys,key))
            if key not in a or key not in b:
                issues.append(f'{rel}: {key_text} ({"new row" if key not in a else "missing row"})')
                details.append([rel,key_text,'','','','','new_row' if key not in a else 'missing_row']);continue
            for col in head:
                if col in keys:continue
                x,y=a[key][col],b[key][col];delta=''
                timing_col=col.endswith(('_ms','_cpu_s')) or col in ('flat_total','h_total','kd_total')
                status='timing_only' if timing_col else 'same_text' if x==y else 'different_text'
                if col=='source':status='legacy_source_label'
                else:
                    try:
                        p,q=float(x),float(y)
                        if math.isfinite(p) and math.isfinite(q):
                            delta=format(q-p,'.17g')
                            if not timing_col:status='exact_numeric_match' if p==q else 'numeric_difference'
                    except (ValueError,TypeError):pass
                details.append([rel,key_text,col,x,y,delta,status])
    write(out/'aggregate_comparison.csv',[['source_table','row_key','metric','paper_archive','reproduced','delta','status'],*details])
    return issues


def report(root,out,archive_check=False):
    if (root==ROOT/'paper_results' or ROOT/'paper_results' in root.parents) and not archive_check:
        raise ValueError('Archived data are not a rerun. For a formatting-only check explicitly use --archive-check.')
    if archive_check and root != ROOT/'paper_results':
        raise ValueError('--archive-check requires --results-root paper_results')
    if out.exists(): raise FileExistsError(f'Choose a new output directory: {out}')
    rendered=dict(tables(root)) # fail before writing any misleading partial tables
    out.mkdir(parents=True)
    shutil.copyfile(REF/'Table_01.csv',out/'Table_01_protocol_reference.csv')
    all_diffs=[];summary=[];counts={};markdown=['# Reproduced manuscript tables', '', 'ARCHIVE FORMAT CHECK ONLY — not a rerun.' if archive_check else 'Generated from the supplied local results directory.', '']
    for n,rows in rendered.items():
        ref=read(REF/f'Table_{n:02d}.csv');head,expected=ref[0],ref[1:]
        keys=2 if n==2 else 1
        if len(rows)!=len(expected) or any(a[:keys]!=b[:keys] or len(a)!=len(head) for a,b in zip(rows,expected)):
            raise ValueError(f'Table {n}: row identifiers/schema differ from manuscript')
        write(out/'reproduced'/f'Table_{n:02d}.csv',[head,*rows])
        write(out/'reference'/f'Table_{n:02d}.csv',ref)
        markdown.extend([f'## Table {n}', '', '| '+' | '.join(head)+' |', '| '+' | '.join(['---']*len(head))+' |', *['| '+' | '.join(row)+' |' for row in rows], ''])
        wide=[head];ds=[]
        for a,b in zip(rows,expected):
            row=a[:keys]
            for col in range(keys,len(head)):
                v,w=parts(a[col]),parts(b[col]);delta=[x-y for x,y in zip(v,w)]
                diff=' / '.join(f'{x:+.8f}'.rstrip('0').rstrip('.') if abs(x)>1e-12 else '0' for x in delta)
                status='timing_only' if timing(n,col) else ('display_match' if all(abs(x)<1e-12 for x in delta) else 'display_difference')
                row.append(diff);ds.append([n,' | '.join(a[:keys]),col+1,head[col],b[col],a[col],diff,'percentage points' if '%' in a[col] else 'original units',status])
            wide.append(row)
        write(out/'delta'/f'Table_{n:02d}.csv',wide)
        all_diffs.extend(ds)
        counts[n]={s:sum(r[-1]==s for r in ds) for s in ('display_match','display_difference','timing_only')}
        summary.append([n,*counts[n].values(),SOURCES[n]])
    (out/'tables.md').write_text('\n'.join(markdown)+'\n',encoding='utf-8')
    write(out/'cell_comparison.csv',[['table','row_key','column_index','column','paper','reproduced','delta','delta_units','status'],*all_diffs])
    write(out/'summary.csv',[['table','display_match','display_difference','timing_only','local_source'],*summary])
    missing=aggregate_differences(root,out)
    (out/'report.json').write_text(json.dumps({'mode':'archive_format_check_only' if archive_check else 'local_summary_comparison', 'table_counts':counts,'additional_aggregates_missing_or_schema_mismatch':missing,'source_root':str(root.resolve()),'comparison':'display precision only; timing not a reproduction criterion; no overall scientific pass/fail'},indent=2),encoding='utf-8')
    md=['# Manuscript table comparison','', 'ARCHIVE FORMAT CHECK ONLY — not a rerun.' if archive_check else 'Local aggregate comparison; provenance depends on the supplied results directory. The one-command runner supplies a new isolated workspace.','', 'Table 1 is a protocol reference, not an experimental output. Tables 2–8 are regenerated from local aggregate CSVs. Differences use displayed precision; percentage differences are percentage points. CPU timings and derived timing savings are descriptive only. A display match is not a statistical equivalence claim.','', '| Table | Matching non-timing cells | Different non-timing cells | Timing cells |','|---|---:|---:|---:|']
    md += [f'| {n} | {c["display_match"]} | {c["display_difference"]} | {c["timing_only"]} |' for n,c in counts.items()]
    md += ['', 'See `cell_comparison.csv` for paper/local values and differences, `aggregate_comparison.csv` for original-precision aggregate differences, and `report.json` for missing or additional rows/files.']
    (out/'README.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print('\n'.join(md));print(f'Comparison saved: {out}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--archive-check',action='store_true',help='Explicit formatting-only self-check using archived aggregate results, not an experiment');a=p.parse_args();report(a.results_root.resolve(),a.out.resolve(),a.archive_check)
