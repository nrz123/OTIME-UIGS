"""Generate the independent plain-Markdown report from completed results."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
s=pd.read_csv(ROOT/'summary.csv');p=pd.read_csv(ROOT/'phases.csv');b=pd.read_csv(ROOT/'paired.csv');c=pd.read_csv(ROOT/'controls_summary.csv')
order=['Fixed-PCA','Sliding-PCA','Incremental-PCA','Frozen-UIGS','UIGS-no-expiry','UIGS']
main=s[(s.seed==7)&(s.dataset!='ML1MContinuous')];continuous=s[(s.seed==7)&(s.dataset=='ML1MContinuous')];rep=s[(s.dataset=='ML100K')&s.method.isin(['UIGS','Frozen-UIGS'])]

def table(f,cols):
    f=f[cols].copy(); headers=list(f.columns); rows=['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']
    for row in f.itertuples(index=False,name=None): rows.append('| '+' | '.join('—' if pd.isna(x) else f'{x:.6f}' if isinstance(x,float) else str(x) for x in row)+' |')
    return '\n'.join(rows)
parts=['# OTIME-UIGS：长期动态几何适应性与PCA公平对照\n\n核心算法冻结，真实反馈时序追加实验，探索性验证。\n\n## 完成情况\n\n', f'成功完成 {len(s)} 组运行，共 {int(s.n.sum()):,} 次测试预测（跨方法及种子重复，非独立事件）。三套按日抽样流测试共6357条，另有5000条原归档不抽样连续事件。单种子主实验23组，其余为ML100K复验。原工程25项测试通过；前版536个文件逐字节保持，唯一旧文件改动为实验入口 `compare.py`。\n\n', '## 主实验总体指标\n\n',table(main,['dataset','method','n','rmse','mae','cpu_ms','history_all_stress','query_reliable_stress','active_end']), '\n\n## 真实不抽样连续流\n\n',table(continuous,['method','n','rmse','mae','cpu_ms','history_all_stress','history_reliable_stress','query_reliable_stress','query_reliable_fresh_stress']), '\n\n## ML100K 多种子冻结对照\n\n',table(rep,['seed','method','rmse','history_all_stress','query_reliable_stress']), '\n\n## 分阶段几何结果（种子7）\n\n',table(p[(p.seed==7)&(p.method!='UIGS-no-expiry')],['dataset','method','phase','n','history_all_stress','query_reliable_stress','query_reliable_pairs']), '\n\n## 配对RMSE差及校正区间\n\n差值为完整UIGS减对照，负数表示UIGS更优。30天循环块、10000次、20项Bonferroni；19项已执行，探索性单种子结果。\n\n',table(b,['dataset','control','diff','lo','hi']), '\n\n## 未知关系代理与支持扩张\n\n',table(s[(s.seed==7)&(s.method!='UIGS-no-expiry')],['dataset','method','unknown_queries','unknown_warm_queries','unknown_top5_mae','unknown_random_mae']), '\n\n',table(c,['dataset','phase','n','novel_energy_fraction','residual_only_mae','time_only_mae','random_mae','prefix_both']), '\n\n## 结论\n\n固定PCA与冻结UIGS在三套抽样流及不抽样连续流后期均出现历史距离Stress增长；持续学习UIGS整体更稳定，但滑动PCA同样缓解失真且总体历史保真度更好。新实体支持集合扩张是重要混杂因素，不能单独归因为已知实体的概念漂移。连续ML1M流中UIGS实际缓存对可靠查询关系的Stress为0.398750，低于三种PCA；最新编码Stress为0.496564，故不能将该优势泛化到神经编码器本身。该诊断不是评分误差或真实潜在关系标签；配对评分差不显著，CPU成本未领先。无淘汰组在两个MovieLens样本的RMSE略低，90天窗口控制记录量但并非必然提高准确率。未知关系代理未支持UIGS领先，简单残差时间规则是重要强对照。\n\n', '## 完整实验协议与局限\n\n', (ROOT/'README.md').read_text()]
(ROOT/'REPORT.md').write_text(''.join(parts),encoding='utf-8')
