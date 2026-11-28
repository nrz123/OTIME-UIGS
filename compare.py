"""Unified experiment launcher; existing scripts remain directly executable."""
import argparse
from pathlib import Path
import subprocess
import sys

STUDIES = {
    "cross-prepare": ("cross_study/prepare.py", "Prepare unthinned ML100K and Amazon tails"),
    "cross-run": ("cross_study/run.py", "Cross-dataset geometric replication"),
    "cross-recent": ("cross_study/recent.py", "Recent-method causal adaptations: MEGG and trust MF"),
    "cross-tdtl": ("cross_study/tdtl_bigru.py", "Causal TDTL-inspired BiGRU adaptation"),
    "cross-classic": ("cross_study/classic.py", "Archived classical rating controls"),
    "cross-replay-budget": ("cross_study/replay_budget.py", "4096-record replay sensitivity, common prefix-selected LR"),
    "cross-targeted": ("cross_study/targeted.py", "Secondary Amazon reliable-pair targeted pilot"),
    "cross-targeted-summary": ("cross_study/targeted_summary.py", "Summarize targeted Amazon pilot"),
    "cross-replay-summary": ("cross_study/replay_summary.py", "Summarize replay memory sensitivity"),
    "cross-summary": ("cross_study/summarize.py", "Verified matched statistics and confidence intervals"),
    "final-prepare": ("final_study/prepare.py", "Prepare unthinned ML1M tail"),
    "final-run": ("final_study/run.py", "Continuous learning ablations"),
    "final-baselines": ("final_study/baselines_tail.py", "Archived MF and RLS-MF tail comparisons"),
    "final-summary": ("final_study/summarize.py", "Matched prefix paired intervals"),
    "final-return": ("final_study/return_analysis.py", "Secondary recurrence analysis of archived cyclic streams"),
    "final-known-summary": ("final_study/known_summary.py", "Matched-seed fixed-entity replication"),
    "final-geometry-summary": ("final_study/geometry_summary.py", "Matched-query geometry stress and bootstrap"),
    "controlled-drift": ("controlled_study/run.py", "Matched fixed-entity drift, real known-entity and budget sensitivity"),
    "controlled-baselines": ("controlled_study/baseline.py", "Archived independent online MF baselines on controlled streams"),
    "controlled-real-stats": ("controlled_study/real_stats.py", "Paired real known-entity calendar block bootstrap"),
    "controlled-oracle": ("controlled_study/oracle.py", "Verify ideal generator relationship drift"),
    "controlled-budget": ("controlled_study/budget.py", "Calibration CPU budget and interval sensitivity"),
    "controlled-check": ("controlled_study/verify.py", "Verify matched schedules and pre-drift prediction equality"),
    "controlled-summary": ("controlled_study/summarize.py", "Paired controlled drift analysis"),
    "drift-prepare": ("drift_study/prepare.py", "Prepare calendar-stratified long streams"),
    "drift": ("drift_study/run.py", "Long-run dynamic geometry and PCA comparison"),
    "drift-control": ("drift_study/control.py", "Independent novel-support and trivial relation controls"),
    "drift-summary": ("drift_study/summarize.py", "Time-block paired analysis and geometry phases"),
    'raw-prepare': ('raw_study/prepare_new.py', 'Verify source hashes and select chronological disjoint streams'),
    'raw-study': ('raw_study/raw_study.py', 'Run raw-data study: specify rating or scale'),
    'raw-summary': ('raw_study/summarize.py', 'Recompute raw-data metrics and confidence intervals'),
    'raw-lifecycle': ('raw_study/lifecycle.py', 'Factorized online RP/PCA vs UIGS pilot'),
    'submission-baselines': ('submission_baselines.py', 'Dynamic cache rating controls and advanced baselines'),
    'submission-later': ('submission_future.py', 'Later nonoverlapping prequential rating segments'),
    'submission-check': ('submission_check.py', 'Read-only diagnostics replay check'),
    'submission-summary': ('submission_summary.py', 'Aggregate completed supplementary trials'),
    'submission-scale': ('submission_scale.py', 'Exact scale stress, including synthetic expansion'),
    'submission': ('submission_study.py', 'Q2 representation, ranking and multi-seed pilot'),
    'main': ('q2_study.py', 'Three seeds, temporal controls, full maintenance and four baselines'),
    'future': ('future_study.py', 'Strictly later streams'),
    'extended': ('extended_study.py', 'Continuous streams, six baselines and frozen relation scores'),
    'calendar': ('calendar_study.py', 'Long calendar-span expiry diagnostic'),
    'geometry': ('geometry_control.py', 'Matched no-metric-loss control'),
    'warmup': ('warmup_study.py', 'Sequential vs random-batch initialization'),
    'scale': ('benchmark.py', 'Compiled exact search pressure test'),
    'pilot': ('joint_study.py', 'Joint temporal kernel validation grid'),
    'temporal': ('temporal_study.py', 'Optional temporal ablation suite'),
    'analyze-main': ('analyze_q2.py', 'Recompute main metrics and paired intervals'),
    'analyze-extended': ('analyze_extended.py', 'Recompute extended metrics and intervals'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        epilog='\n'.join(f'{name}: {description}' for name, (_, description) in STUDIES.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('study', choices=STUDIES)
    # Forward arguments verbatim, including --help, to the original entry point.
    if len(sys.argv) > 1 and sys.argv[1] in STUDIES:
        script = Path(__file__).resolve().parent / STUDIES[sys.argv[1]][0]
        return subprocess.call([sys.executable, str(script), *sys.argv[2:]], cwd=script.parent)
    parser.parse_args()


if __name__ == '__main__':
    sys.exit(main())
