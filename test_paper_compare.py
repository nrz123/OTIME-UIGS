"""Packaging-level tests. The archive is a fixture, never new experimental evidence."""
import csv
import json
import shutil
import pytest
from paper_compare import ROOT, REF, report, read, write


def test_archive_display_mapping(tmp_path):
    out=tmp_path/'format_check'
    report(ROOT/'paper_results',out,archive_check=True)
    assert json.loads((out/'report.json').read_text())['mode']=='archive_format_check_only'
    for n in range(2,9):
        assert read(out/'reproduced'/f'Table_{n:02d}.csv')==read(REF/f'Table_{n:02d}.csv')
    rows=list(csv.DictReader((out/'cell_comparison.csv').open(encoding='utf-8')))
    assert len(rows)==177 and all(r['delta'] in ('0','0 / 0') for r in rows)
    assert sum(r['status']=='timing_only' for r in rows)==54
    assert not json.loads((out/'report.json').read_text())['additional_aggregates_missing_or_schema_mismatch']


def test_changed_local_metrics_are_not_replaced(tmp_path):
    fixture=tmp_path/'synthetic_local_fixture';shutil.copytree(ROOT/'paper_results',fixture)
    p=fixture/'cross_study/rating_summary.csv';rows=read(p)
    rows[1][rows[0].index('rmse')]='1.25';rows[1][rows[0].index('cpu_ms')]='123.45';write(p,rows)
    out=tmp_path/'comparison';report(fixture,out)
    local=read(out/'reproduced/Table_05.csv')
    assert local[1][:3]==['OTIME','1.25000','123.45']
    with (out/'cell_comparison.csv').open(encoding='utf-8') as f:
        result=list(csv.DictReader(f))
    matches=[r for r in result if r['table']=='5' and r['row_key']=='OTIME']
    assert matches[0]['status']=='display_difference' and matches[1]['status']=='timing_only'


def test_missing_rows_fail_and_archive_needs_explicit_flag(tmp_path):
    with pytest.raises(ValueError,match='Archived data'):
        report(ROOT/'paper_results',tmp_path/'unlabelled')
    fixture=tmp_path/'synthetic_local_fixture';shutil.copytree(ROOT/'paper_results',fixture)
    p=fixture/'cross_study/geometry_summary.csv';rows=read(p);write(p,[rows[0],*rows[2:]])
    with pytest.raises(ValueError,match='exactly one row'):
        report(fixture,tmp_path/'incomplete')
    assert not (tmp_path/'incomplete').exists()
