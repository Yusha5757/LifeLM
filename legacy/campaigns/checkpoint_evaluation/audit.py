"""Read-only exposure accounting and frozen control summaries."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R5 = ROOT / 'FCL05_R5_FINAL_RESULTS/fcl04-production'
RUN = R5 / 'run'

def checksum(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def read(path):
    return json.loads(path.read_text())

def load_receipts():
    db = RUN / 'exposure.sqlite3'
    with sqlite3.connect(db.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as connection:
        assert connection.execute('PRAGMA quick_check').fetchone() == ('ok',)
        attempts = [(phase, i, status, json.loads(receipt)) for phase, i, status, receipt
                    in connection.execute('SELECT phase, idx, status, receipt FROM attempts ORDER BY phase, idx')]
        events = connection.execute('SELECT phase,reason,cursor,created FROM recoveries ORDER BY created').fetchall()
        run = {key: json.loads(value) for key, value in connection.execute('SELECT key,value FROM run')}
    return attempts, events, run

def totals(rows):
    result = {'attempts':len(rows), 'statuses':dict(Counter(row[2] for row in rows))}
    for field in ('by_capability', 'by_source', 'eos_by_capability', 'eos_by_source', 'streams', 'replay'):
        summed = Counter()
        for _, _, _, receipt in rows:
            summed.update(receipt[field])
        result[field] = dict(summed)
    result['encoded_update_steps'] = sum(row[3]['steps'] for row in rows)
    return result

def eval_summary(metrics, retention):
    keys = ('n','repeat4','eos_rate','termination_rate','max_length_hit_rate','first_token_correct',
            'median_answer_tokens','mean_answer_tokens','pairs','both_correct','changed','role_echo_rate')
    return dict(retention=retention,
                generation={name:{key:metrics[name][key] for key in keys if key in metrics[name]}
                            for name in ('greedy','ml_long_generation','closed_loop','native_context_pairs')},
                public=metrics['public'])

def main():
    attempts, events, run = load_receipts()
    t = read(RUN / 'terminal.json')
    r3, r4 = run['r3_terminal']['stages']['sft'], run['r4_terminal']['stages']['sft']
    bounds = {n:read(RUN / f'boundaries/attempt-{n:07d}.json') for n in (320,400)}
    assert all(bounds[400]['evaluation'][k] == t['stages']['sft']['evaluation'][k]
               for k in ('greedy','closed_loop','ml_long_generation','public'))
    assert bounds[400]['retention'] == t['stages']['sft']['retention']
    sft = [row for row in attempts if row[0]=='sft']
    assert [r[1] for r in sft] == list(range(400))
    prefixes = {str(n):totals(sft[:n]) for n in (40,240,320,360,400)}
    r5 = totals(sft[240:])
    startup = totals([row for row in attempts if row[0]=='startup'])
    terminal_retained = totals([row for row in sft if row[2]=='retained'])
    for field, key in [('by_capability','consumed_by_capability'),('streams','consumed_streams'),
                       ('replay','consumed_replay'),('eos_by_capability','consumed_eos_by_capability')]:
        assert prefixes['400'][field] == t['exposure']['sft'][key]
        assert startup[field] == t['exposure']['startup'][key]
    assert terminal_retained['by_capability']==t['exposure']['sft']['retained_by_capability']
    f3 = read(ROOT / 'FCL03_FINAL_RESULTS/fcl03_outputs/reports/final_summary.json')
    log = ROOT / 'FCL05_R5_FINAL_RESULTS/notebooke8ac98695c.log'
    result = {
        'source_hashes':{str(path.relative_to(ROOT)):checksum(path) for path in
                         [RUN/'exposure.sqlite3', RUN/'terminal.json', RUN/'r5_resume.json',
                          RUN/'boundaries/attempt-0000320.json', RUN/'boundaries/attempt-0000400.json', log]},
        'campaign':{'notebook':'yusha77/notebooke8ac98695c','script_version':382420848,
                    'reason':t['reason'],'planned_attempts':541,'kaggle_wall_seconds_reported':533.6,
                    'selected':t['selected'],'reported_retained_updates':t['stages']['sft']['retained_updates'],
                    'resume':{k:v for k,v in t['resume'].items() if k!='boundary_observation'},
                    'recoveries':events,
                    'terminal_metric_identity':'Terminal stages.sft metrics match boundary 400. Its native receipt identifies the restored A240 export.'},
        'exposure':{'production_prefixes_in_checkpoint_lineage':prefixes,'startup':startup,
                    'r5_only_attempts_241_400':r5,'terminal_ledger_retained':terminal_retained,
                    'terminal_ledger_report':t['exposure'],
                    'note':'Prefix totals use zero-based ledger cursor ranges [0,n). R4 and R5 adopted native milestones with fresh optimizer/scaler and no replay of consumed attempts. Historical statuses remain preserved.'},
        'fcl04_archived':{'s075':eval_summary(t['baseline']['parent'],t['baseline']['parent_retention']),
                          'A40':eval_summary(r3['evaluation'],r3['retention']),
                          'A240':eval_summary(r4['evaluation'],r4['retention']),
                          'A320':eval_summary(bounds[320]['evaluation'],bounds[320]['retention']),
                          'A400':eval_summary(bounds[400]['evaluation'],bounds[400]['retention'])},
        'boundary_actions':{str(n):bounds[n]['behavior'] for n in (320,400)},
        'fcl03_progress':f3['progress'],
    }
    (HERE/'audit_results.json').write_text(json.dumps(result, indent=2)+'\n')
    for n, prefix in prefixes.items():
        print(n, prefix['by_capability'], prefix['streams'], prefix['replay'])

if __name__=='__main__':
    main()
