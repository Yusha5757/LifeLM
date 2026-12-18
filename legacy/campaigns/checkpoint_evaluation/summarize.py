"""Build the machine-readable report and reproducible metric summaries."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def read(name):
    return json.loads((HERE/name).read_text())

def rows(name):
    path = HERE/f'raw_{name}.jsonl'
    return [json.loads(line) for line in path.open()] if path.exists() else []

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()

def gen_summary(values):
    if not values:
        return {}
    n = len(values)
    return dict(n=n, eos=sum(r['eos'] for r in values), caps=sum(r['stop']=='max_tokens' for r in values),
                context_stops=sum(r['stop'] in ('context_limit','context') for r in values),
                repetition_stops=sum(r['stop']=='repetition' for r in values),
                role_echo=sum(r['role_echo'] for r in values),
                max_role_or_stop_sequence=sum(r['stop']=='stop_sequence' for r in values),
                mean_repeat4=statistics.mean(r['repeated4'] for r in values),
                median_answer_tokens=statistics.median(r['n'] for r in values),
                mean_answer_tokens=statistics.mean(r['n'] for r in values),
                median_seconds=statistics.median(r['seconds'] for r in values),
                visible_decode_tokens_per_second=sum(r['n'] for r in values)/sum(r['seconds'] for r in values),
                stops={reason:sum(r['stop']==reason for r in values) for reason in sorted({r['stop'] for r in values})})

def ce_summary(ce, ids):
    metrics = [r for key,r in ce.items() if key in ids]
    if not metrics:
        return {}
    n = sum(r['n'] for r in metrics)
    value = sum(r['sum'] for r in metrics)/n
    return dict(rows=len(metrics), answer_tokens=n, ce=value, ppl=math.exp(value),
                first_token_ce=statistics.mean(r['first'] for r in metrics),
                eos_ce=statistics.mean(r['eos'] for r in metrics))

def stage_summary(results, panel, grades, overlaps):
    if not results:
        return {}
    full = [r for r in results if r['name']!='ArmA'] or results
    ce_common = set.intersection(*(set(r['ce']) for r in full)) - overlaps
    generation_common = set.intersection(*({g['id'] for g in row['generations']} for row in full)) - overlaps
    if set(generation_common) != {r['id'] for r in panel} - overlaps:
        raise ValueError('Missing comparable full-window rows')
    ce_all = set.intersection(*(set(r['ce']) for r in results)) - overlaps
    generation_all = set.intersection(*({g['id'] for g in row['generations']} for row in results)) - overlaps
    group = {}
    for row in results:
        name = row['name']
        group[name] = {}
        for name_of_slice, available, available_ce in (
                ('full_2k',generation_common,ce_common),('common_with_ArmA',generation_all,ce_all)):
            if name_of_slice=='full_2k' and (name=='ArmA' and not generation_common<=
                                            {g['id'] for g in row['generations']}):
                continue
            s = group[name][name_of_slice] = {}
            categories = {'all':available} | {cat:{r['id'] for r in panel if r['cat']==cat} & available
                                              for cat in sorted({r['cat'] for r in panel})}
            for cat, ids in categories.items():
                generated = [r for r in row['generations'] if r['id'] in ids]
                if not generated:
                    continue
                applicable = ce_summary(row['ce'], ids & available_ce)
                points = {r['id']:grades.get(name,{}).get(r['id'],[0])[0] for r in generated}
                s[cat] = dict(objective=gen_summary(generated), teacher_forcing=applicable,
                              judgments=dict(complete=sum(v==2 for v in points.values()),
                                             partial=sum(v==1 for v in points.values()), points=points))
    return dict(excluded_overlap_ids=sorted(overlaps), full_context_ce_ids=sorted(ce_common),
                all_models_ce_ids=sorted(ce_all), results=group)

def eng_summary(items, judgments):
    out = {}
    for item in items:
        key = item['name']
        probe = item['engineering']
        per = judgments.get(key,{})
        out[key] = dict(
            presets=probe['presets'],
            decoding={p:gen_summary(rs)|dict(grades=per.get('decode',{}).get(p,{}))
                      for p,rs in probe['decoding'].items()},
            tools_exact=sum(x['tool_call_exact'] for x in probe['tool_calls']),
            tools_total=len(probe['tool_calls']),
            retrieval_judgments=per.get('retrieval',{}),
            retrieval_rank={f'top{k}':sum(any(hit['id']==r['source'] for hit in r['retrieved'][:k])
                                         for r in probe['retrieval'] if r['source']) for k in (1,2)},
            prompt_judgments=per.get('prompts',{}), memory_judgments=per.get('memory',{}),
            quantized_backend=probe['quantized_backend'], cpu={},
        )
        def signature(x):
            return (x['precision'], x['threads'], x['optimized'], x['id'])
        for config, grouped in itertools.groupby(sorted(probe['cpu'],key=signature),key=signature):
            grouped = list(grouped)
            first = [r['first_token_seconds']*1000 for r in grouped if r.get('first_token_seconds') is not None]
            out[key]['cpu']['/'.join(map(str,config))] = dict(gen_summary(grouped),
                median_first_token_ms=statistics.median(first) if first else None,
                prompt_tokens=grouped[0]['prompt_tokens'])
        fp32 = {r['id']:r for r in probe['cpu'] if r['precision']=='fp32' and r['optimized'] and r['threads']==4}
        for label, selected in [('uncached',[r for r in probe['cpu'] if not r['optimized']]),
                                ('dynamic_int8',[r for r in probe['cpu'] if r['precision']=='dynamic_int8' and r['trial']==0])]:
            out[key][label+'_parity'] = {r['id']:(r['ids']==fp32[r['id']]['ids'] and r['stop']==fp32[r['id']]['stop'])
                                         for r in selected}
    return out

def main():
    panel = read('panels.json')
    audit = read('audit_results.json')
    provenance = read('provenance_results.json')
    grades = read('semantic_grades.json')
    inventory = rows('inventory')
    stages = {key:rows(key) for key in ('a','b','b_ml','engineering')}
    for key in stages:
        ids = [r['weights_sha256'] for r in stages[key]]
        assert len(ids)==len(set(ids)),key
    overlap = {key for key, checks in provenance['rows'].items()
               if any(v[field] for v in checks.values() for field in v)}
    inference = ROOT/'lifelm_v02_week_3'
    archived = ROOT/'FCL05_R5_FINAL_RESULTS/fcl04-production/parity-fixed-code-r5/src/fcl03'
    active_sources = [inference/'transformer.py', archived/'generation.py', archived/'checkpointing.py']
    active_sources += [inference/'inference'/f'{name}.py' for name in
                       ('load_model','engine','sampling','stopping','prompting','rag','retrieval','quantization')]
    result = dict(
        date='2026-12-14', timezone='Asia/Karachi',
        environment={'cpu':'AMD Ryzen 7 PRO 5850U, 8 cores/16 threads','memory':'27 GiB reported',
                     'device':'CPU only','python':'3.12','torch':'2.15.0+cpu','tokenizers':'0.23.3',
                     'inter_op_threads':1,'stage_a_b_threads':4,
                     'timing_scope':'Warm run and cumulative process VmHWM. Concurrent evaluation can affect latency.'},
        active_source_hashes={str(path.relative_to(ROOT)):sha(path) for path in active_sources},
        identities=inventory, lineage=grades['lineage'], decision=grades['decision'],
        checkpoint_aliases={r['name']:[s['name'] for s in inventory if s['weights_sha256']==r['weights_sha256'] and s!=r]
                            for r in inventory},
        settings={'seed_engineering':42,'seed_alternate':7,'native_seed':'n/a for deterministic greedy',
                  'native_decode':'argmax, temperature 0, no penalties, no early repetition or role stopping',
                  'prompt':'User:/Assistant: except fixed engineering format arms',
                  'ce':'Token-weighted content CE from separate native BPE encoding of prompt and space-prefixed reference. PPL exp(CE). First/EOS CE are per-row averages; EOS excluded from content.',
                  'repeated4':'Occurrences belonging to repeated 4-grams divided by all generated 4-gram occurrences, excluding EOS; averaged per item.',
                  'rubric':grades['rubric']},
        panels=panel, provenance=provenance, archive_and_ledger=audit,
        stages={key:stage_summary(stages[key],panel[key]+(sum(panel['closed'],[]) if key=='b' else []),
                                  grades.get(key,{}),overlap & {r['id'] for r in panel[key]})
                for key in ('a','b','b_ml')},
        engineering=eng_summary(stages['engineering'],grades.get('engineering',{})),
        engineering_cpu_confirmation=read('cpu_confirmation.json'),
        retrieval_fixture_adjudication=grades['retrieval_fixture_adjudication'],
        deployment_loader_check=read('deployment_loader_check.json'),
        judgments={k:v for k,v in grades.items() if k in ('a','b','b_ml','engineering')},
        runs={key:{r['name']:{'wall_seconds':r['elapsed_seconds'],
                             'process_peak_mib':r['peak_process_rss_mib'],
                             'post_warm_rss_mib':r.get('warm_rss_mib'),
                             'generated_n':len(r.get('generations',[])),
                             'teacher_forced_n':len(r.get('ce',{})),
                             'answer_token_losses':r.get('ce',{}),
                             'prototype_case_groups':list(r.get('engineering',{}))}
                   for r in value} for key,value in stages.items()},
        raw_files={path.name:{'sha256':sha(path),'bytes':path.stat().st_size}
                   for path in sorted(HERE.iterdir()) if path.suffix in ('.py','.jsonl') or
                   path.name in ('panels.json','semantic_grades.json','audit_results.json','provenance_results.json',
                                 'cpu_confirmation.json','deployment_loader_check.json')},
    )
    (HERE/'FINAL_EXPERIMENT_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for key, stage in result['stages'].items():
        print('\n',key)
        for model,value in stage['results'].items():
            s = value.get('full_2k',value['common_with_ArmA'])['all']
            stats = s['objective']; ce=s['teacher_forcing']; review=s['judgments']
            print(model,stats['n'],review['complete'],review['partial'],stats['eos'],stats['caps'],
                  f"{stats['mean_repeat4']:.3f}",stats['median_answer_tokens'],
                  f"{ce.get('ce',float('nan')):.3f}",f"{ce.get('ppl',float('nan')):.2f}",
                  f"{stats['visible_decode_tokens_per_second']:.1f}")

if __name__=='__main__':
    main()
