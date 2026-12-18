"""Read-only LifeLM CPU comparison. Run from any directory with the LifeLM Python."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R5 = ROOT / 'FCL05_R5_FINAL_RESULTS/fcl04-production'
RUN = R5 / 'run/sft'
DATA = R5 / 'context-fixed-data'
F3 = ROOT / 'FCL03_FINAL_RESULTS/fcl03_outputs'
SFT = ROOT / 'LIFE_LM_SFT/AUTONOMOUS_SESSION_V2_1/lifelm_autonomous_v2_1/candidates'
S2 = ROOT / 'LIFE_LM TRAINING/SESSION_2_FINAL_OUTPUT/lifelm_autonomous_session2/candidates'
sys.path[:0] = [str(ROOT), str(R5 / 'parity-fixed-code-r5/src')]

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from fcl03.checkpointing import weights_digest
from fcl03.generation import generate, repeated_4gram_rate, role_marker_echo
from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_v02_week_3.inference.engine import generate_ids
from lifelm_v02_week_3.inference.prompting import format_prompt
from lifelm_v02_week_3.inference.retrieval import retrieve_bm25

PATHS = {
    'Base': ROOT / 'LIFE_LM TRAINING/KAGGLE_FINAL_Training_for_real_this_Time/FINAL_KAGGLE_TRAINING_11hr/best_model.pt',
    'Blend': ROOT / 'independent-research/FCL-01/blend_75_25.pt',
    'ArmA': ROOT / 'independent-research/FCL-01/checkpoints/arm_a_final.pt',
    'SFT64': ROOT / 'independent-research/FCL-02/checkpoints/sft64.pt',
    'S512': ROOT / 'LIFE_LM_SFT/attempt-000008.zip',
    'Foundation': SFT / 'foundation-lora/native.pt',
    'Online': SFT / 'all-online-traces/native.pt',
    'Long4': SFT / 'long4-frequency-ramp/native.pt',
    'Signed': S2 / 'signed-and-quantity/native.pt',
    'Context8': S2 / 'context-8k-lora/native.pt',
    's075': ROOT / 'independent-research/FCL-04-GPU/attachments/FCL04_S075_NATIVE.pt',
    'F3Final': F3 / 'final_candidates/final.pt',
    'A40': Path('/tmp/lifelm-fcl04-r3/fcl04-production/run/sft/milestones/review-required-40.pt'),
    'A240': RUN / 'final_candidates/sft.pt',
    'A320': RUN / 'milestones/retention-safe-320.pt',
    'A360': RUN / 'recovery_rolling/resume-a0000360.pt',
    'A400': RUN / 'milestones/retention-safe-400.pt',
}
ALIASES = {
    'Base copy': ROOT / 'independent-research/FCL-01/base.pt',
    's075 recovery': F3 / 'recovery_safe/safe_best.pt',
    'A240 milestone': RUN / 'milestones/review-required-240.pt',
    'A240 R4 milestone': Path('/tmp/lifelm-fcl04-r4/fcl04-production/run/sft/milestones/review-required-240.pt'),
    'A240 R5 adoption': next((RUN / 'recovery_safe').glob('durable-*.pt')),
    'A400 recovery': RUN / 'recovery_rolling/resume-pending-eval-0000400.pt',
    'F3 rolling 7700': F3 / 'recovery_rolling/resume-u00007700.pt',
    'F3 rolling 7750': F3 / 'recovery_rolling/resume-u00007750.pt',
    'ArmB CPT': ROOT / 'independent-research/FCL-01/checkpoints/arm_b_cpt_final.pt',
    'ArmB Final': ROOT / 'independent-research/FCL-01/checkpoints/arm_b_final.pt',
    'S512 attempt16': ROOT / 'LIFE_LM_SFT/attempt-000016.zip',
    'S512 attempt32': ROOT / 'LIFE_LM_SFT/attempt-000032.zip',
}
DEFAULT_A = 'Base Blend ArmA S512 Foundation Online Long4 Signed Context8 s075 F3Final A40 A240 A320 A360 A400'.split()
TOKENIZER_FILE = DATA / 'tokenizer.json'
TOKENIZER_HASH = '157139295bf7fc4c8e6251bc1517e1ca90ea1fe869956d67f3bf72bc429891ec'

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def load(path):
    # These are the owner's local artifacts. This also handles legacy recovery metadata.
    try:
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    except (RuntimeError, __import__('pickle').UnpicklingError):
        return torch.load(path, map_location='cpu', weights_only=False, mmap=True)

def identity(name, path, ckpt):
    state = ckpt['model']
    digest = weights_digest(state)
    expected = ckpt.get('weights_sha256')
    sidecar = path.with_suffix('.json')
    receipt = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    checksum = sha(path)
    for observed, recorded in [(digest, expected), (digest, receipt.get('weights_sha256')),
                               (checksum, receipt.get('sha256'))]:
        if recorded:
            assert observed == recorded, (name, observed, recorded)
    meta = {}
    for key in ('step', 'tag', 'kind', 'format', 'base_sha256', 'identity', 'posttrain_identity',
                'attempt', 'boundary', 'context_profile', 'progress', 'posttrain_progress', 'totals'):
        value = ckpt.get(key)
        if value is not None:
            meta[key] = value
    return dict(name=name, path=str(path), bytes=path.stat().st_size, file_sha256=checksum,
                weights_sha256=digest, config=ckpt.get('model_config'),
                state_numel=sum(t.numel() for t in state.values()),
                dtype_counts={str(d):sum(t.numel() for t in state.values() if t.dtype==d)
                              for d in {t.dtype for t in state.values()}},
                optimizer_present=ckpt.get('optimizer') is not None, keys=list(ckpt),
                receipt=receipt, metadata=meta)

def append(path, data):
    with path.open('a') as handle:
        handle.write(json.dumps(data, default=str, ensure_ascii=False) + '\n')

def last_memory():
    with open('/proc/self/status') as status:
        return next(int(line.split()[1]) / 1024 for line in status if line.startswith('VmRSS:'))

def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids

def prompt_for(task, history=None):
    if 'prompt' in task:
        return task['prompt']
    turns = list(history if history is not None else task.get('history', []))
    return ''.join(f'User: {u}\nAssistant: {a}\n' for u, a in turns) + f"User: {task['q']}\nAssistant:"

@torch.inference_mode()
def ce_batch(model, tokenizer, tasks):
    rows = []
    for task in tasks:
        if not task.get('ref'):
            continue
        prefix = encode(tokenizer, prompt_for(task))
        answer = encode(tokenizer, ' ' + task['ref'])
        if len(prefix) + len(answer) > model.config['context_length']:
            continue
        rows.append((task['id'], prefix, answer))
    result = {}
    for i in range(0, len(rows), 4):
        batch = rows[i:i+4]
        seqs = [prefix + answer for _, prefix, answer in batch]
        length = max(map(len, seqs))
        batch_ids = torch.tensor([seq + [0] * (length-len(seq)) for seq in seqs])
        logits = model(batch_ids, use_precomputed_rope=True)
        for j, (name, prefix, answer) in enumerate(batch):
            pos = len(prefix)-1
            losses = F.cross_entropy(logits[j,pos:pos+len(answer)].float(), torch.tensor(answer), reduction='none')
            result[name] = dict(n=len(answer), sum=float(losses.sum()), first=float(losses[0]),
                                eos=float(-logits[j,pos+len(answer)].float().log_softmax(0)[0]))
    return result

def one(model, tokenizer, task, native=True, mode=None, history=None):
    prompt = prompt_for(task, history)
    ids = encode(tokenizer, prompt)
    budget = task['max']
    timings = {}
    started = time.perf_counter()
    if native:
        out = generate(model, ids, budget)
        answer, stop = out.answer_ids, out.stop
    else:
        answer, stop = generate_ids(model, ids, eos_id=0, tokenizer=tokenizer, vocab_size=16384,
                                    max_new_tokens=budget, timings=timings, **mode)
    elapsed = time.perf_counter() - started
    if timings.get('first_token_at') is not None:
        timings['first_token_seconds'] = timings.pop('first_token_at') - started
    reply = tokenizer.decode(answer)
    return dict(id=task['id'], category=task['cat'], prompt=prompt, reference=task.get('ref'),
                answer=reply, ids=answer, prompt_tokens=len(ids), n=len(answer), budget=budget,
                repeated4=repeated_4gram_rate(answer), role_echo=role_marker_echo(reply),
                eos=stop=='eos', stop=stop, seconds=elapsed, **timings)

def mk_model(checkpoint):
    config = checkpoint['model_config']
    with torch.device('meta'):
        model = LifeLMGPT(config)
    model.load_state_dict(checkpoint['model'], strict=True, assign=True)
    from lifelm_v02_week_3.transformer import build_rope_tables
    model.rope_cos, model.rope_sin = build_rope_tables(config['context_length'], config['d_model']//config['num_heads'])
    assert next(model.parameters()).device.type == 'cpu'
    return model.eval()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['a','b','b_ml','inventory','engineering'])
    parser.add_argument('names', nargs='*')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    assert sha(TOKENIZER_FILE) == TOKENIZER_HASH
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    assert tokenizer.get_vocab_size() == 16384 and tokenizer.token_to_id('<|endoftext|>') == 0
    lookup = PATHS | ALIASES
    names = args.names or (list(lookup) if args.stage == 'inventory' else DEFAULT_A)
    output = HERE / f'raw_{args.stage}.jsonl'
    seen = set()
    if output.exists():
        seen = {json.loads(line)['name'] for line in output.open()}
    panel = json.loads((HERE / 'panels.json').read_text())
    evaluated_digests = set()
    for name in names:
        if name in seen:
            continue
        ckpt = load(lookup[name])
        item = identity(name, lookup[name], ckpt)
        if args.stage == 'inventory':
            append(output, item)
            print(name, item['weights_sha256'], flush=True)
            continue
        if item['weights_sha256'] in evaluated_digests:
            raise ValueError(f'Duplicate evaluation: {name}')
        evaluated_digests.add(item['weights_sha256'])
        model = mk_model(ckpt)
        item.update(torch=torch.__version__, threads=args.threads, tokenizer_sha256=TOKENIZER_HASH)
        started = time.perf_counter()
        if args.stage == 'engineering':
            from engineering_probe import engineering
            item['engineering'] = engineering(model, tokenizer, one, panel)
        else:
            tasks = panel[args.stage]
            # Warm weight pages off the clock, using a short forward.
            with torch.inference_mode():
                model(torch.tensor([[5, 7, 9]]), last_token_only=True)
            item['warm_rss_mib'] = last_memory()
            item['ce'] = ce_batch(model, tokenizer, tasks)
            limit = model.config['context_length']
            generated = [one(model, tokenizer, task) for task in tasks
                         if len(encode(tokenizer, prompt_for(task))) + task['max'] <= limit]
            if args.stage == 'b':
                for chat in panel['closed']:
                    history = []
                    for task in chat:
                        if len(encode(tokenizer, prompt_for(task, history))) + task['max'] > limit:
                            break
                        row = one(model, tokenizer, task, history=history)
                        generated.append(row)
                        history.append((task['q'], row['answer']))
            item['generations'] = generated
        item['elapsed_seconds'] = time.perf_counter()-started
        item['peak_process_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        append(output, item)
        print(name, item['weights_sha256'][:12], round(item['elapsed_seconds'],2), flush=True)
        del model, ckpt

if __name__ == '__main__':
    main()
