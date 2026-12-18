"""LifeLM reviewed continuation. No training or writes at import time.
Run through life-lm-training-reviewed.ipynb or pass a JSON config on the CLI.
Original architecture, tokenizer, AdamW groups, and sampling distribution preserved.
"""
from pathlib import Path
from dataclasses import dataclass, asdict
from contextlib import nullcontext
import copy, hashlib, json, math, os, random, shutil, sys, time, uuid
import numpy as np
import torch
import torch.nn.functional as F
from preserved_transformer import LifeLMGPT
from preserved_batches import TokenBatcher
from preserved_config import MODEL_CONFIG

CATEGORIES = ('math', 'ml', 'english')
WEIGHTS = (.45, .40, .15)
EXPECTED_PARENT_SHA = '0b74ba84d05600d58c47a0a268f68504001677365144a8d8f4cb274265edb6cc'
SCHEMA = 2
EXPECTED_PARAMS = 99631744

@dataclass
class Config:
    checkpoint: str
    data_root: str
    output_parent: str = '/kaggle/working/lifelm_reviewed'
    device: str = 'cuda:0'
    precision: str = 'fp16'
    micro_batch: int = 1
    additional_updates: int = 150
    run_hours: float = .40
    save_margin_seconds: float = 120
    eval_every: int = 100
    save_every: int = 100
    log_every: int = 10
    policy: str = 'constant'  # constant for A/B; plateau for chosen long continuation
    target_lr: float | None = None  # None preserves restored LR; 6e-5 is a TRIAL only
    ramp_updates: int = 100
    min_lr: float = 1e-5
    patience: int = 4
    cooldown: int = 2
    min_delta: float = .002
    early_stop_checks: int = 16
    backup_dir: str | None = None  # Existing PRIVATE persistent filesystem mount
    verify_parent_sha: bool = True
    allow_environment_change: bool = False


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def durable_replace(tmp, dest):
    os.replace(tmp, dest)
    fd = os.open(str(Path(dest).parent), os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def atomic_json(path, obj):
    path = Path(path); tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('x') as f:
            json.dump(obj, f, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())
        durable_replace(tmp, path)
    finally: tmp.unlink(missing_ok=True)


def atomic_copy(source, dest):
    source, dest = Path(source), Path(dest)
    if source.resolve() == dest.resolve(): raise ValueError('Copy cannot replace its source')
    tmp = dest.with_name(dest.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with source.open('rb') as src, tmp.open('xb') as out:
            shutil.copyfileobj(src, out, 8 * 1024 * 1024); out.flush(); os.fsync(out.fileno())
        durable_replace(tmp, dest)
    finally: tmp.unlink(missing_ok=True)


def atomic_link(source, dest):
    tmp = Path(dest).with_name(Path(dest).name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        os.link(source, tmp); durable_replace(tmp, dest)
    finally: tmp.unlink(missing_ok=True)


def save_checkpoint(payload, directory, best=False):
    """Only call at a complete update boundary. Failed save leaves latest intact."""
    directory = Path(directory); latest = directory / 'latest.pt'
    tmp = directory / ('checkpoint.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('xb') as f:
            torch.save(payload, f); f.flush(); os.fsync(f.fileno())
        if latest.exists(): atomic_link(latest, directory / 'previous.pt')
        durable_replace(tmp, latest)
        if best: atomic_link(latest, directory / 'best.pt')
    finally: tmp.unlink(missing_ok=True)
    return latest


def environment(device):
    return {'torch': str(torch.__version__), 'numpy': str(np.__version__),
            'cuda': torch.version.cuda, 'device': str(device),
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}


def provenance(data_root):
    root, here = Path(data_root), Path(__file__).parent
    paths = {'manifest': root/'manifest.json', 'tokenizer': root.parent/'bpe_16k/tokenizer.json',
             'transformer': here/'preserved_transformer.py', 'train_config': here/'preserved_config.py',
             'batcher': here/'preserved_batches.py'}
    return {k:file_hash(v) for k,v in paths.items()}


def inspect_data(root, vocab):
    """Hash/range-check train and validation only. Never open test data."""
    root = Path(root); manifest = json.loads((root/'manifest.json').read_text())
    result = {}
    for category in CATEGORIES:
        for split in ('train', 'validation'):
            p = root/category/(split+'.bin')
            matches = [v for v in manifest if v['category']==category and v['split']==split]
            if len(matches)!=1: raise ValueError('Manifest entry missing/duplicated')
            entry = matches[0]
            if entry['dtype']!='uint16_little_endian' or p.stat().st_size != 2*entry['tokens']:
                raise ValueError('Token length/dtype differs from manifest')
            data = np.memmap(p, dtype='<u2', mode='r')
            for start in range(0, len(data), 4_000_000):
                if int(data[start:start+4_000_000].max()) >= vocab:
                    raise ValueError('Out-of-vocabulary token')
            result[f'{category}/{split}'] = {'tokens':len(data), 'sha256':file_hash(p)}
    return result


def fixed_windows(lengths, context, seed=20261117):
    """Disjoint target windows on a grid; primary 40 + confirmation 80.
    Confirmation is also validation, NOT an untouched final test set.
    """
    rng=np.random.default_rng(seed); primary=[]; confirm=[]
    for category, count in zip(CATEGORIES,(18,16,6)):
        eligible=(lengths[category]-1)//context
        if eligible < 3*count: raise ValueError('Validation split too short for disjoint panels')
        chosen=rng.choice(eligible, size=3*count, replace=False)
        rows=[{'category':category,'start':int(i)*context} for i in chosen]
        primary.extend(rows[:count]); confirm.extend(rows[count:])
    return {'version':1,'context':context,'seed':seed,'weights':list(WEIGHTS),
            'primary':primary,'confirmation':confirm}


def autocast_context(device, precision):
    if precision=='fp32': return nullcontext()
    return torch.autocast(device_type=device.type, dtype={'fp16':torch.float16,'bf16':torch.bfloat16}[precision])


@torch.inference_mode()
def evaluate(model, streams, panel, context, device, precision, batch_size=1):
    was_training=model.training; model.eval(); sums={c:0. for c in CATEGORIES}; counts={c:0 for c in CATEGORIES}; rows=[]
    try:
        for k in range(0,len(panel),batch_size):
            selected=panel[k:k+batch_size]
            x=torch.from_numpy(np.stack([np.array(streams[r['category']][r['start']:r['start']+context],dtype=np.int64) for r in selected])).to(device)
            y=torch.from_numpy(np.stack([np.array(streams[r['category']][r['start']+1:r['start']+context+1],dtype=np.int64) for r in selected])).to(device)
            with autocast_context(device,precision):
                logits=model(x)
                losses=F.cross_entropy(logits.flatten(0,1).float(), y.flatten(), reduction='none').reshape(len(selected),context)
            values=losses.double().sum(dim=1).cpu().tolist()
            for row,total in zip(selected,values):
                if not math.isfinite(total): raise FloatingPointError('Nonfinite validation')
                sums[row['category']]+=total;counts[row['category']]+=context
                rows.append({**row,'nll':total/context})
        per={c:sums[c]/counts[c] for c in CATEGORIES}
        mean=sum(w*per[c] for c,w in zip(CATEGORIES,WEIGHTS))
        return {'nll':mean,'ppl_bpe':math.exp(mean) if mean<700 else None,
                'per_category':per,'target_tokens':sum(counts.values()),'windows':rows}
    finally: model.train(was_training)


def train_update(model, optimizer, scaler, batcher, device, precision, effective_batch=32):
    if effective_batch % batcher.batch_size: raise ValueError('Microbatch must divide 32')
    accumulation=effective_batch//batcher.batch_size
    model.train(); optimizer.zero_grad(set_to_none=True)
    total=torch.zeros((),device=device,dtype=torch.float32)
    for _ in range(accumulation):
        x,y=batcher.next_batch();x=x.to(device);y=y.to(device)
        with autocast_context(device,precision):
            logits=model(x)
            loss=F.cross_entropy(logits.flatten(0,1).float(),y.flatten())
        # Check before backward/step, not after mutating optimizer state.
        if not torch.isfinite(loss).item(): raise FloatingPointError('Nonfinite loss; no optimizer step made')
        total+=loss.detach()/accumulation
        scaler.scale(loss/accumulation).backward()
    scaler.unscale_(optimizer)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    norm_value=float(norm)
    if not math.isfinite(norm_value):
        # Unscale already recorded overflow; update scale without calling optimizer.
        if scaler.is_enabled(): scaler.update()
        else: raise FloatingPointError('Nonfinite FP32/BF16 gradient; no optimizer step made')
        optimizer.zero_grad(set_to_none=True)
        return float(total),norm_value,True
    old=scaler.get_scale();scaler.step(optimizer);scaler.update()
    skipped=scaler.get_scale()<old
    optimizer.zero_grad(set_to_none=True)
    return float(total),norm_value,skipped


class LRController:
    """One LR owner. Optional one-time ramp; plateau acts only after ramp ends."""
    def __init__(self,optimizer,cfg):
        self.optimizer=optimizer; self.policy=cfg.policy;self.target=cfg.target_lr;self.ramp=cfg.ramp_updates
        self.start=[g['lr'] for g in optimizer.param_groups];self.done=0;self.seeded=False
        self.scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,
            patience=cfg.patience,threshold=cfg.min_delta,threshold_mode='abs',cooldown=cfg.cooldown,min_lr=cfg.min_lr)
    def before_update(self):
        if self.target is not None and self.done<self.ramp:
            fraction=(self.done+1)/self.ramp
            for g,base in zip(self.optimizer.param_groups,self.start):g['lr']=base+(self.target-base)*fraction
    def success(self):self.done+=1
    def observe(self,metric):
        if not math.isfinite(metric):raise ValueError('Nonfinite scheduler metric')
        if self.policy=='plateau' and (self.target is None or self.done>=self.ramp):
            self.scheduler.step(metric);self.seeded=True
    def state_dict(self):
        return {'policy':self.policy,'target':self.target,'ramp':self.ramp,'start':self.start,
                'done':self.done,'seeded':self.seeded,'scheduler':self.scheduler.state_dict()}
    def load_state_dict(self,s):
        for k in ('policy','target','ramp','start','done','seeded'):setattr(self,k,s[k])
        self.scheduler.load_state_dict(s['scheduler'])


def validate_checkpoint(c,model):
    if c['model_config']!=model.config:raise ValueError('Architecture mismatch')
    if c['step']!=c['successful_updates']+c['skipped_updates']:raise ValueError('Counters inconsistent')
    if list(c['model'])!=list(model.state_dict()):raise ValueError('Model key/order mismatch')
    for name,p in model.state_dict().items():
        old=c['model'][name]
        if old.shape!=p.shape or old.dtype!=p.dtype:raise ValueError('Parameter shape/dtype mismatch: '+name)
        if not torch.isfinite(old).all():raise ValueError('Nonfinite parent parameter')
    groups=c['optimizer']['param_groups']
    if len(groups)!=1 or len(groups[0]['params'])!=len(list(model.parameters())):raise ValueError('Unexpected optimizer mapping')
    for ident,p in zip(groups[0]['params'],model.parameters()):
        s=c['optimizer']['state'][ident]
        if int(s['step'])!=c['successful_updates']:raise ValueError('Adam counter mismatch')
        for key in ('exp_avg','exp_avg_sq'):
            if s[key].shape!=p.shape or not torch.isfinite(s[key]).all():raise ValueError('Invalid Adam moments')
        if (s['exp_avg_sq']<0).any():raise ValueError('Negative second moment')


def restore_rng(c,batcher,device,allow_device_count_change=False):
    batcher.rng.bit_generator.state=copy.deepcopy(c['train_rng'])
    random.setstate(c['python_rng']);torch.set_rng_state(c['torch_cpu_rng'])
    if device.type=='cuda':
        states=c['torch_cuda_rng']
        if len(states)!=torch.cuda.device_count():
            if not allow_device_count_change or device.index not in (None,0):
                raise ValueError('GPU count changed; explicit environment migration required (cuda:0 only)')
            torch.cuda.set_rng_state(states[0],device=device)
        else: torch.cuda.set_rng_state_all(states)


def write_metric(path,record):
    with Path(path).open('a') as f:
        f.write(json.dumps(record,allow_nan=False)+'\n');f.flush()


def run(cfg):
    started=time.monotonic();device=torch.device(cfg.device)
    if cfg.policy not in ('constant','plateau') or cfg.precision not in ('fp32','fp16','bf16'):raise ValueError('Unsupported policy/precision')
    if cfg.micro_batch not in (1,2,4,8,16,32):raise ValueError('Microbatch must divide 32')
    if min(cfg.additional_updates,cfg.eval_every,cfg.save_every,cfg.log_every)<1:raise ValueError('Positive intervals required')
    if cfg.run_hours*3600<=cfg.save_margin_seconds:raise ValueError('No training time after reserve')
    if cfg.target_lr is not None and (cfg.ramp_updates<1 or not math.isfinite(cfg.target_lr) or cfg.target_lr<=0):raise ValueError('Invalid LR trial')
    if cfg.run_hours>1 and not cfg.backup_dir:raise ValueError('Long runs require a PRIVATE persistent backup_dir; see protocol')
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if device.type!='cuda' and cfg.precision!='fp32':raise ValueError('CPU verification uses FP32')
    if cfg.precision=='bf16' and not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('Native BF16 unsupported on this GPU')
    parent=Path(cfg.checkpoint).resolve();parent_sha=file_hash(parent)
    c=torch.load(parent,map_location='cpu',weights_only=True,mmap=True)
    legacy=c.get('schema_version') is None
    if legacy and cfg.verify_parent_sha and EXPECTED_PARENT_SHA and parent_sha!=EXPECTED_PARENT_SHA:
        raise ValueError('Not the audited cycle-19288 checkpoint')
    source_hashes=provenance(cfg.data_root)
    if c['source_hashes']!=source_hashes:raise ValueError('Frozen source/tokenizer/manifest mismatch')
    print('Checking all train/validation bytes and token IDs; test split is untouched.',flush=True)
    data_fingerprint=inspect_data(cfg.data_root,MODEL_CONFIG['vocab_size'])
    if not legacy and data_fingerprint!=c['data_fingerprint']:raise ValueError('Training/validation token bytes changed')
    # Legacy had no token-bin hashes. First migration establishes, not retroactively proves, them.
    code_hash=file_hash(__file__)
    recipe={k:getattr(cfg,k) for k in ('precision','micro_batch','policy','target_lr','ramp_updates','min_lr','patience','cooldown','min_delta','eval_every','early_stop_checks')}
    env=environment(device)
    if not legacy:
        if c['schema_version']!=SCHEMA or c['recipe']!=recipe:raise ValueError('Resume recipe changed; use the exact saved recipe')
        if c['implementation_sha256']!=code_hash:raise ValueError('Continuation code changed')
        if c['environment']!=env and not cfg.allow_environment_change:raise ValueError('Environment changed; review then set allow_environment_change=True')
    model=LifeLMGPT(MODEL_CONFIG)
    if sum(p.numel() for p in model.parameters())!=EXPECTED_PARAMS:raise ValueError('Parameter count mismatch')
    validate_checkpoint(c,model);model.load_state_dict(c['model'],strict=True);model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c['optimizer']['param_groups'][0]['lr'])
    controller=LRController(optimizer,cfg) # scheduler must exist before optimizer restore
    if not legacy:controller.load_state_dict(c['controller'])
    optimizer.load_state_dict(c['optimizer']) # retains groups, betas, eps, decay, moment/step tensors
    scaler=torch.amp.GradScaler(device.type,enabled=(cfg.precision=='fp16'))
    if scaler.is_enabled():scaler.load_state_dict(c['scaler'])
    batcher=TokenBatcher(split='train',context_length=MODEL_CONFIG['context_length'],batch_size=cfg.micro_batch,data_root=cfg.data_root)
    streams={cat:np.memmap(Path(cfg.data_root)/cat/'validation.bin',dtype='<u2',mode='r') for cat in CATEGORIES}
    panel=fixed_windows({k:len(v) for k,v in streams.items()},MODEL_CONFIG['context_length']) if legacy else c['validation_panel']
    if not legacy and json_hash(panel)!=c['validation_panel_sha256']:raise ValueError('Validation panel corrupt')
    restore_rng(c,batcher,device,cfg.allow_environment_change)
    state={k:c[k] for k in ('step','successful_updates','skipped_updates','last_loss','last_val_loss')}
    state.update(copy.deepcopy(c.get('monitor',{'best_loss':None,'best_step':None,'anchor_loss':None,'bad_checks':0,'consecutive_skips':0,'last_eval_success':None})))
    old_val_rng=copy.deepcopy(c['val_rng'])
    run_dir=Path(cfg.output_parent)/('run-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True,exist_ok=False)
    if run_dir.resolve() in parent.parents:raise ValueError('Output overlaps parent checkpoint')
    metrics=run_dir/'metrics.jsonl';atomic_json(run_dir/'config.json',asdict(cfg));atomic_json(run_dir/'validation_panel.json',panel)
    atomic_json(run_dir/'provenance.json',{'parent_sha256':parent_sha,'parent_path':str(parent),'source_hashes':source_hashes,'data_fingerprint':data_fingerprint,'environment':env,'legacy_bin_hashes_absent':legacy})
    backup=None
    if cfg.backup_dir:
        base=Path(cfg.backup_dir)
        if not base.is_dir():raise ValueError('backup_dir must be an existing private persistent mount')
        backup=base/run_dir.name;backup.mkdir(exist_ok=False)
    if not legacy and state['best_step']!=state['step']:
        previous_best=parent.parent/'best.pt'
        if not previous_best.is_file():raise ValueError('Carry best.pt with latest.pt when moving a run')
        best_header=torch.load(previous_best,map_location='cpu',weights_only=True,mmap=True)
        if best_header['step']!=state['best_step'] or best_header['validation_panel_sha256']!=json_hash(panel) or best_header['monitor']['best_loss']!=state['best_loss']:
            raise ValueError('Companion best.pt does not match checkpoint history')
        atomic_copy(previous_best,run_dir/'best.pt');del best_header
    del c
    def payload():
        return {'schema_version':SCHEMA, **{k:state[k] for k in ('step','successful_updates','skipped_updates','last_loss','last_val_loss')},
                'monitor':{k:state[k] for k in ('best_loss','best_step','anchor_loss','bad_checks','consecutive_skips','last_eval_success')},
                'model_config':MODEL_CONFIG,'source_hashes':source_hashes,'data_fingerprint':data_fingerprint,
                'implementation_sha256':code_hash,'recipe':recipe,'environment':env,'parent_sha256':parent_sha,
                'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
                'controller':controller.state_dict(),'validation_panel':panel,'validation_panel_sha256':json_hash(panel),
                'train_rng':copy.deepcopy(batcher.rng.bit_generator.state),'val_rng':old_val_rng,
                'python_rng':random.getstate(),'torch_cpu_rng':torch.get_rng_state(),
                'torch_cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []}
    def save(best=False):
        result=save_checkpoint(payload(),run_dir,best)
        if backup:
            # Last confirmed backup remains recoverable if a new copy fails.
            if (backup/'latest.pt').exists():atomic_link(backup/'latest.pt',backup/'previous.pt')
            for name in ('latest.pt','best.pt','metrics.jsonl','config.json','validation_panel.json','provenance.json'):
                src=run_dir/name
                if src.exists():atomic_copy(src,backup/name)
            if file_hash(backup/'latest.pt')!=file_hash(result):raise IOError('Backup checksum mismatch')
        return result
    def evaluate_primary(baseline=False,scheduled=True):
        result=evaluate(model,streams,panel['primary'],panel['context'],device,cfg.precision)
        loss=result['nll'];state['last_val_loss']=loss
        # Baseline on resume does not advance plateau patience twice.
        advance_monitor = (baseline and legacy) or (not baseline and scheduled)
        if advance_monitor:controller.observe(loss)
        better=state['best_loss'] is None or loss<state['best_loss']
        if better:state['best_loss']=loss;state['best_step']=state['step']
        if advance_monitor:
            if state['anchor_loss'] is None or loss<state['anchor_loss']-cfg.min_delta:
                state['anchor_loss']=loss;state['bad_checks']=0
            else:state['bad_checks']+=1
            state['last_eval_success']=state['successful_updates']
        write_metric(metrics,{'event':'baseline' if baseline else 'validation','step':state['step'],'successful_updates':state['successful_updates'],**result,'lr_next':[g['lr'] for g in optimizer.param_groups]})
        print('Fixed validation',state['step'],round(loss,6),result['per_category'],flush=True)
        save(best=better or (baseline and state['best_step']==state['step']))
        return result
    baseline=evaluate_primary(baseline=True)
    start_success=state['successful_updates'];deadline=started+cfg.run_hours*3600-cfg.save_margin_seconds
    training_started=time.monotonic();last_save_success=start_success;stop_reason='budget';last_record=None
    print('Output:',run_dir,'| parent cycle:',state['step'],'| LR:',optimizer.param_groups[0]['lr'],flush=True)
    try:
        while state['successful_updates']-start_success<cfg.additional_updates and time.monotonic()<deadline:
            controller.before_update();used_lr=[g['lr'] for g in optimizer.param_groups]
            loss,norm,skipped=train_update(model,optimizer,scaler,batcher,device,cfg.precision)
            state['step']+=1;state['last_loss']=loss
            if skipped:
                state['skipped_updates']+=1;state['consecutive_skips']+=1
            else:
                state['successful_updates']+=1;state['consecutive_skips']=0;controller.success()
            last_record={'event':'train','step':state['step'],'successful_updates':state['successful_updates'],
                'skipped_updates':state['skipped_updates'],'skipped':skipped,'train_loss':loss,
                'grad_norm':norm if math.isfinite(norm) else None,'lr_used':used_lr,'scale':scaler.get_scale(),
                'elapsed_training_seconds':time.monotonic()-training_started,
                'accepted_tokens_this_session':(state['successful_updates']-start_success)*32*MODEL_CONFIG['context_length']}
            write_metric(metrics,last_record)
            if state['step']%cfg.log_every==0:print({k:last_record[k] for k in ('step','train_loss','lr_used','skipped')},flush=True)
            if state['consecutive_skips']>=10:raise FloatingPointError('Ten consecutive skipped updates; stop and inspect precision')
            if not skipped and state['successful_updates']-state['last_eval_success']>=cfg.eval_every:
                evaluate_primary();last_save_success=state['successful_updates']
                if cfg.policy=='plateau' and state['bad_checks']>=cfg.early_stop_checks:
                    stop_reason='no_meaningful_validation_gain';break
            elif state['successful_updates']-last_save_success>=cfg.save_every:
                save();last_save_success=state['successful_updates']
    except BaseException:
        # Do not serialize a partially accumulated/partially mutated update.
        print('Stopped. Recover from the last completed latest.pt/previous.pt; parent is untouched.',flush=True)
        raise
    save() # Save before optional final evaluation so an evaluation OOM cannot lose training.
    if state['last_eval_success']!=state['successful_updates']:evaluate_primary(scheduled=False)
    confirmation=evaluate(model,streams,panel['confirmation'],panel['context'],device,cfg.precision)
    write_metric(metrics,{'event':'confirmation_latest','step':state['step'],**confirmation})
    # Score the selected best model on the same confirmation panel as well.
    best=torch.load(run_dir/'best.pt',map_location='cpu',weights_only=True,mmap=True)
    if best['step']!=state['step']:
        model.load_state_dict(best['model'],strict=True)
        best_confirmation=evaluate(model,streams,panel['confirmation'],panel['context'],device,cfg.precision)
    else:best_confirmation=confirmation
    write_metric(metrics,{'event':'confirmation_best','step':best['step'],**best_confirmation})
    # No training/save after best weights are loaded: latest retains its matching optimizer state.
    summary={'stop_reason':stop_reason,'step':state['step'],'successful_updates':state['successful_updates'],
        'completed_this_session':state['successful_updates']-start_success,'baseline_nll':baseline['nll'],
        'last_primary_nll':state['last_val_loss'],'best_primary_nll':state['best_loss'],'best_step':state['best_step'],
        'latest_confirmation_nll':confirmation['nll'],'best_confirmation_nll':best_confirmation['nll'],
        'parent_unchanged':file_hash(parent)==parent_sha,'last_train_record':last_record,'environment':env}
    atomic_json(run_dir/'summary.json',summary)
    if backup:
        for name in ('metrics.jsonl','summary.json'):atomic_copy(run_dir/name,backup/name)
    print(json.dumps(summary,indent=2),flush=True)
    return run_dir

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python lifelm_resume.py config.json')
    run(Config(**json.loads(Path(sys.argv[1]).read_text())))
