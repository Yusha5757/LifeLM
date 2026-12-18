import copy,json,random
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
import torch
import lifelm_resume as r

torch.set_num_threads(2)
SMALL={'vocab_size':32,'d_model':8,'num_heads':2,'transformer_blocks':2,'context_length':8}

def objects():
 torch.manual_seed(12);m=r.LifeLMGPT(SMALL);o=torch.optim.AdamW(m.parameters(),lr=3e-5,weight_decay=.1)
 return m,o,torch.amp.GradScaler('cpu',enabled=False)

@pytest.fixture
def data(tmp_path):
 root=tmp_path/'tokenized_v02';manifest=[]
 for ci,cat in enumerate(r.CATEGORIES):
  (root/cat).mkdir(parents=True)
  for split in ('train','validation'):
   arr=((np.arange(1600)+ci)%32).astype('<u2');arr.tofile(root/cat/(split+'.bin'))
   manifest.append({'category':cat,'split':split,'tokens':len(arr),'dtype':'uint16_little_endian'})
 (root/'manifest.json').write_text(json.dumps(manifest));(tmp_path/'bpe_16k').mkdir();(tmp_path/'bpe_16k/tokenizer.json').write_text('{}')
 return root

def batcher(data,b=1):return r.TokenBatcher(context_length=8,batch_size=b,data_root=data)

def test_frozen_architecture_and_causality():
 m,_,_=objects();m.eval();x=torch.tensor([[1,2,3,4]])
 with torch.no_grad():a=m(x);x[0,2:]=8;b=m(x)
 assert torch.equal(a[:,:2],b[:,:2])
 assert a.shape==(1,4,32)

def test_full_manifest_check_does_not_require_test_data(data):
 assert len(r.inspect_data(data,32))==6
 a=np.memmap(data/'math/train.bin',dtype='<u2',mode='r+');a[0]=32;a.flush()
 with pytest.raises(ValueError,match='vocabulary'):r.inspect_data(data,32)

def test_fixed_panels_disjoint_repeatable():
 lengths={c:1600 for c in r.CATEGORIES};a=r.fixed_windows(lengths,8);b=r.fixed_windows(lengths,8)
 assert a==b and len(a['primary'])==40 and len(a['confirmation'])==80
 keys=[(x['category'],x['start']) for panel in ('primary','confirmation') for x in a[panel]]
 assert len(keys)==len(set(keys))
 assert [sum(x['category']==c for x in a['primary']) for c in r.CATEGORIES]==[18,16,6]

def test_validation_no_rng_or_mode_side_effects_and_weighting(data):
 m,_,_=objects();m.train();s={c:np.memmap(data/c/'validation.bin',dtype='<u2',mode='r') for c in r.CATEGORIES}
 panel=r.fixed_windows({c:1600 for c in r.CATEGORIES},8);before=torch.get_rng_state().clone()
 a=r.evaluate(m,s,panel['primary'],8,torch.device('cpu'),'fp32',1)
 b=r.evaluate(m,s,panel['primary'],8,torch.device('cpu'),'fp32',3)
 assert m.training and torch.equal(before,torch.get_rng_state())
 assert a['nll']==pytest.approx(b['nll'],abs=1e-7)
 assert a['nll']==pytest.approx(sum(w*a['per_category'][c] for c,w in zip(r.CATEGORIES,r.WEIGHTS)))
 assert a['target_tokens']==320

def test_batching_preserves_draw_order(data):
 a=batcher(data,1);b=batcher(data,4)
 xs=[a.next_batch()[0] for _ in range(4)];y,_=b.next_batch()
 assert torch.equal(torch.cat(xs),y)
 assert a.rng.bit_generator.state==b.rng.bit_generator.state

def test_accumulation_equivalence_and_all_gradients(data):
 m,o,s=objects();n,p,t=objects()
 a=r.train_update(m,o,s,batcher(data,1),torch.device('cpu'),'fp32',effective_batch=4)
 b=r.train_update(n,p,t,batcher(data,4),torch.device('cpu'),'fp32',effective_batch=4)
 assert a[0]==pytest.approx(b[0],abs=1e-6)
 for x,y in zip(m.parameters(),n.parameters()):assert torch.allclose(x,y,atol=2e-7,rtol=1e-6)
 assert len(o.state)==len(list(m.parameters()))
 assert all(float(v['step'])==1 for v in o.state.values())

def test_nonfinite_loss_does_not_change_weights(data):
 m,o,s=objects();old=copy.deepcopy(m.state_dict())
 with patch.object(m,'forward',side_effect=lambda x:torch.full((*x.shape,32),float('nan'))):
  with pytest.raises(FloatingPointError):r.train_update(m,o,s,batcher(data),torch.device('cpu'),'fp32',4)
 assert not o.state
 assert all(torch.equal(old[k],v) for k,v in m.state_dict().items())

def test_nonfinite_gradient_does_not_step(data):
 m,o,s=objects();old=copy.deepcopy(m.state_dict())
 hook=next(m.parameters()).register_hook(lambda g:g*float('inf'))
 with pytest.raises(FloatingPointError):r.train_update(m,o,s,batcher(data),torch.device('cpu'),'fp32',4)
 hook.remove();assert not o.state
 assert all(torch.equal(old[k],v) for k,v in m.state_dict().items())

def test_plateau_patience_cooldown_and_resume():
 m,o,_=objects();cfg=r.Config('x','y',policy='plateau',patience=1,cooldown=1,min_delta=.002)
 a=r.LRController(o,cfg)
 for v in (3.,3.,3.):a.observe(v)
 assert o.param_groups[0]['lr']==1.5e-5
 state=copy.deepcopy(a.state_dict());optim=copy.deepcopy(o.state_dict())
 _,p,_=objects();b=r.LRController(p,cfg);b.load_state_dict(state);p.load_state_dict(optim)
 for v in (3.,3.,3.,2.9,2.9,2.9):
  a.observe(v);b.observe(v);assert p.param_groups[0]['lr']==o.param_groups[0]['lr']
 assert o.param_groups[0]['lr']>=cfg.min_lr
 assert a.state_dict()==b.state_dict()

def test_ramp_does_not_advance_on_skips_or_overwrite_plateau():
 _,o,_=objects();cfg=r.Config('x','y',policy='plateau',target_lr=6e-5,ramp_updates=2,patience=0)
 a=r.LRController(o,cfg);a.before_update();lr=o.param_groups[0]['lr'];a.before_update();assert o.param_groups[0]['lr']==lr
 a.success();a.before_update();a.success();assert o.param_groups[0]['lr']==6e-5
 a.observe(3.);a.observe(3.);assert o.param_groups[0]['lr']==3e-5
 a.before_update();assert o.param_groups[0]['lr']==3e-5

def test_atomic_failure_latest_previous_best(tmp_path):
 r.save_checkpoint({'x':1},tmp_path,best=True)
 with patch.object(torch,'save',side_effect=RuntimeError('interrupted write')):
  with pytest.raises(RuntimeError):r.save_checkpoint({'x':2},tmp_path)
 assert torch.load(tmp_path/'latest.pt',weights_only=True)['x']==1
 r.save_checkpoint({'x':2},tmp_path)
 assert torch.load(tmp_path/'latest.pt',weights_only=True)['x']==2
 assert torch.load(tmp_path/'previous.pt',weights_only=True)['x']==1
 assert torch.load(tmp_path/'best.pt',weights_only=True)['x']==1
 assert not list(tmp_path.glob('*.tmp'))

def test_exact_update_resume_and_rng(data,tmp_path):
 m,o,s=objects();b=batcher(data);r.train_update(m,o,s,b,torch.device('cpu'),'fp32',4)
 cp={'model':copy.deepcopy(m.state_dict()),'optimizer':copy.deepcopy(o.state_dict()),'train_rng':copy.deepcopy(b.rng.bit_generator.state),'python_rng':random.getstate(),'torch_cpu_rng':torch.get_rng_state(),'torch_cuda_rng':[]}
 r.save_checkpoint(cp,tmp_path)
 a=r.train_update(m,o,s,b,torch.device('cpu'),'fp32',4)
 c=torch.load(tmp_path/'latest.pt',weights_only=True);n,p,t=objects();n.load_state_dict(c['model']);p.load_state_dict(c['optimizer']);d=batcher(data);r.restore_rng(c,d,torch.device('cpu'))
 z=r.train_update(n,p,t,d,torch.device('cpu'),'fp32',4)
 assert a==z and b.rng.bit_generator.state==d.rng.bit_generator.state
 for x,y in zip(m.parameters(),n.parameters()):assert torch.equal(x,y)
 for x,y in zip(o.state.values(),p.state.values()):
  for key in ('step','exp_avg','exp_avg_sq'):assert torch.equal(x[key],y[key])

def test_counter_and_model_mismatch_rejected(data):
 m,o,s=objects();b=batcher(data);r.train_update(m,o,s,b,torch.device('cpu'),'fp32',4)
 c={'model_config':SMALL,'model':m.state_dict(),'optimizer':o.state_dict(),'step':1,'successful_updates':1,'skipped_updates':0}
 r.validate_checkpoint(c,m);c['step']=2
 with pytest.raises(ValueError,match='Counters'):r.validate_checkpoint(c,m)

def test_end_to_end_migration_resume_and_guards(data,tmp_path,monkeypatch):
 m,o,s=objects();b=batcher(data);r.train_update(m,o,s,b,torch.device('cpu'),'fp32',32)
 parent=tmp_path/'original.pt'
 cp={'model_config':SMALL,'source_hashes':r.provenance(data),'model':m.state_dict(),'optimizer':o.state_dict(),'scaler':{},'step':1,'successful_updates':1,'skipped_updates':0,'last_loss':3.,'last_val_loss':3.,'train_rng':b.rng.bit_generator.state,'val_rng':b.rng.bit_generator.state,'python_rng':random.getstate(),'torch_cpu_rng':torch.get_rng_state(),'torch_cuda_rng':[]}
 torch.save(cp,parent);parent_hash=r.file_hash(parent)
 monkeypatch.setattr(r,'MODEL_CONFIG',SMALL);monkeypatch.setattr(r,'EXPECTED_PARAMS',sum(p.numel() for p in m.parameters()))
 cfg=r.Config(str(parent),str(data),output_parent=str(tmp_path/'runs'),device='cpu',precision='fp32',additional_updates=2,run_hours=.1,save_margin_seconds=1,eval_every=1,save_every=1,verify_parent_sha=False,policy='plateau',patience=0)
 first=r.run(cfg);c=torch.load(first/'latest.pt',weights_only=True);assert c['successful_updates']==3
 cfg.checkpoint=str(first/'latest.pt');cfg.additional_updates=1;second=r.run(cfg)
 assert torch.load(second/'latest.pt',weights_only=True)['successful_updates']==4
 assert r.file_hash(parent)==parent_hash
 cfg.precision='fp16'
 with pytest.raises(ValueError):r.run(cfg)
 cfg.precision='fp32';cfg.micro_batch=2
 with pytest.raises(ValueError,match='recipe'):r.run(cfg)
 cfg.micro_batch=1
 a=np.memmap(data/'math/train.bin',dtype='<u2',mode='r+');a[0]=(int(a[0])+1)%32;a.flush()
 with pytest.raises(ValueError,match='bytes changed'):r.run(cfg)

def test_real_cpu_gradscaler_overflow_skip_and_recovery(data):
 m,o,_=objects();s=torch.amp.GradScaler('cpu',init_scale=1024.)
 old=copy.deepcopy(m.state_dict());hook=next(m.parameters()).register_hook(lambda g:g*float('inf'))
 loss,norm,skip=r.train_update(m,o,s,batcher(data),torch.device('cpu'),'fp32',4)
 assert skip and s.get_scale()==512. and not o.state
 assert all(torch.equal(old[k],v) for k,v in m.state_dict().items())
 hook.remove();loss,norm,skip=r.train_update(m,o,s,batcher(data),torch.device('cpu'),'fp32',4)
 assert not skip and all(float(v['step'])==1 for v in o.state.values())

def test_full_run_matches_split_run_at_partial_eval_boundary(data,tmp_path,monkeypatch):
 m,o,s=objects();b=batcher(data);r.train_update(m,o,s,b,torch.device('cpu'),'fp32',32)
 cp={'model_config':SMALL,'source_hashes':r.provenance(data),'model':m.state_dict(),'optimizer':o.state_dict(),'scaler':{},'step':1,'successful_updates':1,'skipped_updates':0,'last_loss':3.,'last_val_loss':3.,'train_rng':b.rng.bit_generator.state,'val_rng':b.rng.bit_generator.state,'python_rng':random.getstate(),'torch_cpu_rng':torch.get_rng_state(),'torch_cuda_rng':[]}
 parent=tmp_path/'original.pt';torch.save(cp,parent)
 monkeypatch.setattr(r,'MODEL_CONFIG',SMALL);monkeypatch.setattr(r,'EXPECTED_PARAMS',sum(p.numel() for p in m.parameters()))
 cfg=r.Config(str(parent),str(data),output_parent=str(tmp_path/'runs'),device='cpu',precision='fp32',additional_updates=3,run_hours=.1,save_margin_seconds=1,eval_every=2,save_every=1,verify_parent_sha=False,policy='plateau',patience=0)
 continuous=r.run(cfg)
 cfg.additional_updates=1;first=r.run(cfg)
 cfg.additional_updates=2;cfg.checkpoint=str(first/'latest.pt');second=r.run(cfg)
 a=torch.load(continuous/'latest.pt',weights_only=True);z=torch.load(second/'latest.pt',weights_only=True)
 assert a['controller']==z['controller'] and a['train_rng']==z['train_rng']
 assert a['successful_updates']==z['successful_updates']==4
 assert all(torch.equal(a['model'][k],z['model'][k]) for k in a['model'])
 for key in a['optimizer']['state']:
  for field in ('exp_avg','exp_avg_sq','step'):assert torch.equal(a['optimizer']['state'][key][field],z['optimizer']['state'][key][field])
