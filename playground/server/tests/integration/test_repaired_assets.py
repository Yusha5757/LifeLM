import os, threading
from pathlib import Path
import pytest, torch
from playground.server.lifelm_server.runtime.runtime import RealRuntime
from playground.server.lifelm_server.runtime.protocol import PaneRunRequest
from playground.server.lifelm_server.runtime.loader import _verify_arch_config, LoaderError
from playground.server.lifelm_server.runtime.artifacts import ArtifactStore, ArtifactError
from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_v02_week_3.inference.config import get_default_config

class Sink:
    def __getattr__(self,name): return lambda *args, **kwargs: None

def test_real_calculator_without_model(tmp_path, monkeypatch):
    r=RealRuntime('playground/registry/registry.json','playground/registry/registry.schema.json',str(tmp_path))
    def forbidden(*args): pytest.fail('Calculator must not load model')
    monkeypatch.setattr(r._pool,'acquire',forbidden)
    result=r.run_pane(PaneRunRequest('a','final',get_default_config(),[],'What is 37 × 24?','test'),Sink(),threading.Event())
    assert result.provenance=='calculator' and result.counts['generated_tokens']==0
    assert result.final_text.replace(' ','')=='37×24=888'

def test_tiny_real_transformer_shape_and_dtype():
    model=LifeLMGPT(dict(vocab_size=32,d_model=16,num_heads=2,transformer_blocks=2,context_length=16))
    arch=dict(vocab_size=32,d_model=16,n_head=2,n_layer=2,context=16)
    weights=model.state_dict(); _verify_arch_config(arch,weights)
    missing=weights.copy();del missing['lm_head.bias']
    with pytest.raises(LoaderError):_verify_arch_config(arch,missing)
    wrong=weights.copy();wrong['lm_head.bias']=wrong['lm_head.bias'].half()
    with pytest.raises(LoaderError):_verify_arch_config(arch,wrong)

def test_same_size_timestamp_tamper_and_symlink(tmp_path):
    f=tmp_path/'model.safetensors';f.write_bytes(b'abc');store=ArtifactStore(tmp_path);expected=store.resolve(f.name).sha256
    stat=f.stat();f.write_bytes(b'xyz');os.utime(f,ns=(stat.st_atime_ns,stat.st_mtime_ns))
    with pytest.raises(ArtifactError):store.verify(f.name,expected)
    symlink=tmp_path/'alias.safetensors';symlink.symlink_to(f)
    with pytest.raises(ArtifactError):store.resolve(symlink.name)

def test_real_defaults_fit_public_limits():
    import json
    from playground.server.lifelm_server.api.exposure import apply_public_limits
    c=get_default_config()
    assert not apply_public_limits(c,json.loads(Path('playground/contract/public_limits.json').read_text()))[1]


def test_native_runtime_with_actual_tiny_transformer_and_character_fixture(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from playground.server.lifelm_server.runtime.loader import LoadedAssets
    from playground.server.lifelm_server.runtime.runtime import RealRuntime
    class CharacterFixture:
        def encode(self,text,add_special_tokens=False): return SimpleNamespace(ids=[ord(c)%127+1 for c in text])
        def decode(self,ids): return ''.join(chr(i-1) for i in ids if i)
        def get_vocab_size(self): return 128
    r=RealRuntime('playground/registry/registry.json','playground/registry/registry.schema.json',str(tmp_path),intra_threads=torch.get_num_threads(),inter_threads=torch.get_num_interop_threads())
    c=dict(vocab_size=128,d_model=16,num_heads=2,transformer_blocks=2,context_length=2048)
    model=LifeLMGPT(c).eval(); model.lm_head.bias.data[65]=100
    assets=LoadedAssets(model,CharacterFixture(),c,0,{'weights_sha256':'fixture','checkpoint_sha256':'fixture'})
    monkeypatch.setattr(r._pool,'acquire',lambda *a:assets);released=[];monkeypatch.setattr(r._pool,'release',lambda model_id:released.append(model_id))
    config=get_default_config();config.update(max_new_tokens=3,min_new_tokens=0,output_reservation=3)
    deltas=[]
    class RecordingSink(Sink):
        def delta(self,text,token_ids,provenance,*,replace_from):deltas.append((text,replace_from))
    result=r.run_pane(PaneRunRequest('a','final',config,[],'Hello','fixture'),RecordingSink(),threading.Event())
    assert result.provenance=='native' and result.counts['generated_tokens']==3 and released==['final']
    text=''
    for delta,offset in deltas:text=text[:offset]+delta
    assert text==result.final_text


def test_stochastic_override_derives_sampling_mode(tmp_path):
    r=RealRuntime('playground/registry/registry.json','playground/registry/registry.schema.json',str(tmp_path))
    result=r.validate('final',{'temperature':0.72},mode='single')
    assert result.valid and result.effective_config['sampling_mode']=='stochastic'
