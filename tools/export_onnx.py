"""Private, reproducible FP32 export candidate. No publication or approval changes.

The adapter uses the original trained modules and tensor-only attention and RoPE.
ONNX Runtime checks are required before the private manifest is written.
The result is not evidence of ORT Web / browser compatibility.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import torch
from torch import nn


class CachedGraph(nn.Module):
    """Batch-one dynamic input + past KV; last-token logits and updated KV.

    Key and value cache shape is (layers, batch, heads, past, head_dim).
    Empty past supports prefill. The caller must enforce nonempty tokens and
    past + tokens <= native context. No change to checkpoint tensor values.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    @staticmethod
    def rope(x, cos, sin):
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even*cos-odd*sin, even*sin+odd*cos), dim=-1).flatten(-2)

    @staticmethod
    def norm(x, layer):
        eps = layer.eps if layer.eps is not None else torch.finfo(torch.float32).eps
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True)+eps) * layer.weight

    def forward(self, input_ids, past_keys, past_values):
        m = self.model
        batch, n = input_ids.shape
        past = past_keys.shape[3]
        pos = torch.arange(n,device=input_ids.device)+past
        cos,sin = m.rope_cos[pos],m.rope_sin[pos]
        mask = torch.arange(past+n,device=input_ids.device)[None,:] <= pos[:,None]
        x = m.token_embedding(input_ids)
        keys,values=[],[]
        for i,block in enumerate(m.blocks):
            a=block.attention
            y=self.norm(x,block.norm1)
            q=self.rope(a.q_proj(y).reshape(batch,n,a.num_heads,a.head_dim).transpose(1,2),cos,sin)
            k=self.rope(a.k_proj(y).reshape(batch,n,a.num_heads,a.head_dim).transpose(1,2),cos,sin)
            v=a.v_proj(y).reshape(batch,n,a.num_heads,a.head_dim).transpose(1,2)
            k=torch.cat((past_keys[i],k),dim=2);v=torch.cat((past_values[i],v),dim=2)
            scores=(q@k.transpose(-2,-1))*(a.head_dim**-0.5)
            weights=torch.softmax(scores.masked_fill(~mask,float('-inf')),dim=-1)
            y=(weights@v).transpose(1,2).reshape(batch,n,a.d_model)
            x=x+a.out_proj(y)
            x=x+block.ffn(self.norm(x,block.norm2))
            keys.append(k);values.append(v)
        logits=m.lm_head(self.norm(x[:,-1,:],m.final_norm))
        return logits,torch.stack(keys),torch.stack(values)

    def empty_cache(self):
        c=self.model.config
        return torch.empty(c['transformer_blocks'],1,c['num_heads'],0,c['d_model']//c['num_heads'],dtype=torch.float32)


def file_record(p):
    with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    return {'file':p.name,'bytes':p.stat().st_size,'sha256':digest}


def parity(graph, session, tokenizer):
    """Check actual tokenized prompts plus length/position probes and cached steps."""
    import numpy as np
    c=graph.model.config;cap=c['context_length'];rng=torch.Generator().manual_seed(42)
    seqs=[(f'length-{n}',torch.randint(0,c['vocab_size'],(1,n),generator=rng)) for n in sorted({1,2,min(7,cap),min(128,cap),min(384,cap),cap-1,cap}) if n>0]
    for prompt in ['The capital of France is','Question: What is machine learning?\nAnswer:','Unicode: café 😀']:
        ids=tokenizer.encode(prompt).ids
        if ids and len(ids)<=cap:seqs.append(('tokenized',torch.tensor([ids])))
    evidence=[]
    for label,ids in seqs:
        empty=graph.empty_cache();k=v=empty
        steps=[]
        for step in range(min(4,cap-ids.shape[1]+1)):
            tokens=ids if step==0 else next_token
            actual,kn,vn=session.run(None,{'input_ids':tokens.numpy(),'past_keys':k.numpy(),'past_values':v.numpy()})
            expected,cache=graph.model(ids,use_cache=True,last_token_only=True,use_precomputed_rope=True)
            expected=expected.reshape(1,-1).numpy()
            expected_k=torch.stack([p[0] for p in cache]).numpy();expected_v=torch.stack([p[1] for p in cache]).numpy()
            if not (np.isfinite(actual).all() and np.isfinite(kn).all() and np.isfinite(vn).all()):raise RuntimeError('Nonfinite exported output')
            err=float(np.max(np.abs(actual-expected)));kv_error=max(float(np.max(np.abs(kn-expected_k))),float(np.max(np.abs(vn-expected_v))))
            agreement=bool(np.array_equal(actual.argmax(-1),expected.argmax(-1)))
            if err>1e-3 or kv_error>1e-3 or not agreement:raise RuntimeError(f'Parity failure: {label}, step {step}, max {err}, cache {kv_error}, argmax {agreement}')
            steps.append({'step':step,'length':int(ids.shape[1]),'max_abs_logit_error':err,'max_abs_cache_error':kv_error,'top_token_agreement':agreement})
            next_token=torch.tensor(actual.argmax(-1),dtype=torch.long).reshape(1,1);ids=torch.cat((ids,next_token),dim=1);k=torch.from_numpy(kn);v=torch.from_numpy(vn)
        evidence.append({'case':label,'steps':steps})
    return evidence


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',required=True);p.add_argument('--model-id',required=True);p.add_argument('--output',required=True)
    p.add_argument('--registry',default='playground/registry/registry.json');p.add_argument('--schema',default='playground/registry/registry.schema.json')
    a=p.parse_args()
    import onnx
    import onnxruntime as ort
    from playground.server.lifelm_server.runtime.registry import Registry
    from playground.server.lifelm_server.runtime.artifacts import ArtifactStore
    from playground.server.lifelm_server.runtime.loader import load_model_from_safetensors
    registry=Registry(a.registry,a.schema);m=registry.get_model(a.model_id);t=registry.get_tokenizer(m.tokenizer_id)
    if m.status!='available' or m.precision!='fp32':raise RuntimeError('Unavailable or unsupported model')
    store=ArtifactStore(a.model_dir);weights=store.verify(m.artifact['filename'],m.artifact['sha256'],m.artifact['size_bytes']);tok=store.verify(t.filename,t.sha256)
    output=Path(a.output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError('Use a new output directory')
    # Only publish a private directory after successful graph checking and parity.
    with tempfile.TemporaryDirectory(prefix='lifelm-export-',dir=output.parent) as tmp:
        target=Path(tmp)/'export';target.mkdir();raw=Path(tmp)/'raw.onnx'
        assets=load_model_from_safetensors(weights,tok,m,t);graph=CachedGraph(assets.model).eval()
        c=assets.model.config;cache=torch.zeros(c['transformer_blocks'],1,c['num_heads'],2,c['d_model']//c['num_heads'])
        with torch.inference_mode():
            torch.onnx.export(graph,(torch.tensor([[1,2]]),cache,cache.clone()),str(raw),opset_version=17,dynamo=False,input_names=['input_ids','past_keys','past_values'],output_names=['logits','present_keys','present_values'],dynamic_axes={'input_ids':{1:'tokens'},'past_keys':{3:'past'},'past_values':{3:'past'},'present_keys':{3:'total'},'present_values':{3:'total'}},do_constant_folding=True)
            model=onnx.load(str(raw));onnx.save_model(model,str(target/'model.onnx'),save_as_external_data=True,all_tensors_to_one_file=True,location='model.onnx.data',size_threshold=0,convert_attribute=False)
            del model
            onnx.checker.check_model(str(target/'model.onnx'))
            session=ort.InferenceSession(str(target/'model.onnx'),providers=['CPUExecutionProvider'])
            checks=parity(graph,session,assets.tokenizer)
        metadata={'format':'lifelm-browser-candidate/1','model_id':m.model_id,'checkpoint_sha256':weights.sha256,'tokenizer_sha256':tok.sha256,'architecture':c,'files':[file_record(target/'model.onnx'),file_record(target/'model.onnx.data')],'versions':{'torch':torch.__version__,'onnx':onnx.__version__,'onnxruntime':ort.__version__},'native_onnx_parity':checks,'browser_verified':False,'approved_for_public':False}
        (target/'manifest.private.json').write_text(json.dumps(metadata,indent=2)+'\n');target.rename(output)
    print('Private native ONNX candidate exported; browser validation and owner approval still required.')


if __name__=='__main__':main()
