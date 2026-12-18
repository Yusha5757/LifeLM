"""Build private weight-storage variants from a hash-checked FP32 ONNX export.
All graph I/O, activations and caches retain FP32 semantics. INT4 is genuinely
packed, not int8 labelled int4. Uses standard opset-17 operators, not a new EP.
No training, publication, or modification of the input export. Browser testing
is mandatory; smaller on-disk weights do not imply lower runtime memory.
"""
import argparse, hashlib, json, tempfile
from pathlib import Path
import numpy as np

PRECISIONS=('fp16','int8','int4')
BLOCK=64
MIN_MATRIX=262144

def file_record(p):
    with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(file=p.name,bytes=p.stat().st_size,sha256=digest)

def quantize_blocks(a,bits):
    """Symmetric per-64 flattened values; signed [-127,127] or [-7,7]."""
    if bits not in (4,8) or a.size%BLOCK or not np.isfinite(a).all(): raise ValueError('Invalid quantization input')
    x=np.asarray(a,dtype=np.float32).reshape(-1,BLOCK)
    bound=127 if bits==8 else 7
    scale=np.max(np.abs(x),axis=1,keepdims=True)/np.float32(bound)
    scale=np.where(scale>0,scale,np.float32(1)).astype(np.float32)
    q=np.clip(np.rint(x/scale),-bound,bound).astype(np.int8)
    if bits==8:return q,scale
    u=(q.astype(np.int16)+8).astype(np.uint8)
    return (u[:,::2]|(u[:,1::2]<<4)),scale

def dequantize_blocks(q,s,bits,shape):
    if bits==4:
        u=np.stack((q&15,q>>4),axis=-1).reshape(-1,BLOCK).astype(np.float32)-8
    elif bits==8:u=q.astype(np.float32)
    else:raise ValueError('Unsupported bits')
    return (u*s).reshape(shape)

def transform(model,precision,min_matrix=MIN_MATRIX):
    import onnx
    from onnx import helper as h,numpy_helper as nh,TensorProto as T
    if precision not in PRECISIONS:raise ValueError('Unsupported precision')
    g=model.graph
    names={x.name for x in [*g.initializer,*g.input,*g.output,*g.value_info]}
    names.update(x for n in g.node for x in [*n.input,*n.output,n.name] if x)
    prefix='lifelm_weight_storage_'
    if any(x.startswith(prefix) for x in names):raise ValueError('Already transformed or name collision')
    converted=[];retained=[];new=[];nodes=[]
    def init(name,arr):new.append(nh.from_array(np.asarray(arr),name));return name
    def node(op,inputs,out,**attrs):nodes.append(h.make_node(op,inputs,[out],name=out+'_node',**attrs));return out
    for i,t in enumerate(g.initializer):
        if t.data_type!=T.FLOAT or len(t.dims)!=2 or np.prod(t.dims)<min_matrix or np.prod(t.dims)%BLOCK:
            retained.append(t);continue
        a=nh.to_array(t);p=f'{prefix}{i}_';shape=tuple(a.shape)
        if not np.isfinite(a).all():raise ValueError('Nonfinite source matrix '+t.name)
        if precision=='fp16':
            half=a.astype(np.float16)
            if not np.isfinite(half).all():raise ValueError('FP16 overflow '+t.name)
            q=init(p+'half',half);node('Cast',[q],t.name,to=T.FLOAT)
            restored=half.astype(np.float32);stored=half.nbytes
        else:
            bits=8 if precision=='int8' else 4;q,scale=quantize_blocks(a,bits);groups=a.size//BLOCK
            qn=init(p+'packed',q);sc=init(p+'scale',scale)
            if bits==8:values=node('Cast',[qn],p+'values',to=T.FLOAT)
            else:
                # Low and high nibbles are unpacked using portable integer ops.
                u=node('Cast',[qn],p+'u32',to=T.INT32)
                divisor=init(p+'sixteen',np.array(16,dtype=np.int32))
                lo=node('Mod',[u,divisor],p+'lo');hi=node('Div',[u,divisor],p+'hi')
                shape3=init(p+'shape3',np.array([groups,BLOCK//2,1],dtype=np.int64))
                lo=node('Reshape',[lo,shape3],p+'lo3');hi=node('Reshape',[hi,shape3],p+'hi3')
                both=node('Concat',[lo,hi],p+'both',axis=2)
                shape2=init(p+'shape2',np.array([groups,BLOCK],dtype=np.int64))
                flat=node('Reshape',[both,shape2],p+'flat');f=node('Cast',[flat],p+'float',to=T.FLOAT)
                offset=init(p+'offset',np.array(8,dtype=np.float32));values=node('Sub',[f,offset],p+'values')
            scaled=node('Mul',[values,sc],p+'scaled')
            shp=init(p+'original_shape',np.array(shape,dtype=np.int64));node('Reshape',[scaled,shp],t.name)
            restored=dequantize_blocks(q,scale,bits,shape);stored=q.nbytes+scale.nbytes
        converted.append(dict(name=t.name,shape=list(shape),source_bytes=a.nbytes,stored_bytes=stored,max_abs_weight_error=float(np.max(np.abs(a-restored)))))
    if not converted:raise ValueError('No eligible weight matrices')
    if any(t.name in {x.name for x in g.input} for t in g.initializer if t.name in {v['name'] for v in converted}):raise ValueError('Overridable weight inputs not supported')
    original=list(g.node);del g.node[:];g.node.extend(nodes+original);del g.initializer[:];g.initializer.extend(retained+new)
    return converted

def read_source(directory):
    d=Path(directory).resolve(strict=True);m=json.loads((d/'manifest.private.json').read_text())
    if m.get('format')!='lifelm-browser-candidate/1' or m.get('precision','fp32')!='fp32':raise ValueError('Source must be an original FP32 export')
    if m.get('architecture',{}).get('d_model')!=640:raise ValueError('Unexpected LifeLM architecture')
    for name in ('model.onnx','model.onnx.data'):
        if file_record(d/name)!=next(x for x in m['files'] if x['file']==name):raise ValueError('Source artifact hash mismatch')
    return d,m

def create(source,output,precision):
    import onnx,onnxruntime as ort
    d,m=read_source(source);output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        # Resumable across an interrupted multi-precision run, without overwrites.
        old=json.loads((output/'manifest.private.json').read_text())
        if old.get('precision')!=precision or old.get('source_fp32_files')!=m['files'] or old.get('checkpoint_sha256')!=m['checkpoint_sha256'] or old.get('tokenizer_sha256')!=m['tokenizer_sha256'] or not old.get('native_variant_checks') or old.get('files')!=[file_record(output/n) for n in ('model.onnx','model.onnx.data')]:raise FileExistsError('Existing variant does not match the source; choose a new output root: '+str(output))
        print('Reusing unchanged private variant:',output,flush=True);return
    with tempfile.TemporaryDirectory(prefix='lifelm-quant-',dir=output.parent) as tmp:
        target=Path(tmp)/'variant';target.mkdir()
        raw=onnx.load(str(d/'model.onnx'),load_external_data=False)
        for t in raw.graph.initializer:
            if t.data_location==onnx.TensorProto.EXTERNAL:
                ext={x.key:x.value for x in t.external_data}
                if ext.get('location')!='model.onnx.data':raise ValueError('Unexpected external location')
        del raw
        graph=onnx.load(str(d/'model.onnx'));onnx.external_data_helper.convert_model_from_external_data(graph)
        info=transform(graph,precision)
        onnx.save_model(graph,str(target/'model.onnx'),save_as_external_data=True,all_tensors_to_one_file=True,location='model.onnx.data',size_threshold=1024,convert_attribute=False);del graph
        onnx.checker.check_model(str(target/'model.onnx'))
        def session(path):
            opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
            return ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        # Execute the new artifact itself, then compare FP32 logits on identical inputs.
        def probe(sess):
            empty=np.empty((16,1,10,0,64),dtype=np.float32);out=[]
            for length in (1,12,64):
                ids=np.arange(1,length+1,dtype=np.int64).reshape(1,-1)
                y,k,v=sess.run(None,dict(input_ids=ids,past_keys=empty,past_values=empty))
                if y.shape!=(1,16384) or k.shape!=(16,1,10,length,64) or v.shape!=k.shape or not all(np.isfinite(x).all() for x in (y,k,v)):raise RuntimeError('Invalid variant outputs')
                y2,k2,v2=sess.run(None,dict(input_ids=np.array([[42]],dtype=np.int64),past_keys=k,past_values=v))
                if k2.shape!=(16,1,10,length+1,64) or v2.shape!=k2.shape or not all(np.isfinite(x).all() for x in (y2,k2,v2)):raise RuntimeError('Invalid variant cached outputs')
                out.append((y,y2))
            return out
        sess=session(d/'model.onnx');baseline=probe(sess);del sess
        sess=session(target/'model.onnx');actual=probe(sess);del sess
        checks=[]
        for length,a,b in zip((1,12,64),actual,baseline):
            checks.append(dict(prompt_tokens=length,steps=[dict(max_abs_logit_error=float(np.max(np.abs(x-y))),mean_abs_logit_error=float(np.mean(np.abs(x-y))),top_token_agreement=bool(x.argmax()==y.argmax())) for x,y in zip(a,b)]))
        old_size=sum(x['bytes'] for x in m['files']);files=[file_record(target/name) for name in ('model.onnx','model.onnx.data')]
        if sum(x['bytes'] for x in files)>=old_size:raise RuntimeError('Reduced precision artifact is not smaller')
        result={k:m[k] for k in ('format','model_id','checkpoint_sha256','tokenizer_sha256','architecture')}
        result.update(precision=precision,compute_precision='fp32',kv_cache_precision='fp32',quantization={'method':'fp16_cast' if precision=='fp16' else 'symmetric_weight_only','block_size':None if precision=='fp16' else BLOCK,'converted_matrices':info},source_fp32_files=m['files'],files=files,native_variant_checks=checks,versions={'onnx':onnx.__version__,'onnxruntime':ort.__version__},browser_verified=False,approved_for_public=False)
        (target/'manifest.private.json').write_text(json.dumps(result,indent=2)+'\n');target.rename(output)
        print(f'{m["model_id"]} {precision}: {sum(x["bytes"] for x in files)/1e6:.2f} MB; native finite/cache probes passed. Browser verification pending.',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True);p.add_argument('--output-root',required=True);p.add_argument('--precision',choices=PRECISIONS,action='append');a=p.parse_args()
    _,m=read_source(a.source)
    for precision in a.precision or PRECISIONS:
        create(a.source,Path(a.output_root)/m['model_id']/precision,precision)
if __name__=='__main__':main()
