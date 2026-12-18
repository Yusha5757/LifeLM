import json
import numpy as np
import pytest
from tools.quantize_browser import quantize_blocks, dequantize_blocks, transform, file_record
from tools.serve_private_preview import build_routes
from tools.stage_public_browser import check_evidence

@pytest.mark.parametrize('bits',[4,8])
def test_storage_pack_roundtrip(bits):
    a=np.random.default_rng(42).normal(size=(32,64)).astype(np.float32);a[0]=0
    q,s=quantize_blocks(a,bits);out=dequantize_blocks(q,s,bits,a.shape)
    assert q.nbytes==a.size*bits//8
    assert np.all(out[0]==0)
    assert np.all(np.abs(out-a).reshape(-1,64)<=s/2+1e-6)
    assert q.nbytes+s.nbytes<a.nbytes

def test_exact_nibble_order():
    a=np.tile(np.array([-7,7,-1,0,1,2,-3,4],np.float32),8).reshape(1,64)
    q,s=quantize_blocks(a,4)
    assert q[0,0]==0xf1 and q[0,1]==0x87
    np.testing.assert_array_equal(dequantize_blocks(q,s,4,a.shape),a)

def test_private_variant_paths_and_duplicate_rejected(tmp_path):
    tok=tmp_path/'tokenizer.json';tok.write_bytes(b'tokenizer');h=file_record(tok)['sha256'];chk='a'*64
    meta={'tokenizer_sha256':h,'models':[{'model_id':'final','checkpoint_sha256':chk}]};dirs=[]
    for p in ('fp32','fp16','int8','int4'):
        d=tmp_path/p;d.mkdir();dirs.append(d);(d/'model.onnx').write_bytes(p.encode());(d/'model.onnx.data').write_bytes((p+'weights').encode());m={'format':'lifelm-browser-candidate/1','model_id':'final','precision':p,'checkpoint_sha256':chk,'tokenizer_sha256':h,'files':[file_record(d/n) for n in ('model.onnx','model.onnx.data')]};(d/'manifest.private.json').write_text(json.dumps(m))
    routes,models=build_routes(dirs,tok,meta)
    assert len(routes)==16 and len(models)==4
    assert routes['/private-artifacts/final/int4/model.onnx']==dirs[-1]/'model.onnx'
    with pytest.raises(ValueError):build_routes(dirs+[dirs[-1]],tok,meta)

def test_release_gate_rejects_fp32_evidence_for_int4():
    with pytest.raises(ValueError,match='precision mismatch'):check_evidence({'precision':'fp32'},{'precision':'int4'})
    with pytest.raises(ValueError,match='native CPU variant'):check_evidence({'precision':'int4'},{'precision':'int4'})

@pytest.mark.parametrize('precision',['fp16','int8','int4'])
def test_onnx_graph_storage_real_cpu(precision,tmp_path):
    onnx=pytest.importorskip('onnx');ort=pytest.importorskip('onnxruntime');from onnx import helper as h,TensorProto as T,numpy_helper as nh
    w=np.random.default_rng(2).normal(size=(64,64)).astype(np.float32);x=np.random.default_rng(3).normal(size=(1,64)).astype(np.float32)
    graph=h.make_graph([h.make_node('MatMul',['x','w'],['y'])],'fixture',[h.make_tensor_value_info('x',T.FLOAT,[1,64])],[h.make_tensor_value_info('y',T.FLOAT,[1,64])],[nh.from_array(w,'w')]);m=h.make_model(graph,opset_imports=[h.make_opsetid('',17)],ir_version=8)
    info=transform(m,precision,min_matrix=64);assert len(info)==1 and info[0]['stored_bytes']<w.nbytes
    path=tmp_path/'model.onnx';onnx.save_model(m,str(path),save_as_external_data=True,all_tensors_to_one_file=True,location='model.onnx.data',size_threshold=1024);onnx.checker.check_model(str(path));sess=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']);actual=sess.run(None,{'x':x})[0]
    if precision=='fp16':restored=w.astype(np.float16).astype(np.float32)
    else:
        bits=int(precision[-1]);q,s=quantize_blocks(w,bits);restored=dequantize_blocks(q,s,bits,w.shape)
    np.testing.assert_allclose(actual,x@restored,rtol=1e-5,atol=2e-5)
