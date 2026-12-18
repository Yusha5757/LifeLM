"""Fixture-only tests for the new private preview and release gate."""
import json, threading, urllib.request, urllib.error, hashlib
from pathlib import Path
from http.server import ThreadingHTTPServer
import pytest
from tools.serve_private_preview import make_handler,build_routes
from tools.stage_public_browser import check_evidence,valid_url,inventory

def sha(b):return hashlib.sha256(b).hexdigest()
def test_preview_does_not_expose_arbitrary_files(tmp_path):
 dist=tmp_path/'dist';dist.mkdir();(dist/'index.html').write_text('<h1>fixture</h1>');(dist/'ort').mkdir();(dist/'ort'/'runtime.wasm').write_bytes(b'\x00asm');secret=tmp_path/'secret.txt';secret.write_text('not public');(dist/'escape.txt').symlink_to(secret)
 private=tmp_path/'weights.data';private.write_bytes(b'fixture');research=tmp_path/'review.json';research.write_text('{"approved":false}');server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(dist,{},[],None,0));port=server.server_port;server.RequestHandlerClass=make_handler(dist,{'/private-artifacts/final/model.onnx.data':private},[],research,port);t=threading.Thread(target=server.serve_forever,daemon=True);t.start();base=f'http://127.0.0.1:{port}'
 try:
  with urllib.request.urlopen(base+'/research/heads') as r:assert r.read()==b'<h1>fixture</h1>' and 'frame-ancestors' in r.headers['Content-Security-Policy']
  with urllib.request.urlopen(base+'/ort/runtime.wasm') as r:assert r.headers['Content-Type']=='application/wasm' and r.read()==b'\x00asm'
  with urllib.request.urlopen(base+'/private-artifacts/final/model.onnx.data') as r:assert r.read()==b'fixture' and r.headers['Cache-Control']=='no-store'
  with urllib.request.urlopen(base+'/research-preview.json') as r:assert r.read()==b'{"approved":false}'
  for url,headers in [('/%2e%2e/secret.txt',{}),('/escape.txt',{}),('/private-catalog.json',{'Host':'evil.example'}),('/private-catalog.json',{'Sec-Fetch-Site':'cross-site'}),('/ort/missing.wasm',{})]:
   with pytest.raises(urllib.error.HTTPError) as e:urllib.request.urlopen(urllib.request.Request(base+url,headers=headers))
   assert e.value.code in (403,404)
 finally:server.shutdown();server.server_close();t.join()

def test_preview_manifest_integrity(tmp_path):
 d=tmp_path/'export';d.mkdir();tok=tmp_path/'tokenizer.json';tok.write_bytes(b'tokenizer fixture');identity='a'*64;records=[]
 for name in ('model.onnx','model.onnx.data'):
  b=name.encode();(d/name).write_bytes(b);records.append({'file':name,'sha256':sha(b),'bytes':len(b)})
 m={'format':'lifelm-browser-candidate/1','model_id':'final','checkpoint_sha256':identity,'tokenizer_sha256':sha(tok.read_bytes()),'files':records};(d/'manifest.private.json').write_text(json.dumps(m));meta={'models':[{'model_id':'final','checkpoint_sha256':identity}],'tokenizer_sha256':m['tokenizer_sha256']};routes,models=build_routes([d],tok,meta);assert len(routes)==4 and models[0]['private'] is True
 (d/'model.onnx').write_bytes(b'changed')
 with pytest.raises(ValueError):build_routes([d],tok,meta)

def test_release_rejects_unverified_evidence_and_mutable_urls():
 assert valid_url('https://huggingface.co/u/m/resolve/'+'a'*40+'/model.onnx')
 assert not valid_url('https://huggingface.co/u/m/resolve/main/model.onnx')
 assert not valid_url('https://huggingface.co.evil/u/m/resolve/'+'a'*40+'/model.onnx')
 with pytest.raises(ValueError):check_evidence({'format':'lifelm-integrated-browser-evidence/1'},{'model_id':'final','checkpoint_sha256':'x','tokenizer_sha256':'y'})

def test_release_inventory_rejects_model_file_and_private_paths(tmp_path):
 (tmp_path/'index.html').write_text('fixture');assert 'index.html' in inventory(tmp_path)
 p=tmp_path/'model.onnx';p.write_text('fixture')
 with pytest.raises(ValueError):inventory(tmp_path)
 p.unlink();(tmp_path/'index.html').write_text('/home/example/private');
 with pytest.raises(ValueError):inventory(tmp_path)
