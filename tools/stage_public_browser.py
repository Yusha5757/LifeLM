"""Fail-closed release staging. No credentials, upload or deployment side effects.
Requires actual integrated browser evidence, an owner-reviewed public build, every
checkpoint identity, and hash-bound explicit publication approval. A passing
local gate is NOT a hosted smoke-test result or a public deployment.
"""
import argparse, hashlib, json, re, shutil, sys
from pathlib import Path
from urllib.parse import urlsplit

def require(condition,message):
 if not condition:raise ValueError(message)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def valid_url(url):
 try:
  u=urlsplit(url);return u.scheme=='https' and u.netloc=='huggingface.co' and not u.query and not u.fragment and bool(re.fullmatch(r'/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/resolve/[0-9a-f]{40}/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*',u.path)) and not any(x in ('.','..') for x in u.path.split('/'))
 except (TypeError,ValueError):return False

def check_evidence(e,m):
 precision=m.get('precision','fp32');require(precision in ('fp32','fp16','int8','int4') and e.get('precision','fp32')==precision,'Evidence precision mismatch')
 if precision!='fp32':require(e.get('referenceEngine')=='onnxruntime-cpu-python-sampler','Reduced precision requires native CPU variant reference')
 require(e.get('format')=='lifelm-integrated-browser-evidence/1' and e.get('modelId')==m['model_id'] and e.get('checkpointSha256')==m['checkpoint_sha256'] and e.get('tokenizerSha256')==m['tokenizer_sha256'] and e.get('backend')=='wasm','Wrong integrated evidence identity')
 cases=e.get('records',[]);require(len(cases)>=15 and len(cases)==e.get('expectedCases')==e.get('completedCases')==e.get('passedCases'),'Incomplete parity evidence');require(len({c['name'] for c in cases})==len(cases),'Duplicate evidence cases');require({'known-chat','raw','unicode','cache-off','no-repeat','frequency-presence','full-context','eos-min','raw-guard-off','qa','definition','forced','history','stop-token','stop-string'}.issubset({c['name'] for c in cases}),'Missing reference coverage')
 for c in cases:
  a,x=c['actual'],c['expected'];require(a.get('precision','fp32')==precision,'Runtime evidence precision mismatch');require(c.get('passed') is True and all(c.get('checks',{}).get(k) is True for k in ['prompt','generated','text','reason']),'Failed parity check');require(all(a.get(k)==x.get(k) for k in ('promptIds','generatedIds','text','reason')),'Mismatched parity payload');require(a.get('reason') not in ('time_limit','cancelled'),'Incomplete run');require(a.get('checkpointSha256')==m['checkpoint_sha256'] and a.get('graphSha256')==m['graph']['sha256'] and a.get('weightsSha256')==m['weights']['sha256'] and a.get('tokenizerSha256')==m['tokenizer_sha256'],'Evidence is not bound to exact export')

def inventory(dist):
 out={}
 for p in sorted(dist.rglob('*')):
  if p.is_dir():continue
  require(not p.is_symlink(),'Symlink in dist');rel=p.relative_to(dist).as_posix();require(not any(x.startswith('.') for x in rel.split('/')),'Hidden file in dist');require(p.suffix in {'.html','.js','.mjs','.css','.wasm','.svg','.json'},'Unexpected release file '+rel);require(p.stat().st_size<=50_000_000,'Unexpectedly large static file '+rel);require(not any(x in rel.lower() for x in ('private','tokenizer','model.onnx','research-preview','safetensors','approval','evidence')),'Private or model file in dist '+rel)
  b=p.read_bytes();require(not re.search(rb'hf_[A-Za-z0-9]{20,}|/home/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/|[A-Za-z]:\\Users\\|BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY',b),'Potential credential or private path '+rel)
  if p.suffix in ('.js','.mjs','.html'):
   require(not any(x in b for x in (b'/private-catalog.json',b'/research-preview.json',b'/private-reference.json',b'Attach private export',b'Private browser verification')),'Private build content '+rel)
  out[rel]=digest(p)
 return out

def require_public_build(dist):
 require(read(dist/'build-info.json')=={'format':'lifelm-build-info/1','VITE_BROWSER_APP':'true','VITE_PRIVATE_BROWSER':'false'},'Build is not public browser mode')
 return inventory(dist)

def stage(args):
 base=Path(args.approvals).resolve().parent;approval=read(args.approvals);require(approval.get('format')=='lifelm-browser-release/1' and approval.get('approved') is True,'No explicit owner launch approval');require(approval.get('approve_public_model_weights') is True and approval.get('approve_public_research_aggregates') is True,'Missing artifact publication approval');require(approval.get('acknowledge_reduced_research_evidence') is True,'Raw-shard evidence limitation not acknowledged');require(approval.get('visual_accessibility_security_review') is True and approval.get('all_requirements_reviewed') is True,'Required release reviews incomplete')
 manifest_root=Path(args.catalog).resolve().parent/'browser-manifests';catalog=read(args.catalog);research=read(args.research);meta=read('playground/web/src/browser/metadata.json');known={m['model_id']:m for m in meta['models']};models=catalog.get('models',[]);require(catalog.get('format')=='lifelm-browser-catalog/1' and len(models)==68 and {(m['model_id'],m.get('precision','fp32')) for m in models}=={(mid,p) for mid in known for p in ('fp32','fp16','int8','int4')},'All 17 identities and four precision variants required for this full release');require(approval.get('catalog_sha256')==digest(Path(args.catalog)) and approval.get('research_sha256')==digest(Path(args.research)),'Catalog or research changed after approval');require(research.get('format')=='lifelm-research-review/1' and research.get('verification',{}).get('spot_checks',0)>=50,'Research verification absent');require(isinstance(research.get('panels'),list) and isinstance(research.get('coverage'),list),'Invalid research aggregate structure')
 for mid in known:
  variants=[m for m in models if m['model_id']==mid];require(len({m['graph']['sha256'] for m in variants})==4 and len({m['weights']['sha256'] for m in variants})==4,'Precision artifacts must have distinct graph and weight hashes: '+mid)
 for m in models:
  mid=m['model_id'];k=known[mid];require(not m.get('private') and k['checkpoint_sha256'] and m['checkpoint_sha256']==k['checkpoint_sha256'] and m['tokenizer_sha256']==meta['tokenizer_sha256'],'Unknown or unverified checkpoint '+mid)
  for key,cap in [('manifest',2_000_000),('graph',25_000_000),('weights',500_000_000),('tokenizer',4_000_000)]:
   r=m[key]
   bundled=key=='manifest' and r['url']==f"/browser-manifests/{mid}/{m.get('precision','fp32')}.json"
   if bundled:
    manifest_file=manifest_root/mid/Path(r['url']).name
    require(manifest_file.is_file() and manifest_file.stat().st_size==r['bytes'] and digest(manifest_file)==r['sha256'],'Bundled manifest identity mismatch')
   require((bundled or valid_url(r['url'])) and type(r['bytes']) is int and 0<r['bytes']<=cap and re.fullmatch('[0-9a-f]{64}',r['sha256']),'Invalid artifact '+mid+'/'+key)
  require(m['tokenizer']['sha256']==meta['tokenizer_sha256'],'Tokenizer record mismatch');entry=approval['model_evidence'][mid if m.get('precision','fp32')=='fp32' else mid+'@'+m['precision']];ep=(base/entry['file']).resolve();require(ep.is_relative_to(base),'Evidence path escapes approval directory');require(digest(ep)==entry['sha256'],'Evidence changed');check_evidence(read(ep),m)
 dist=Path(args.dist).resolve(strict=True);inv=require_public_build(dist);require('index.html'in inv and 'ort/ort.wasm.min.mjs'in inv and any(k.endswith('.wasm') for k in inv),'Missing browser assets');require(inv==approval.get('reviewed_dist_files'),'Production build changed or unreviewed');require(read(dist/'browser-catalog.json')['models']==[],'Dist must start with an empty catalog');require(not (dist/'research-approved.json').exists(),'Research must be staged only after approval')
 # The owner must explicitly attest that this exact reviewed build is PUBLIC mode,
 # not a private preview; never auto-promote a private build.
 require(approval.get('public_build_flags')=={'VITE_BROWSER_APP':'true','VITE_PRIVATE_BROWSER':'false'},'Wrong build flags');output=Path(args.output).resolve();require(not output.exists(),'Choose a new staging directory');require(not output.is_relative_to(dist),'Output may not be nested in dist');shutil.copytree(dist,output);(output/'browser-catalog.json').write_text(json.dumps(catalog,sort_keys=True,separators=(',',':'))+'\n');research['approved']=True
 if manifest_root.exists():shutil.copytree(manifest_root,output/'browser-manifests')
 for p in research['panels']:p['status']='approved_aggregate'
 (output/'research-approved.json').write_text(json.dumps(research,sort_keys=True,separators=(',',':'))+'\n');shutil.copyfile('release/vercel.browser.template.json',output/'vercel.json');print('Staged static candidate:',output,'— hosted smoke testing and explicit deployment still required')

def main():
 p=argparse.ArgumentParser();p.add_argument('--catalog',required=True);p.add_argument('--research',required=True);p.add_argument('--approvals',required=True);p.add_argument('--dist',default='playground/web/dist');p.add_argument('--output',required=True);a=p.parse_args()
 try:stage(a)
 except (ValueError,KeyError,TypeError,FileNotFoundError,AttributeError) as e:print('BLOCKED:',e,file=sys.stderr);return 2
 return 0
if __name__=='__main__':raise SystemExit(main())
