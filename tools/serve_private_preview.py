"""Serve the integrated candidate on loopback. Private exports are never copied to dist.
Only explicitly named manifest-bound files are exposed; no directory listing or upload.
"""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit, unquote
import argparse, hashlib, json, mimetypes, re, shutil

def require(condition,message):
 if not condition:raise ValueError(message)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rec(p,url):return {'bytes':p.stat().st_size,'sha256':digest(p),'url':url}
def build_routes(exports,tokenizer,meta):
 routes={};models=[];known={m['model_id']:m for m in meta['models']};seen=set()
 if not exports:return routes,models
 tokenizer=Path(tokenizer).resolve(strict=True);require(digest(tokenizer)==meta['tokenizer_sha256'],'Wrong tokenizer')
 for directory in exports:
  d=Path(directory).resolve(strict=True);manifest=d/'manifest.private.json';m=json.loads(manifest.read_text());mid=m['model_id'];precision=m.get('precision','fp32');key=(mid,precision)
  require(precision in ('fp32','fp16','int8','int4') and key not in seen and mid in known and re.fullmatch(r'[a-z0-9_]+',mid),'Unknown or duplicate model');seen.add(key)
  require(m['format']=='lifelm-browser-candidate/1' and m['checkpoint_sha256']==known[mid]['checkpoint_sha256'] and m['tokenizer_sha256']==meta['tokenizer_sha256'],'Identity mismatch')
  out={'model_id':mid,'precision':precision,'checkpoint_sha256':m['checkpoint_sha256'],'tokenizer_sha256':m['tokenizer_sha256'],'private':True}
  for key,file in [('manifest','manifest.private.json'),('graph','model.onnx'),('weights','model.onnx.data'),('tokenizer','tokenizer.json')]:
   p=tokenizer if key=='tokenizer' else d/file;url=f'/private-artifacts/{mid}/'+('' if precision=='fp32' else precision+'/')+file;out[key]=rec(p,url)
   if key in ('graph','weights'):
    expected=next(x for x in m['files'] if x['file']==file);require(all(out[key][k]==expected[k] for k in ('bytes','sha256')),'Artifact mismatch')
   routes[url]=p
  models.append(out)
 return routes,models

def make_handler(dist,routes,models,research,port,reference=None):
 class Handler(BaseHTTPRequestHandler):
  def do_GET(self):self.serve(False)
  def do_HEAD(self):self.serve(True)
  def serve(self,head):
   if self.headers.get('Host') not in {f'127.0.0.1:{port}',f'localhost:{port}'}:self.send_error(403);return
   # No cross-origin private-file access; no path traversal or directories.
   if self.headers.get('Sec-Fetch-Site') not in (None,'none','same-origin'):self.send_error(403);return
   path=unquote(urlsplit(self.path).path)
   if path=='/private-catalog.json':
    b=json.dumps({'format':'lifelm-browser-catalog/1','models':models}).encode();self.headers_for('application/json',len(b),True)
    if not head:self.wfile.write(b)
    return
   if path=='/research-preview.json' and research:p=research
   elif path=='/private-reference.json' and reference:p=reference
   elif path in routes:p=routes[path]
   else:
    p=(dist/path.lstrip('/')).resolve()
    if not p.is_relative_to(dist):self.send_error(403);return
    if path=='/' or re.fullmatch(r'/(playground|compare|models|about|research|verification)(/[a-z_]+)?/?',path):p=dist/'index.html'
   if not p.is_file():self.send_error(404);return
   typ={'.wasm':'application/wasm','.mjs':'text/javascript','.js':'text/javascript','.onnx':'application/octet-stream','.data':'application/octet-stream'}.get(p.suffix,mimetypes.guess_type(p.name)[0] or 'application/octet-stream')
   self.headers_for(typ,p.stat().st_size,path.startswith('/private-') or path=='/research-preview.json')
   if not head:
    try:
     with p.open('rb') as f:shutil.copyfileobj(f,self.wfile,1024*1024)
    except (BrokenPipeError,ConnectionResetError):pass
  def headers_for(self,typ,size,private):
   self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(size));self.send_header('Cache-Control','no-store' if private else 'no-cache');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer');self.send_header('X-Frame-Options','DENY');self.send_header('Permissions-Policy','camera=(), microphone=(), geolocation=()');self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'");self.end_headers()
 return Handler

def main():
 p=argparse.ArgumentParser();p.add_argument('--export',action='append',default=[]);p.add_argument('--tokenizer');p.add_argument('--research');p.add_argument('--reference');p.add_argument('--dist',default='playground/web/dist');p.add_argument('--port',type=int,default=5175);a=p.parse_args();dist=Path(a.dist).resolve(strict=True);require((dist/'index.html').is_file(),'Build missing');meta=json.loads(Path('playground/web/src/browser/metadata.json').read_text());routes,models=build_routes(a.export,a.tokenizer,meta);research=Path(a.research).resolve(strict=True) if a.research else None
 print(f'Private integration preview: http://127.0.0.1:{a.port}/ · {len(models)} verified local exports',flush=True);ThreadingHTTPServer(('127.0.0.1',a.port),make_handler(dist,routes,models,research,a.port,Path(a.reference).resolve(strict=True) if a.reference else None)).serve_forever()
if __name__=='__main__':main()
