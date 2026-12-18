"""Stage only installed ORT WASM JS/binaries; never weights or external secrets."""
from pathlib import Path
import argparse,json,shutil

def main():
 p=argparse.ArgumentParser();p.add_argument('--lab',default='playground/browser_lab');p.add_argument('--destination',default='playground/web/public/ort');a=p.parse_args()
 root=Path(a.lab)/'node_modules/onnxruntime-web';version=json.loads((root/'package.json').read_text())['version']
 if version!='1.22.0':raise SystemExit(f'Expected ORT 1.22.0, got {version}')
 src=root/'dist';dest=Path(a.destination);dest.mkdir(parents=True,exist_ok=True)
 names=['ort.wasm.min.mjs']+[f.name for f in sorted(src.glob('ort-wasm*.wasm'))]+[f.name for f in sorted(src.glob('ort-wasm*.mjs'))]
 if len(names)<3:raise SystemExit('Missing WASM assets')
 for n in names:shutil.copyfile(src/n,dest/n)
 print('Staged',len(names),'version-matched ORT files into',dest)
if __name__=='__main__':main()
