"""Compare real archived tokenizer IDs and decodes with the browser candidate."""
import argparse,json,subprocess,hashlib,random
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--tokenizer',required=True);p.add_argument('--output',required=True);p.add_argument('--count',type=int,default=14);a=p.parse_args()
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(a.tokenizer)
    prompts=['','a b',' the','The capital of France is','User: Hello\nAssistant:','Unicode café 😀','اردو زبان','中文','\ufeffhello','a\n\n b\t','I\'m not sure','<|endoftext|>','e\u0301',' leading  spaces  ']
    if not 14<=a.count<=20000:raise ValueError('count must be 14–20000')
    rng=random.Random(42);parts=['alpha',' the','  ','\t','\r\n','é','e\u0301','中文','اردو','👩‍💻','😀','123','  !','\u00a0','\u0085','\ufeff','\u2003',"'re",'—','\x00','𐍈','<|endoftext|>']
    while len(prompts)<a.count:
        prompts.append(''.join(rng.choice(parts) for _ in range(rng.randint(1,24))))
    module=Path('playground/web/src/runtime/byte_bpe.mjs').resolve().as_uri()
    script=f"import fs from 'node:fs';import {{LifeLMByteBPE}} from {json.dumps(module)};const arg=JSON.parse(fs.readFileSync(0,'utf8'));const t=new LifeLMByteBPE(JSON.parse(fs.readFileSync(arg.file,'utf8')));console.log(JSON.stringify(arg.prompts.map(p=>{{const ids=t.encode(p);return {{ids,decoded:t.decode(ids)}}}})));"
    result=subprocess.run(['node','--input-type=module','-e',script],input=json.dumps({'file':a.tokenizer,'prompts':prompts}),text=True,capture_output=True,check=True)
    actual=json.loads(result.stdout);cases=[]
    for prompt,got in zip(prompts,actual,strict=True):
        ids=tok.encode(prompt).ids;expected={'ids':ids,'decoded':tok.decode(ids)};cases.append({'prompt':prompt,'reference':expected,'browser_candidate':got,'match':expected==got})
    out={'tokenizer_sha256':hashlib.sha256(Path(a.tokenizer).read_bytes()).hexdigest(),'cases':cases,'count':len(cases),'seed':42,'passed':all(c['match'] for c in cases)}
    Path(a.output).write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');return 0 if out['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
