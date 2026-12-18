/** Narrow implementation of the archived LifeLM tokenizer's ByteLevel BPE format.
 * No claim of Rust tokenizers parity until compare_tokenizer.py is run.
 * Unsupported tokenizer variants fail closed rather than silently changing IDs.
 */
const pattern=/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?![^\p{White_Space}])|\p{White_Space}+/gu;
function byteAlphabet(){const visible=[];for(let i=33;i<=126;i++)visible.push(i);for(let i=161;i<=172;i++)visible.push(i);for(let i=174;i<=255;i++)visible.push(i);const chars=new Map(visible.map(i=>[i,String.fromCodePoint(i)]));let next=256;for(let i=0;i<256;i++)if(!chars.has(i))chars.set(i,String.fromCodePoint(next++));return chars;}
const alphabet=byteAlphabet(), bytesByChar=new Map([...alphabet].map(([n,c])=>[c,n]));
const utf8=new TextEncoder();
export class LifeLMByteBPE {
 constructor(spec){
  const m=spec.model,p=spec.pre_tokenizer;
  if(spec.normalizer!==null||spec.truncation!==null||spec.padding!==null||p?.type!=='ByteLevel'||p.add_prefix_space!==false||p.use_regex!==true||spec.post_processor?.type!=='ByteLevel'||spec.decoder?.type!=='ByteLevel'||m?.type!=='BPE'||m.dropout!==null||m.unk_token!==null||m.continuing_subword_prefix!==null||m.end_of_word_suffix!==null||m.fuse_unk||m.byte_fallback||m.ignore_merges)throw Error('Unsupported tokenizer specification');
  if(spec.added_tokens?.length!==1||spec.added_tokens[0].id!==0||spec.added_tokens[0].content!=='<|endoftext|>'||!spec.added_tokens[0].special)throw Error('Unexpected added tokens');
  this.vocab=new Map(Object.entries(m.vocab));this.idToToken=[];
  for(const [symbol,id] of this.vocab){if(!Number.isSafeInteger(id)||id<0||id>=16384||this.idToToken[id]!==undefined)throw Error('Invalid vocabulary');this.idToToken[id]=symbol;}
  if(this.vocab.size!==16384||this.idToToken[0]!=='<|endoftext|>'||[...alphabet.values()].some(x=>!this.vocab.has(x)))throw Error('Unexpected vocabulary identity');
  this.ranks=new Map(m.merges.map((x,i)=>{const pair=Array.isArray(x)?x:x.split(' ');if(pair.length!==2)throw Error('Invalid merge');return [JSON.stringify(pair),i]}));this.cache=new Map();
 }
 piece(text){
  const cached=this.cache.get(text);if(cached)return cached;
  let symbols=Array.from(utf8.encode(text),n=>alphabet.get(n));
  while(symbols.length>1){let rank=Infinity,best=null;for(let i=0;i<symbols.length-1;i++){const r=this.ranks.get(JSON.stringify([symbols[i],symbols[i+1]]));if(r!==undefined&&r<rank){rank=r;best=[symbols[i],symbols[i+1]]}}if(!best)break;
   const next=[];for(let i=0;i<symbols.length;i++){if(symbols[i]===best[0]&&symbols[i+1]===best[1]){next.push(symbols[i]+symbols[++i]);}else next.push(symbols[i]);}symbols=next;
  }
  const ids=symbols.map(s=>{const id=this.vocab.get(s);if(id===undefined)throw Error('Unmapped BPE symbol');return id});if(this.cache.size<1024&&text.length<=128)this.cache.set(text,ids);return ids;
 }
 encode(text,{history=false}={}){if(typeof text!=='string'||text.length>(history?65536:16384))throw Error('Tokenizer input outside supported bounds');const ids=[];const pieces=text.split('<|endoftext|>');pieces.forEach((p,i)=>{if(i)ids.push(0);for(const m of p.matchAll(pattern))ids.push(...this.piece(m[0]));});return ids;}
 decode(ids,{skipSpecial=true}={}){const output=[];for(const id of ids){const token=this.idToToken[id];if(token===undefined)throw Error('Invalid token ID');if(id===0){if(!skipSpecial)output.push(...utf8.encode(token));continue;}for(const c of token){const b=bytesByChar.get(c);if(b===undefined)throw Error('Unknown byte symbol');output.push(b);}}return new TextDecoder('utf-8',{ignoreBOM:true}).decode(Uint8Array.from(output));}
}
