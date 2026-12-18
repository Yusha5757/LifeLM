import test from 'node:test';import assert from 'node:assert/strict';import fs from 'node:fs';import {LifeLMByteBPE} from '../src/runtime/byte_bpe.mjs';
const spec=JSON.parse(fs.readFileSync(new URL('../../../lifelm_v02_week_3/data/tokenizer.json',import.meta.url),'utf8'));const t=new LifeLMByteBPE(spec);
for(const value of ['','a b',' the','Hello, world!','é café 😀','a\n\n b\t','اردو زبان','中文','👩‍💻',' leading  spaces  ','e\u0301','\ufeffhello','I\'m not sure'])test(`roundtrip ${JSON.stringify(value)}`,()=>assert.equal(t.decode(t.encode(value)),value));
test('special-token handling',()=>{assert.deepEqual(t.encode('<|endoftext|>'),[0]);assert.equal(t.decode([0]),'');assert.equal(t.decode([0],{skipSpecial:false}),'<|endoftext|>')});
test('known exact vocabulary entries',()=>{assert.deepEqual(t.encode('a'),[65]);assert.deepEqual(t.encode(' the'),[263]);assert.deepEqual(t.encode('the'),[1171])});
test('unsupported normalization rejects',()=>assert.throws(()=>new LifeLMByteBPE({...spec,normalizer:{type:'Lowercase'}})));
