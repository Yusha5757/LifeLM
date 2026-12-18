import test from 'node:test';import assert from 'node:assert/strict';import {greedyNext,repetitionGuard,packCandidatePrompt,verifiedFile} from '../src/runtime/browser_candidate.mjs';
test('argmax tie chooses first',()=>assert.equal(greedyNext([0,2,2],[]),1));
test('sign-aware repetition penalty',()=>{assert.equal(greedyNext([-10,2,1.9],[1]),2);assert.equal(greedyNext([-10,-1,-1.05],[1]),2)});
test('EOS exempt from repetition penalty',()=>assert.equal(greedyNext([2,1.9],[0]),0));
test('invalid logits rejected',()=>assert.throws(()=>greedyNext([0,NaN],[])));
test('repetition guard exact long cycle',()=>{assert.equal(repetitionGuard([...Array(24)].map((_,i)=>i%8)),true);assert.equal(repetitionGuard([...Array(23)].map((_,i)=>i%8)),false)});
test('prompt is actually tokenized, not fixed ids',()=>{const tok={encode:text=>Array.from(text,x=>x.codePointAt(0))};assert.notDeepEqual(packCandidatePrompt(tok,'Hello','chat',96),packCandidatePrompt(tok,'Other','chat',96));assert.throws(()=>packCandidatePrompt(tok,'Hello','unsupported',96))});
test('hash verification rejects same-size changed file',async()=>{const f=new Blob(['abc']);const good={bytes:3,sha256:'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'};assert.deepEqual([...await verifiedFile(f,good,10)],[97,98,99]);await assert.rejects(verifiedFile(new Blob(['xyz']),good,10),/SHA/)});
