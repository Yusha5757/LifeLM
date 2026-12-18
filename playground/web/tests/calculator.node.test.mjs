import test from 'node:test';import assert from 'node:assert/strict';
import {calculateExact as calc} from '../src/runtime/calculator.mjs';
for(const [input,exact] of [['What is 37 × 24?','888'],['2+3*4','14'],['(2+3)*4','20'],['-2^2','-4'],['(-2)^2','4'],['2^-3','1/8'],['2^3^2','512'],['0.1+0.2','3/10'],['1/3','1/3'],['50%*200','100'],['-5 mod 3','1']])test(input,()=>assert.equal(calc(input).exact,exact));
for(const bad of ['1/0','2^100000','Math.random()','1;alert(1)','('.repeat(40)+'1'+')'.repeat(40),'1e9','1+','1 2','2**-1000','9'.repeat(300)])test('reject '+bad.slice(0,20),()=>assert.throws(()=>calc(bad)));
test('round half to even',()=>{assert.equal(calc('1/8',2).approximate,'0.12');assert.equal(calc('3/8',2).approximate,'0.38')});
