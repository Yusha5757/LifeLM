import {calculateExact} from '../runtime/calculator.mjs';
export function explicitCalculation(input){return typeof input==='string'&&/^(?:\/calc(?:\s|$)|calculate\s)/i.test(input.trim());}
export function isCalculationRequest(input){
 if(typeof input!=='string')return false;const t=input.trim();if(explicitCalculation(t))return true;
 const question=/^what is\s+/i.test(t);const expr=t.replace(/^what is\s+/i,'').replace(/\?$/,'').trim();
 // Dates, phone-like groups, bare hyphenated identifiers and ranges are ambiguous.
 if(/^\+?\d[\d ()-]{5,}\d$/.test(expr)&&/[-()]/.test(expr)&&!/[+*/^×÷]/.test(expr.slice(1)))return false;
 if(/^\d+(?:-\d+)+$/.test(expr)&&!question)return false;
 if(/^\d{4}[-/]\d{1,2}[-/]\d{1,2}$/.test(expr))return false;
 if(!/\d/.test(expr)||!(/[+\-*/^%×÷−]|\bmod\b/i.test(expr))||!/^(?:[\d\s.+\-*/^()%×÷−]|mod\b)+$/i.test(expr))return false;
 try{calculateExact(t);return true;}catch{return false;}
}
