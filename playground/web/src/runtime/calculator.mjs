// Bounded exact rational arithmetic for the deterministic browser tool.
// No eval, Function, network, model weights or model calls.
const LIMIT = 10n ** 200n;
const abs = n => n < 0n ? -n : n;
const gcd = (a,b) => { a=abs(a); b=abs(b); while(b) [a,b]=[b,a%b]; return a; };
function rational(n,d=1n) {
  if (!d) throw Error('Division by zero');
  if (abs(n)>LIMIT || abs(d)>LIMIT) throw Error('Number exceeds supported magnitude');
  if(d<0n) {n=-n;d=-d;}
  const g=gcd(n,d); return [n/g,d/g];
}
function binary(a,b,op) {
  const [n,d]=a, [m,e]=b;
  if(op==='+') return rational(n*e+m*d,d*e);
  if(op==='-') return rational(n*e-m*d,d*e);
  if(op==='*') return rational(n*m,d*e);
  if(op==='/') return rational(n*e,d*m);
  if(op==='mod') { if(d!==1n || e!==1n) throw Error('Modulo requires integers'); if(!m)throw Error('Division by zero'); return rational((n%m+m)%m); }
  if(op==='^') {
    if(e!==1n || abs(m)>64n) throw Error('Exponent must be an integer from -64 to 64');
    let out=rational(1n), base=a, k=abs(m);
    if(m<0n) base=rational(d,n);
    while(k) { if(k&1n)out=binary(out,base,'*'); k>>=1n; if(k)base=binary(base,base,'*'); }
    return out;
  }
  throw Error('Unsupported operation');
}
function parse(input) {
  if(typeof input!=='string'||input.length>256) throw Error('Expression too long');
  const source=input.trim().replace(/^\/calc\s+/i,'').replace(/^(?:what is|calculate)\s+/i,'').replace(/\?$/,'').replaceAll('×','*').replaceAll('÷','/').replaceAll('−','-').replaceAll('**','^');
  const tokens=[]; let i=0;
  while(i<source.length) {
    if(/\s/.test(source[i])){i++;continue;}
    const part=/^(?:\d+(?:\.\d*)?|\.\d+|mod\b|[+\-*/^()%])/i.exec(source.slice(i));
    if(!part)throw Error('Unsupported syntax');
    tokens.push(part[0].toLowerCase());i+=part[0].length;
    if(tokens.length>128)throw Error('Too many tokens');
  }
  let pos=0, depth=0;
  const peek=()=>tokens[pos]; const take=()=>tokens[pos++];
  function bounded(fn){if(++depth>32)throw Error('Expression nesting exceeds limit');try{return fn();}finally{depth--;}}
  function primary(){
    if(peek()==='('){take();const val=bounded(sum);if(take()!==')')throw Error('Missing closing parenthesis');return val;}
    const t=take(); if(!t||!/^\d*\.?\d*$/.test(t)||!/[0-9]/.test(t)||t.length>64)throw Error('Expected a bounded number');
    const [left,right='']=t.split('.');return rational(BigInt((left||'0')+right),10n**BigInt(right.length));
  }
  function postfix(){let val=primary();while(peek()==='%'){take();val=binary(val,rational(100n),'/');}return val;}
  function power(){let val=postfix();if(peek()==='^'){take();val=binary(val,bounded(unary),'^');}return val;}
  function unary(){if(peek()==='+'||peek()==='-'){const op=take(),v=bounded(unary);return op==='-'?rational(-v[0],v[1]):v;}return power();}
  function product(){let val=unary();while(['*','/','mod'].includes(peek())){const op=take();val=binary(val,unary(),op);}return val;}
  function sum(){let val=product();while(['+','-'].includes(peek())){const op=take();val=binary(val,product(),op);}return val;}
  const value=sum();if(pos!==tokens.length)throw Error('Unexpected trailing expression');
  return {source,value};
}
function decimal(n,d,places){
  const scale=10n**BigInt(places), sign=n<0n?'-':'', a=abs(n)*scale;
  let q=a/d;const r=a%d; // round half to even
  if(2n*r>d||(2n*r===d&&q%2n===1n))q++;
  let s=q.toString().padStart(places+1,'0');
  if(places)s=s.slice(0,-places)+'.'+s.slice(-places);
  return (q===0n?'':sign)+s;
}
export function calculateExact(input,places=10){
  if(!Number.isInteger(places)||places<0||places>30)throw Error('Invalid decimal places');
  const {source,value:[n,d]}=parse(input);
  const expression=source.replace(/\s*/g,'').replaceAll('*',' × ').replaceAll('/',' ÷ ');
  const exact=d===1n?n.toString():`${n}/${d}`;
  const approx=d===1n?null:decimal(n,d,places);
  return {provenance:'calculator',exact,approximate:approx,text:`${expression} = ${exact}${approx===null?'':` (≈ ${approx})`}`};
}
