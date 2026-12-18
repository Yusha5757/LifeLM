"""Check exact content reuse against available SFT packs and calculator primitives."""
import ast
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math

import numpy as np
from tokenizers import Tokenizer
from evaluate import HERE, ROOT, DATA, TOKENIZER_FILE, encode, sha

def matches(tokens, pack, window=16):
    # Fixed, nonoverlapping anchors. This conservative check cannot detect paraphrase.
    hits = []
    for offset in range(0, len(tokens)-window+1, window):
        anchor = tokens[offset:offset+window]
        indices = np.flatnonzero(pack[:len(pack)-window+1] == anchor[0])
        for index, token in enumerate(anchor[1:], 1):
            indices = indices[pack[indices+index] == token]
            if len(indices) == 0:
                break
        if len(indices):
            hits.append(dict(offset=offset,count=len(indices), first_pack_offset=int(indices[0])))
    return hits

def main():
    panel = json.loads((HERE/'panels.json').read_text())
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    output = dict(shingle_width=16, corpora={}, rows={})
    paths = {
        'FCL03':ROOT/'FCL03_FINAL_RESULTS/fcl03_bundle/prepared_data/release/sft_train.tokens.bin',
        'FCL04':DATA/'sft.tokens.bin',
    }
    for key, path in paths.items():
        pack = np.memmap(path,dtype='<u2',mode='r')
        output['corpora'][key] = dict(path=str(path.relative_to(ROOT)),sha256=sha(path), token_count=len(pack))
        for row in panel['a']+panel['b']+panel['b_ml']:
            record = output['rows'].setdefault(row['id'],{})
            record[key] = {field:matches(encode(tokenizer,row[field]),pack)
                           for field in ('q','ref') if row.get(field)}
    with localcontext() as ctx:
        ctx.prec = 34
        primitives = {
            'fraction_sum':str(Fraction(3,4)+Fraction(5,6)),
            'signed_precedence':(19-7)*(-5),
            'percent_of_4200':str(Fraction('75')*4200/100),
            'finite_decimal_sum':str(Fraction('0.1')+Fraction('0.2')),
            'integer_power_exact':str(Fraction(2,3)**-3),
            'perfect_square_root':math.isqrt(81),
            'irrational_root_display':str(Decimal(2).sqrt()),
            'log10_display':str(Decimal(1000).log10()),
        }
    expr = ['2 + 3 * 4', '-2**2', '2**3**2', '75% of 4200', '1/0', '2^3', 'sqrt(2)',
            'x.y', 'f(unknown=1)', '[x for x in y]', '1e9999']
    shapes = {}
    for s in expr:
        try:
            shapes[s] = ast.dump(ast.parse(s,mode='eval'),include_attributes=False)
        except SyntaxError:
            shapes[s] = 'SyntaxError'
    try:
        Fraction(1,0)
    except ZeroDivisionError:
        primitives['zero_denominator'] = 'ZeroDivisionError'
    output['calculator_primitives'] = dict(results=primitives, ast_shapes=shapes,
                                           note='Parsed static strings only. No evaluated AST or calculator integration.')
    (HERE/'provenance_results.json').write_text(json.dumps(output,indent=2)+'\n')
    print('Matched prompt/reference shingle entries')
    for key, corp in output['rows'].items():
        for corpus, fields in corp.items():
            for field,hits in fields.items():
                if hits:
                    print(key,corpus,field,len(hits))

if __name__=='__main__':
    main()
