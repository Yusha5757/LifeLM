"""Paired autoregressive and teacher-forced diagnostics on held-out authored tasks."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from fractions import Fraction
import json
import math
import re
import statistics

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import data, learning


def canonical_json(val):
    def unique(pairs):
        out = dict(pairs)
        if len(out)!=len(pairs):
            raise ValueError("Duplicate JSON field")
        return out
    return json.dumps(json.loads(val,object_pairs_hook=unique),sort_keys=True,separators=(",",":"),allow_nan=False)


def answer_matches(case, text):
    value = text.strip()
    if case.style == "json":
        try:
            ok = canonical_json(value) == canonical_json(case.expected)
        except (ValueError, TypeError):
            ok = False
        return ok, ok
    if case.style == "worked":
        # Grade the final value and only the authored trace as mechanically verified working.
        last = re.search(r"(?im)^Result:\s*(.+)\s*$",value)
        return bool(last and last[1].strip()==case.expected and value==case.answer), bool(last and last[1].strip()==case.expected)
    if case.style in ("integer","fraction"):
        exact = r"[+-]?\d+" if case.style=="integer" else r"[+-]?\d+(?:/[1-9]\d*)?"
        numeric = re.fullmatch(r"(?:the (?:answer|result) is |result:\s*)?("+exact+r")[.!]?",value.casefold())
        if not numeric:
            return False,False
        eq = Fraction(numeric[1])==Fraction(case.expected)
        return bool(eq and re.fullmatch(exact,value)),eq
    if case.style == "words":
        value = value.casefold().strip(".! ")
        variants = {case.expected.casefold()}
        variants.update({"unknown":{"not stated","cannot be determined"},"mean absolute error":{"mae"},
                         "mean squared error":{"mse"},"relu":{"rectified linear unit"}}.get(case.expected.lower(),()))
        return value in variants,value in variants
    return value==case.expected, value==case.expected


def attention_context(model, device, positions):
    # A long math-SDPA fallback can allocate quadratic buffers on a T4.
    if device.type == "cuda" and positions > 2048:
        return sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    return nullcontext()


def backend_unavailable(exc):
    message = str(exc).casefold()
    return isinstance(exc, RuntimeError) and any(
        marker in message for marker in (
            "no available kernel", "no viable backend", "no suitable kernel",
            "no operator found for memory_efficient_attention",
        )
    )


class Decoder:
    def __init__(self, model, device):
        self.model, self.device = model, device
        self.cached = True
        self.fallbacks = []

    def forward(self, ids, cache, cached, positions):
        model = self.model
        with torch.autocast(self.device.type, enabled=False), attention_context(model, self.device, positions):
            if cached:
                return model(ids, last_token_only=True, use_cache=True, kv_cache=cache)
            return model(ids, last_token_only=True, use_precomputed_rope=True), None

    def run(self, prompt, limit, forced=()):
        cache = None
        tokens = []
        logits_trace = []
        stop = "cap"
        for index in range(limit):
            past = len(prompt) + len(tokens)
            ids = (tokens[-1],) if self.cached and tokens else (*prompt, *tokens)
            inp = torch.tensor([ids], device=self.device)
            logits, cache = self.forward(inp, cache, self.cached, past)
            logits = logits[0, -1]
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("Nonfinite FP32 generation logits")
            if forced:
                logits_trace.append(logits.cpu())
                if index < len(forced):
                    tokens.append(forced[index])
                continue
            token = int(logits.argmax())
            if token == 0:
                stop = "eos"
                break
            tokens.append(token)
            if len(tokens) >= 12 and tokens[-4:] == tokens[-8:-4] == tokens[-12:-8]:
                stop = "repetition"
                break
        return tokens, stop, logits_trace

    def decode(self, prompt, limit, forced=()):
        try:
            return self.run(prompt, limit, forced)
        except (ValueError, RuntimeError) as exc:
            # Retry only specific cache compatibility, cache allocation or SDPA failures.
            if not self.cached:
                raise
            if isinstance(exc, torch.OutOfMemoryError):
                failure = "cached generation allocation failed"
            elif isinstance(exc, ValueError) and str(exc) == "KV cache dtype mismatch":
                failure = "KV cache dtype mismatch"
            elif backend_unavailable(exc):
                failure = "cached SDPA unavailable"
            else:
                raise
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.cached = False
        self.fallbacks.append(failure)
        return self.run(prompt, limit, forced)

    @torch.inference_mode()
    def probe(self, record):
        # Two forced non-EOS inputs ensure three forwards, even for an EOS-biased model.
        prompt = record.prompt
        forced = (record.answer[0], record.answer[0])
        if not forced[0] or len(prompt) + len(forced) > self.model.config["context_length"]:
            raise ValueError("Invalid multi-step generation probe")
        _, _, observed = self.decode(prompt, 3, forced)
        uncached = Decoder(self.model, self.device)
        uncached.cached = False
        _, _, reference = uncached.decode(prompt, 3, forced)
        torch.testing.assert_close(torch.stack(observed), torch.stack(reference), rtol=3e-4, atol=5e-4)
        return {"forwards": len(observed), "prompt_tokens": len(prompt),
                "mode": "cached_fp32" if self.cached else "uncached_fp32",
                "max_abs_difference": float((torch.stack(observed) - torch.stack(reference)).abs().max()),
                "fallbacks": self.fallbacks.copy()}


@torch.inference_mode()
def generate(decoder,prompt,tokenizer,max_new=56):
    limit = min(max_new,decoder.model.config["context_length"]-len(prompt))
    tokens, stop, _ = decoder.decode(prompt, limit)
    return tokenizer.decode(tokens), stop


@torch.inference_mode()
def anchor_nll(model, rows_by_domain,device):
    out = {}
    for domain,rows in rows_by_domain.items():
        all_ce = 0.
        tokens = 0
        for items in range(0,len(rows),8):
            chunk=rows[items:items+8]
            t=max(len(x) for x in chunk)-1
            inputs=torch.zeros((len(chunk),t),dtype=torch.long)
            labels,select=[],[]
            for i,ids in enumerate(chunk):
                inputs[i,:len(ids)-1]=torch.tensor(ids[:-1])
                select.extend(range(i*t,i*t+len(ids)-1))
                labels.extend(ids[1:])
            with torch.autocast(device.type,enabled=False):
                logits=model.supervised_logits(inputs.to(device),torch.tensor(select,device=device))
            all_ce+=float(torch.nn.functional.cross_entropy(logits.float(),torch.tensor(labels,device=device),reduction="sum"))
            tokens+=len(labels)
        out[domain]=all_ce/tokens
    return out


def generation_cases(encoded, limit):
    # Reserve the first pair from each long family before filling the short-family budget.
    groups = defaultdict(list)
    for record in encoded:
        groups[record.case.family].append(record)
    ordered = sorted(groups.values(), key=lambda records: len(records[0].prompt) <= 2048)
    selected = []
    for offset in range(0, max(map(len, ordered)), 2):
        for records in ordered:
            if len(selected) + 2 <= limit and len(records) > offset + 1:
                pair = records[offset:offset + 2]
                if pair[0].case.key.rsplit("-", 1)[0] != pair[1].case.key.rsplit("-", 1)[0]:
                    raise ValueError("Evaluation requires complete counterfactual pairs")
                selected.extend(pair)
    return selected


@torch.inference_mode()
def judge(model,encoded,tokenizer,device,anchors,decode_count,*,probe=False,micro=8):
    model.eval()
    rows={}
    answer_total=0.
    answer_count=0
    decoder=Decoder(model,device)
    proof=decoder.probe(max(encoded,key=lambda row:len(row.prompt))) if probe else None
    for chunk in learning.batches(encoded,micro,4600):
        x,i,y,m,f=learning.pack(chunk,device)
        with torch.autocast(device.type,enabled=False), attention_context(model,device,x.size(1)):
            logits=model.supervised_logits(x,i).float()
        _,_,ce,delta=learning.losses(logits,y,m,1.)
        mask=y!=0
        answer_total+=float(ce[mask].sum())
        answer_count+=int(mask.sum())
        margins=iter(delta.tolist())
        for base,record in zip(f.tolist(),chunk):
            first = next((j for j in range(len(record.answer)) if tokenizer.decode(record.answer[:j+1]).strip()),0)
            ix=base+first
            gold=record.answer[first]
            first_logit=logits[ix,gold]
            top=logits[ix]
            margin=next(margins) if record.divergence else None
            rows[record.case.key]={"family":record.case.family,"category":record.case.category,
                                   "first_rank":1+int((top>first_logit).sum()),
                                   "first_log_probability":float(top.log_softmax(-1)[gold]),"margin":margin,
                                   "expected":record.case.expected,"prompt_tokens":len(record.prompt)}
    counters=Counter()
    families=defaultdict(lambda:{"correct":0,"usable":0,"n":0})
    pair_votes=defaultdict(list)
    actual=0
    for record in encoded:
        key=record.case.key
        row=rows[key]
        pair_votes[key.rsplit("-",1)[0]].append((row["margin"],False))
    selected = generation_cases(encoded, decode_count)
    generated_pairs=defaultdict(list)
    for record in selected:
        answer,stop=generate(decoder,record.prompt,tokenizer)
        strict,content=answer_matches(record.case,answer)
        row=rows[record.case.key]
        allowed= strict and stop=="eos"
        row.update(response=answer,stop=stop,strict=strict,content=content,usable=allowed)
        group=families[record.case.family]
        group["correct"]+=content
        group["usable"]+=allowed
        group["n"]+=1
        counters[stop]+=1
        counters["correct"]+=content
        counters["usable"]+=allowed
        if "unknown" == record.case.expected:
            counters["abstention_n"]+=1
            counters["abstention_correct"]+=allowed
        generated_pairs[record.case.key.rsplit("-",1)[0]].append((record.case.expected,allowed))
        actual+=1
    comparable=[v for v in generated_pairs.values() if len(v)==2 and len({x[0] for x in v})==2]
    swap=sum(all(x[1] for x in v) for v in comparable)
    margins=[row["margin"] for row in rows.values() if row["margin"] is not None]
    paired_signs=[v for v in pair_votes.values() if len(v)==2 and all(x[0] is not None for x in v)]
    result={"cases":len(rows),"decoded":actual,"usable":counters["usable"],"correct":counters["correct"],
            "families":sum(x["usable"]>0 for x in families.values()),"family_counts":dict(families),
            "stops":dict(counters),"paired_usable":swap,"paired_n":len(comparable),
            "teacher_pair_both_positive":sum(all(x[0]>0 for x in v) for v in paired_signs),
            "teacher_pair_n":len(paired_signs),"first_top_1":sum(x["first_rank"]==1 for x in rows.values()),
            "mean_first_log_probability":statistics.mean(x["first_log_probability"] for x in rows.values()),
            "margin_mean":statistics.mean(margins) if margins else 0.,"answer_nll":answer_total/answer_count,
            "anchor_nll":anchor_nll(model,anchors,device),"cases_detail":rows,
            "evaluation_precision":"fp32","decode_fallbacks":decoder.fallbacks,
            "decode_probe":proof,"long_decoded":sum(len(x.prompt)>2048 for x in selected)}
    if not all(math.isfinite(result[key]) for key in ("answer_nll","margin_mean","mean_first_log_probability")):
        raise FloatingPointError("Nonfinite held-out evaluation")
    return result


def evaluate(model, encoded, tokenizer, device, anchors, decode_count, *, probe=False):
    try:
        return judge(model,encoded,tokenizer,device,anchors,decode_count,probe=probe)
    except torch.OutOfMemoryError:
        if device.type != "cuda":
            raise
    torch.cuda.empty_cache()
    result = judge(model,encoded,tokenizer,device,anchors,decode_count,probe=probe,micro=1)
    result["evaluation_fallback"] = "FP32 evaluation retried with one teacher-forced example per batch"
    return result


def strength(score):
    # Objective-independent ordering. Anchor drift is separately reported and bounded for promotion.
    return (score["paired_usable"],score["usable"],score["families"],score["correct"],
            score["teacher_pair_both_positive"],score["first_top_1"],score["margin_mean"])


def promotion(score):
    return (score["usable"]>=3 and score["families"]>=2 and score["paired_usable"]>=1
            and max(score["anchor_delta"].values())<=.15)
