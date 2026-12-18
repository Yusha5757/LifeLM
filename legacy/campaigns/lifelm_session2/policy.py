"""Progressive warm starts, with short and long evidence kept separately."""

from lifelm_campaign_v2.portfolio import Trial,profile_key

CONTEXT="long4-frequency-ramp"
SHORT="all-online-traces"
CONSERVATIVE="foundation-lora"
PROFILE_BUDGETS={
    "2048-full":.28,"2048-lora":.37,"4096-full":1.70,"8192-full":4.18,"8192-lora":4.78,
}

def drift(score):
    return max(score["anchor_delta"].values(),default=0.)

def long_usable(score):
    return sum(score["family_counts"].get(key,{}).get("usable",0) for key in ("long-select","long-link"))

def quality(score):
    # No promotion on NLL or EOS alone. The drift bound is a proxy screen.
    return (drift(score)<=.12,score.get("new_short_usable",0),score.get("new_short_pairs",0),
            score.get("new_short_families",0),score["paired_usable"],score["usable"],
            long_usable(score),-drift(score),score["teacher_pair_both_positive"])

def context_quality(item):
    score=item["receipt"]["score"]
    n=score["long_decoded"]
    usable=long_usable(score)
    return (drift(score)<=.12,usable>=max(4,(n+1)//2) and item["length"]==8192,
            usable/max(1,n),usable,score.get("new_short_usable",0),-drift(score))

def checkpoint_quality(score):
    if score["long_decoded"]:
        return (drift(score)<=.12,long_usable(score),score.get("new_short_usable",0),
                score["paired_usable"],score["usable"],-drift(score))
    return quality(score)

def build():
    # Long windows let each warm start progress through thousands of updates.
    # If a branch plateaus, the next eligible comparison can start promptly.
    routes=[
        ("skills-primary",108,"s2-skills",2048,"full",3.8e-6,.75,.12,None,"Fresh optimizer from the best retention-adjusted checkpoint"),
        ("context-4k-bridge",96,"s2-context",4096,"full",3.5e-6,.64,.18,CONTEXT,"Consolidate the retained 4K profile with alternate evidence wording"),
        ("dialogue-first",94,"s2-dialogue",2048,"lora",4.5e-5,.82,.14,None,"Constrained updates for useful sentences, explanations and instruction following"),
        ("context-8k-progression",100,"s2-context",8192,"full",2.7e-6,.72,.15,None,"Extend an earned 4K boundary to 8K with short rehearsal"),
        ("signed-and-quantity",95,"s2-skills",2048,"full",3.0e-6,.82,.10,None,"Extend the strongest short trajectory on numerical and ML fundamentals"),
        ("mixed-consolidation",108,"s2-bridge",2048,"full",2.3e-6,.88,.13,None,"Consolidate short transferable gains from the strongest eligible parent"),
        ("context-8k-lora",82,"s2-context",8192,"lora",3.1e-5,.88,.15,None,"Use constrained 8K adaptation when the verified full route stalls or exits"),
        ("conversation-and-formats",94,"s2-dialogue",2048,"lora",3.6e-5,.95,.11,None,"Strengthen complete text replies without discarding grounded accuracy"),
        ("cross-family-bridge",100,"s2-bridge",2048,"full",2.1e-6,1.1,.10,None,"Broaden whichever verified short route improved usable generation"),
        ("retention-recovery",104,"s2-bridge",2048,"lora",2.7e-5,1.2,.08,None,"Recover from proxy drift using low-rank updates and stronger Base KL"),
        ("context-4k-retain",88,"s2-context",4096,"full",2.2e-6,.95,.13,None,"Retain stable 4K behavior when the 8K gate is unavailable"),
        ("grounded-answers",78,"s2-context",2048,"full",2.6e-6,.95,.15,None,"Practice complete grounded responses and explicit abstention"),
        ("larger-sign-ranges",88,"s2-skills",2048,"lora",2.8e-5,1.0,.10,None,"Repeat only the targeted numerical route with constrained updates"),
        ("low-drift-bridge",90,"s2-bridge",2048,"full",1.8e-6,1.15,.09,None,"Use a conservative final bridge from a verified existing candidate"),
        ("short-replay-consolidation",90,"s2-dialogue",2048,"full",2.0e-6,1.10,.10,None,"Consolidate sentence formats and fluency when extended routes are unavailable"),
        ("short-foundation-transfer",88,"s2-skills",2048,"lora",2.5e-5,1.12,.10,None,"Adapt the strongest verified 4K-derived anchor to short skills"),
        ("short-counterfactuals",90,"s2-context",2048,"lora",2.6e-5,1.12,.18,None,"Check bidirectional evidence use with a conservative short recipe"),
        ("short-positive-supervision",62,"s2-bridge",2048,"full",1.9e-6,1.15,0.,None,"Use a positive-only bridge when the conditional margin routes stalled"),
        ("short-complete-replies",52,"s2-dialogue",2048,"lora",2.4e-5,1.18,.08,None,"Preserve an independent short fallback for complete replies with lighter EOS weight"),
    ]
    result=[]
    for i,(name,minutes,mix,length,mode,lr,anchor,pair,parent,why) in enumerate(routes):
        config={"name":name,"mix":mix,"mode":mode,"length":length,"lr":lr,"anchor":anchor,"pair":pair,
                "legacy_percent":0,"evaluation_rows":44,"seed":21617+2129*i,"eos":.60,
                "replay_ce":.025,"batch":32 if length==2048 else 4,"rank":16}
        if length>2048:
            config.update(micro=1,evaluation_rows=56,rope="ramp" if length==4096 else "pi")
        if name=="short-complete-replies":
            config["eos"]=.48
        result.append(Trial(name,minutes,config,why,i//3,parent))
    return result


class Progressive:
    def __init__(self, primary):
        self.primary=primary
        self.waiting=build()
        self.dropped=[]
        self.asked=set()
        self.finished=set()

    def take(self,seconds,profile,verified,selected,room):
        if not room or seconds<360:
            return None
        staged=[x for x in selected if x["name"] not in (CONTEXT,SHORT,CONSERVATIVE,self.primary)
                and x["receipt"]["score"] and "new_short_usable" in x["receipt"]["score"]]
        short=sorted((x for x in staged if x["length"]==2048 and drift(x["receipt"]["score"])<=.12
                      and x["receipt"]["score"]["new_short_usable"]>=2),
                     key=lambda x:quality(x["receipt"]["score"]),reverse=True)
        long=sorted((x for x in staged if x["length"]>2048 and drift(x["receipt"]["score"])<=.12
                     and long_usable(x["receipt"]["score"])>=3),key=context_quality,reverse=True)
        previous={x["name"] for x in selected}
        for t in tuple(self.waiting):
            if not verified.get(profile_key(t.config)):
                self.waiting.remove(t)
                self.dropped.append({"name":t.name,"reason":"Required profile did not pass preflight"})
                continue
            index=t.config["length"]
            if t.name.startswith("context-8k") and not long and "context-4k-bridge" in self.asked-self.finished:
                # Leave the 8K route pending while its parent is still in flight.
                # A remaining independent experiment may use the already verified V2.1 4K warm start.
                if seconds>6500 and any(x.config["length"]==2048 for x in self.waiting):
                    continue
            if t.parent:
                parent=t.parent
            elif index>2048:
                parent=long[0]["name"] if long else CONTEXT
            elif short:
                parent=short[0]["name"]
            else:
                parent=self.primary
            if parent not in previous:
                continue
            self.waiting.remove(t)
            self.asked.add(t.name)
            return t.clone(parent=parent)
        return None


def stalled(records):
    if len(records)<6:
        return None
    tail=records[-4:]
    if all(drift(row)>.24 for row in tail[-3:]):
        return "Session 2 authored retention proxy regressed repeatedly"
    first,last=tail[0],tail[-1]
    better_generation=(last["new_short_usable"]>first["new_short_usable"]
                       or last["new_short_pairs"]>first["new_short_pairs"]
                       or long_usable(last)>long_usable(first))
    if not better_generation and last["answer_nll"]>first["answer_nll"]+.16 and drift(last)>drift(first)+.05:
        return "usable answers stalled while likelihood and retention both deteriorated"
    return None
