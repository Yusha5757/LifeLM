"""Original online instruction pairs and rehearsal for progressive Session 2."""

from dataclasses import replace
from fractions import Fraction
import json
import random

from lifelm_campaign_v2 import data

VERSION = "lifelm-session2-authored-20261210"
PREVIOUS_CASES = data.cases
PREVIOUS_EVALUATION = data.evaluation
PREVIOUS_ANCHORS = data.anchors
NAMES = {
    "train": ("Haven", "Fenway", "Cotmar", "Ellwick", "Somley", "Brenton"),
    "preflight": ("Jeslin", "Terrow", "Ullen", "Berst", "Lemwick", "Hansel"),
    "adaptive": ("Elsin", "Parholt", "Stenley", "Venton", "Norden", "Darrow"),
    "confirmation": ("Farsley", "Kenlow", "Aven", "Roxton", "Rendell", "Elving"),
    "audit": ("Dorsin", "Alderley", "Wooden", "Voss", "Croft", "Fennen"),
}
FAMILIES = ("signed", "quantity", "ml-explanation", "write-line", "reply", "field", "report", "order")
MIXES = {
    "s2-skills": ("signed", "quantity", "ml-explanation", "signed", "quantity", "field", "order"),
    "s2-dialogue": ("reply", "write-line", "ml-explanation", "report", "reply", "write-line", "field"),
    "s2-bridge": FAMILIES,
    "s2-context": ("field", "report", "reply", "order", "ml-explanation", "signed"),
}
GLOSSARY = (
    ("learning rate", "It controls the size of each parameter update.", "A larger value makes a bigger step for the same gradient."),
    ("training batch", "It groups examples for a single gradient estimate.", "It collects a small set of examples before an update."),
    ("weight decay", "It discourages large parameter weights.", "It shrinks weights as part of the update."),
    ("data augmentation", "It creates training variations that preserve the intended label.", "It expands practice using transformed examples."),
    ("feature scaling", "It puts measurements on comparable numerical scales.", "It rescales inputs so magnitudes are easier to compare."),
    ("regularization", "It discourages fitting accidental patterns in the training examples.", "It constrains the fit to improve behavior on new examples."),
    ("class imbalance", "Some classes occur much more often than others.", "The training examples are distributed unevenly across labels."),
    ("calibration", "A predicted probability should agree with how often the event happens.", "Reliable confidence matches observed frequencies."),
    ("dropout", "It randomly suppresses some activations during training.", "It removes randomly selected activations while learning."),
    ("confusion matrix", "It counts predictions by both the predicted and true class.", "It tabulates predicted labels against the actual labels."),
    ("residual connection", "It adds a layer's input to its transformed output.", "It carries an earlier representation directly into the sum."),
    ("tokenization", "It divides text into units represented by token IDs.", "It converts text into a sequence of vocabulary indices."),
    ("beam search", "It keeps several high-scoring partial sequences during decoding.", "It expands multiple plausible continuations before choosing one."),
    ("checkpoint", "It saves trained parameters so the model can be loaded later.", "It records a recoverable model state at a specific point in training."),
    ("macro averaging", "It gives each class equal weight when averaging its score.", "It averages class-level scores uniformly across classes."),
    ("gradient clipping", "It limits the size of a gradient before a parameter update.", "It caps the gradient norm to prevent oversized steps."),
)
FRAMES = {
    "train": ("In a small experiment, what is the role of {topic}?",
              "Explain {topic} in one straightforward sentence.",
              "A workshop handout mentions {topic}. Explain the term without formulas."),
    "preflight": ("Write a quick definition of {topic} for a study group.",),
    "adaptive": ("A teammate asks about {topic}. State what it does in one sentence.",),
    "confirmation": ("Give a beginner a precise, single-sentence description of {topic}.",),
    "audit": ("I am revising my learning notes. Describe {topic} in plain English.",),
}

def make_pair(split, serial, family, rows):
    for index, row in enumerate(rows):
        question, answer, style, category, evidence, history = row
        rival = rows[1-index][1]
        yield data.Example(family,category,f"s2-{split}-{serial}-{family}-{index}",question,answer,
                           rival if rival!=answer else None,answer,style,evidence,history)

def short_pair(split, serial, family, advanced=False):
    rng=random.Random(data.seed_for(VERSION,split,serial,family))
    who, other=rng.sample(NAMES[split],2)
    values=rng.sample(range(2,31 if advanced else 13),4)
    a,b,c,d=values
    objects=rng.sample(("hammers","candles","baskets","badges","hooks","rulers","beads","belts","pins","coins"),3)
    first,second,third=objects
    worked=rng.random()<.32 and advanced and split in ("train","preflight")
    rows=[]
    for i,x in enumerate((b,c)):
        evidence,history=(),()
        if family in ("signed","quantity"):
            category,style="mathematics","integer"
            if family=="signed":
                op=serial%3
                n=(1 if serial%2 else -1)*a
                y=(-1 if i==0 else 1)*x
                symbol=("+","-","×")[op]
                val=(n+y,n-y,n*y)[op]
                stem=(f"The score adjustment is {n} {symbol} ({y}). What value results?",
                      f"Compute the signed expression {n} {symbol} ({y}).",
                      f"For a points ledger, what does {n} {symbol} ({y}) evaluate to?",
                      f"Calculate the integer represented by {n} {symbol} ({y}).",
                      f"What number is represented by the expression {n} {symbol} ({y})?")
                work=f"{n} {symbol} ({y}) = {val}."
            elif serial%2:
                val=Fraction(x*a,a+d)
                style="fraction"
                stem=(f"Share {x} litres between two jars in the ratio {a}:{d}. How much goes in the first jar?",
                      f"The first of two portions gets {a} shares and the other gets {d}. The whole amount is {x}. Find the first portion.",
                      f"Divide a total of {x} in ratio {a} to {d}. Find the amount in the {a}-share portion.",
                      f"What amount receives {a} of {a+d} equal shares when the total is {x}?",
                      f"Allocate {x} litres proportionally to weights {a} and {d}. What is the first allocation?")
                work=f"The first portion receives {a}/{a+d} of {x}, which is {val}."
            else:
                val=x*a+d
                stem=(f"There are {x} racks of {a} tools and {d} loose tools. Count all the tools.",
                      f"Combine {d} loose parts with {x} cartons of {a}. Find the inventory total.",
                      f"A depot receives {x} bundles of {a} pieces plus {d} separate pieces. Find the total.",
                      f"Find the total from {x} packets of {a} objects and another {d} objects.",
                      f"An order has {x} trays holding {a} objects each, and {d} more objects outside. How many objects arrived?")
                work=f"{x} × {a} + {d} = {val}."
            index={"train":serial%2,"preflight":0,"adaptive":2,"confirmation":3,"audit":4}[split]
            if worked:
                marker="Final answer:" if serial%2 else "Result:"
                question=stem[index]+f" Show one calculation, then end on a new line beginning {marker}"
                answer=f"{work}\n{marker} {val}"
                style="literal"
            else:
                question=stem[index]+" Give only the exact number."
                answer=str(val)
        elif family=="ml-explanation":
            category,style="ml","literal"
            # Hold out four topic pairs as a conservative transfer check.
            indices=range(12) if split in ("train","preflight") else range(8,16)
            choose=random.Random(data.seed_for(serial,"terms")).sample(list(indices),2)
            topic,definition,alternative=GLOSSARY[choose[i]]
            question=FRAMES[split][serial%len(FRAMES[split])].format(topic=topic)
            answer=(alternative if split=="train" and serial%3==0 else definition)
        elif family=="write-line":
            category,style="format","literal"
            material=(first,second)[i]
            if serial%3==0:
                question=f"Render the word {material} in capital letters, without punctuation."
                answer=material.upper()
            elif serial%3==1:
                question=f"Print a two-line label. Put Batch = {x} on line one and Tools = {material} on line two."
                answer=f"Batch = {x}\nTools = {material}"
            else:
                question=f"Return a single JSON object for {material} with name as text and units as the integer {x}."
                answer=json.dumps({"name":material,"units":x},separators=(",",":"))
                style="json"
        elif family=="reply":
            category,style="conversation","literal"
            material=(first,second)[i]
            if serial%2:
                history=((f"Set aside the {third} for a possible loan.","I marked them as pending."),
                         (f"The loan is cancelled. Reserve the {material} for the lesson instead.","I updated the reservation."))
                question=("Confirm the current reservation in one complete sentence." if split in ("train","preflight")
                          else "Which reservation is still in effect? Reply in one complete sentence.")
                answer=f"The {material} are reserved for the lesson."
            else:
                question=(f"I spilled the {material} on the floor. What should I do first?"
                          if split in ("train","preflight") else f"I dropped a box of {material}. Give a short cleanup instruction.")
                answer=f"Pick up the {material} and put them back in the box."
        elif family=="order":
            category,style="english","literal"
            noun=(first,second)[i]
            question=f"Edit this line so it starts with a capital and ends with a period: the {noun} are ready"
            answer=f"The {noun} are ready."
        elif family=="field":
            category,style="grounded","words"
            evidence=(f"The printed roster lists {who} with {a} cancelled orders.",
                      f"Dispatch log for {other}: usable stock, {d} {third}.",
                      f"Dispatch log for {who}: usable stock, {x} {first}.")
            evidence=tuple(sorted(evidence,key=lambda s:data.seed_for(s,serial)))
            question=(f"Read usable stock for {who}. Give only the number." if split in ("train","preflight")
                      else f"According to the dispatch log, what is the usable count for {who}?")
            answer=str(x)
        else:
            category,style="grounded","literal"
            field=(first,second)[i]
            evidence=(f"An unverified request mentions {third} for {who}.",
                      f"The checked request for {other} lists {d} {third}.",
                      f"The signed request for {who} lists {x} {field}." if i==0 or serial%3 else
                      f"The signed request for {who} lists {field} and omits their count.")
            question=f"Use the signed request for {who}. Give its quantity in a sentence, or explain what is missing."
            answer=(f"The signed request lists {x} {field}." if i==0 or serial%3 else
                    "The signed request does not give a quantity.")
        # Distinct presentation outside the core training split also separates repeated templates.
        if split not in ("train","preflight") and family in ("field","write-line","report","order","reply"):
            qualifier={"adaptive":"For a handover, ","confirmation":"For a follow-up, ","audit":"At a new workstation, "}[split]
            question=qualifier+question[0].lower()+question[1:]
        rows.append((question,answer,style,category,evidence,history))
    return tuple(make_pair(split,serial,family,rows))

def long_pair(split, serial, length, depth, hops):
    rng=random.Random(data.seed_for(VERSION,split,serial,length))
    name,other=rng.sample(NAMES[split],2)
    value_a,value_b=rng.sample(("cedar","comet","poppy","quartz","reef","fern","mint","rain","agate"),2)
    code=rng.randrange(211,701)
    # Annotations and red herrings vary independently of the authoritative entries.
    passages=[]
    for i in range(length//41):
        station=rng.choice(NAMES[split])
        n,m=rng.sample(range(12,998),2)
        passages.append(rng.choice((
            f"At the {station} bench, a draft inventory reported {n} bolts and {m} hooks. A later copy filed the hooks with spare parts.",
            f"The night crew at {station} tagged {n} packets and delivered {m} cartons. These cartons were held for routine inspection.",
            f"A visitor at {station} counted {n} display pieces. The inventory clerk added a separate note about {m} boxes in storage.",
            f"An unverified memo for {station} mentions cupboard {n} and {m} seals. That memo is kept beside routine shipping records.",
        )))
    count=len(passages)
    at=int(depth*(count-1))
    rows=[]
    for i,value in enumerate((value_a,value_b)):
        evidence=list(passages)
        missing=(serial%4==2 and i==1)
        wrong_code=code+1 if missing else code
        if hops:
            evidence.insert(at,f"Signed route sheet. The crate for {name} has storage ID {wrong_code}.")
            evidence.insert(max(0,count-at),f"Verified ledger. Storage ID {code} is assigned the mark {value}.")
            question=f"Use the signed route sheet and verified ledger. What mark is assigned to the crate for {name}? If absent, say unknown."
        else:
            detail="the mark was omitted" if missing else f"mark {value}"
            evidence.insert(at,f"Approved dispatch note. The crate for {name} has {detail}.")
            question=f"Read the approved dispatch note. What mark does it give for the crate for {name}? If absent, say unknown."
        evidence.insert((at+9)%(count+1),f"An obsolete worksheet uses the mark {value_b if not i else value_a} for the crate for {other}.")
        if split in ("adaptive","confirmation","audit"):
            question={"adaptive":"During review, ","confirmation":"At receiving, ","audit":"After the inventory, "}[split]+question[0].lower()+question[1:]
        rows.append((question,"unknown" if missing else value,"words","grounded",tuple(evidence),()))
    return tuple(make_pair(split,serial,"long-link" if hops else "long-select",rows))

def cases(split,mix,step,batch,seed,length=2048,ramp=1000):
    if mix not in MIXES:
        yield from PREVIOUS_CASES(split,mix,step,batch,seed,length,ramp)
        return
    rehearsal="balanced" if mix!="s2-context" else "grounding"
    old=iter(PREVIOUS_CASES(split,rehearsal,step,batch,data.seed_for(VERSION,seed),length,ramp))
    families=MIXES[mix]
    for slot in range(batch//2):
        prev=(next(old),next(old))
        serial=data.seed_for(VERSION,split,mix,step,seed,slot)
        long=length>2048 and bool(prev[0].evidence) and prev[0].family.startswith("long-")
        if serial%5<2:
            yield from prev
        elif long:
            yield from long_pair(split,serial,length,.08+.85*((serial//5)%997)/997,(serial//11)%2)
        else:
            family=families[(step*(batch//2)+slot+seed)%len(families)]
            yield from short_pair(split,serial,family,step>=max(12,ramp//5))

def evaluation(split,length,quick=False):
    if length>2048:
        for index,depth in enumerate((.08,.48,.88) if not quick else (.22,.82)):
            for hops in (0,1):
                yield from long_pair(split,data.seed_for(VERSION,split,index,hops)%100000,length,depth,hops)
    for family in FAMILIES:
        for index in range(1 if quick else 3 if split=="adaptive" else 4):
            yield from short_pair(split,data.seed_for(VERSION,split,family,index),family,True)
    for row in PREVIOUS_EVALUATION(split,length,quick):
        if not row.family.startswith("long-"):
            yield row

DONORS = {
    "math": (
        "The amount left after a transaction can be negative. A debit reduces the balance by its amount.",
        "A ratio compares two amounts. Scaling both terms by the same nonzero factor leaves the ratio unchanged.",
        "To add unlike fractions, first express them with equal denominators. Then add the numerators.",
        "A linear equation can be simplified by applying the same addition to both sides.",
        "A counterexample is sufficient to disprove a universal statement, even if several examples support it.",
        "A rate such as distance per hour divides a quantity by the time spent traveling.",
        "An odd integer has remainder one on division by two. An even integer has remainder zero.",
        "The average of a group is its sum divided by the number of observations.",
    ),
    "ml": (
        "A feature is an input measurement. A supervised target is the value the model is trained to predict.",
        "An evaluation set estimates generalization only when its observations were excluded from the fit.",
        "During training the loss guides changes to the parameters. During prediction the parameters stay fixed.",
        "A classifier can appear reliable if the dominant label is very common. Review its performance for each class.",
        "A nonlinear activation changes the form of a representation so that several linear layers do not collapse to one.",
        "Gradient descent moves a parameter opposite the local derivative of the objective.",
        "Numerical precision determines the range and granularity of values used by an arithmetic operation.",
        "A probability model assigns scores to candidate events and normalizes them to sum to one.",
    ),
    "english": (
        "The museum guide left a second map by the door so the next group could find the courtyard.",
        "Before reopening the workshop, the crew checked both the storage shelves and the emergency exit.",
        "After the evening class, the students compared several ways of organizing their notes.",
        "A short reply can acknowledge the question and clarify which detail needs a decision.",
        "The innkeeper carried the damp coats inside while the visitors waited by the front steps.",
        "A reader who encounters an unfamiliar phrase often checks the sentences around it.",
        "A strong revision keeps the original meaning while repairing an ambiguous reference.",
        "The librarian moved the display after a visitor pointed out that it blocked the sign.",
    ),
}
HOLDOUT = {
    "math": (
        "A common factor may be cancelled in a quotient if its value is nonzero.",
        "The diagonal of a rectangle connects two opposite corners.",
        "A strict inequality excludes equality at the boundary.",
    ),
    "ml": (
        "Some observations influence a robust estimator less when their errors are extreme.",
        "A label prediction and a probability estimate answer related but distinct questions.",
        "A smaller validation score can be compared only when the same loss is computed on the same observations.",
    ),
    "english": (
        "The courier asked which entrance stayed open after the market closed.",
        "At dusk, several neighbors returned to the square to retrieve their chairs.",
        "The revised instruction named the correct parcel and omitted the unrelated order.",
    ),
}

def anchors(split,tokenizer):
    extra=DONORS if split=="train" else HOLDOUT
    for domain,rows in PREVIOUS_ANCHORS(split,tokenizer):
        yield domain,tuple(rows)+tuple(tuple(tokenizer.encode(x).ids) for x in extra[domain])

def install():
    data.MIX.update({name:families for name,families in MIXES.items()})
    data.cases=cases
    data.evaluation=evaluation
    data.anchors=anchors
