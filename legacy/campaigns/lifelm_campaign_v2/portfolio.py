"""Bounded experimental portfolio and auditable fallback selection."""

from dataclasses import asdict, dataclass
import math

from .evaluation import promotion, strength


@dataclass(frozen=True)
class Trial:
    name: str
    minutes: int
    config: dict
    rationale: str
    phase: int
    parent: str | None = None

    def clone(self, **changes):
        return Trial(**{**asdict(self),**changes})


def build():
    result=[]
    def add(name,min_,mix,phase,why,**settings):
        result.append(Trial(name,min_,{"name":name,"mix":mix,**settings},why,phase))
    add("balanced-ce",25,"balanced",0,"Matched first-stage control",pair=0.,eos=1.)
    add("balanced-input-margin",25,"balanced",0,"Matched control with only a first-divergent-token margin",pair=.16,eos=1.)
    add("foundation-ce",24,"foundation",0,"Learn atomic operations at low curriculum difficulty",pair=0.,eos=.65)
    add("foundation-input-margin",24,"foundation",0,"Teach both directions of simple input changes",pair=.22)
    add("guided-arithmetic",32,"arithmetic",0,"Increase exact arithmetic and short worked examples",pair=.18,first=1.25)
    add("guided-evidence",32,"grounding",0,"Increase field binding, counterfactual and abstention exposure",pair=.18)
    add("guided-language",34,"language",1,"Test language and explanations with authored retention anchors",pair=.18)
    add("foundation-seed-2",38,"foundation",1,"Measure seed sensitivity on the same controlled curriculum",pair=.22,seed=5291)
    add("foundation-early-steps",40,"foundation",1,"Test whether an earlier learning trajectory depends on higher full learning rate",lr=1.6e-5,pair=.22)
    add("foundation-slow",40,"foundation",1,"Separate low drift from insufficient optimization",lr=4e-6,pair=.22,anchor=.55)
    add("evidence-lora",43,"grounding",1,"Bound update capacity with the same resolution tasks",mode="lora",lr=9e-5,pair=.22)
    add("arithmetic-lora",43,"arithmetic",1,"Check whether constrained updates suffice for rule acquisition",mode="lora",lr=8e-5,pair=.18)
    add("mixed-strict-format",42,"balanced",1,"Higher early-token supervision while preserving EOS",pair=.18,first=1.6)
    add("shorter-eos-tilt",41,"grounding",1,"Test moderate EOS reweighting only with output and overrun monitoring",pair=.18,eos=.35)
    add("low-margin",40,"balanced",1,"Check that the directional term helps beyond token CE",pair=.06)
    add("high-margin",40,"balanced",1,"Bound downside of stronger negative evidence discrimination",pair=.32)
    add("heldout-strong-kl",45,"language",2,"Preservation-weight sensitivity at matched task distribution",anchor=.8)
    add("heldout-ce-replay",45,"language",2,"Isolate authored replay CE from teacher KL",anchor=0.,replay_ce=.15)
    add("no-retention-matched",44,"foundation",2,"Run the foundation objective without auxiliary retention as a control",anchor=0.)
    add("source-diverse-balance",43,"balanced",2,"Add more original verified older source families",legacy_percent=30)
    add("all-online-traces",43,"balanced",2,"Test whether legacy instruction formats impede the new curriculum",legacy_percent=0)
    add("ground-abstention-seed2",43,"grounding",2,"Check seed and paired evidence behavior",seed=3083,pair=.28)
    add("wordwork-lora",45,"language",2,"Check constrained adaptation for ordinary language",mode="lora",lr=9e-5,rank=24)
    add("foundation-lora",45,"foundation",2,"Hold the foundational sampling regime constant and vary adaptation capacity",
        mode="lora",lr=9e-5,anchor=.55)
    add("long4-pi",48,"grounding",1,"Fresh-Base 4K PI evidence retrieval and short rehearsal",
        length=4096,batch=4,micro=1,lr=7e-6,pair=.22,legacy_percent=5)
    add("long4-frequency-ramp",48,"grounding",1,"Isolate a different fixed frequency compression profile",
        length=4096,batch=4,micro=1,lr=7e-6,pair=.22,rope="ramp",legacy_percent=5)
    add("long8-pi",54,"grounding",2,"Direct genuine 8K adaptation against the staged extension",
        length=8192,batch=4,micro=1,lr=6e-6,pair=.22,legacy_percent=5)
    add("long8-lora",50,"grounding",2,"Memory and retention comparison under actual distant supervision",
        length=8192,batch=4,micro=1,lr=7e-5,pair=.22,mode="lora",legacy_percent=5)
    add("long4-rank32",46,"language",3,"Long adaptation with optional lower parameter drift",
        length=4096,batch=4,micro=1,lr=8e-5,pair=.16,mode="lora",rank=32)
    add("long8-strong-ground",55,"grounding",3,"Stronger attribution margin and preservation on long evidence",
        length=8192,batch=4,micro=1,lr=6e-6,pair=.32,anchor=.55)
    add("stage-arithmetic-mixed",50,"arithmetic",3,"Transfer positive foundational weights to more difficult arithmetic",
        lr=6e-6,pair=.18)
    add("stage-grounding-mixed",50,"grounding",3,"Transfer positive foundational weights to broader grounded reasoning",
        lr=6e-6,pair=.16)
    add("stage8-from-4k",52,"grounding",3,"Compare weight-only 4K-to-8K progression against direct 8K",
        length=8192,batch=4,micro=1,lr=4e-6,pair=.20)
    add("seed-confirmed-full",46,"balanced",3,"Assess repeatability before trusting a single favorable trajectory",
        lr=8e-6,seed=4821,pair=.16)
    add("alternate-language-format",45,"language",3,"Test higher legacy diversity against the online language variants",
        lr=7e-6,legacy_percent=25,first=1.4,pair=.16)
    add("hard-arithmetic-transfer",48,"arithmetic",3,"Assess a longer compositional arithmetic ablation with strong replay",
        lr=6e-6,replay_ce=.10,anchor=.45,pair=.24)
    return sorted(result,key=lambda trial:trial.phase)


def profile_key(config):
    length=config.get("length",2048)
    if length==2048:
        return "short"
    return f"{length}-{config.get('mode','full')}-{config.get('rope','pi')}"


class Portfolio:
    def __init__(self):
        self.waiting=build()
        self.asked=set()
        self.dropped=[]
        self.online_extensions=set()

    def take(self, available_secs, measured, profile_ok, selected, room):
        if available_secs<240 or not room:
            return None
        # Use successful fronts to allocate dedicated follow-ups without gating baseline or fallback work.
        for chosen in sorted(selected,key=lambda v:strength(v["receipt"]["score"]),reverse=True):
            score=chosen["receipt"]["score"]
            length=chosen["length"]
            if not promotion(score) or length==8192:
                continue
            fork=f"promoted-{length}-{chosen['name']}"
            # Bound follow-up depth so useful alternatives retain compute and the run remains auditable.
            if chosen["name"].startswith("promoted") or fork in self.online_extensions or len(self.online_extensions)>=3:
                continue
            new_length=8192 if length==4096 and profile_ok.get("8192-full-pi") else length
            if not profile_ok.get(profile_key({"length":new_length}),False):
                continue
            self.online_extensions.add(fork)
            mix = "grounding" if new_length>2048 else "balanced"
            config={"name":fork,"mix":mix,"length":new_length,"lr":5e-6,"pair":.13,
                    "anchor":.45,"legacy_percent":10}
            if new_length>2048:
                config.update(batch=4,micro=1)
            return Trial(fork,55,config,"Escalate strict paired improvements from authenticated native weights",3,chosen["name"])
        for trial in list(self.waiting):
            level=profile_key(trial.config)
            if not profile_ok.get(level,False):
                self.waiting.remove(trial)
                self.dropped.append({"name":trial.name,"reason":f"Required {level} preflight failed"})
                continue
            if trial.name=="stage8-from-4k":
                viable=[x for x in selected if x["length"]==4096 and promotion(x["receipt"]["score"])]
                if not viable:
                    self.waiting.remove(trial)
                    self.dropped.append({"name":trial.name,"reason":"4K progression was not earned by paired generation"})
                    continue
                trial=trial.clone(parent=max(viable,key=lambda x:strength(x["receipt"]["score"]))["name"])
            if trial.name in ("stage-arithmetic-mixed","stage-grounding-mixed"):
                viable=[x for x in selected if x["length"]==2048 and promotion(x["receipt"]["score"])]
                if viable:
                    trial=trial.clone(parent=max(viable,key=lambda x:strength(x["receipt"]["score"]))["name"])
            self.waiting=[x for x in self.waiting if x.name!=trial.name]
            self.asked.add(trial.name)
            return trial
        return None


def fit(trial,remaining,profile,micro,interval_s=420):
    # Duration is a cap. Tokens and update ceiling follow measured work per update.
    wall=min(trial.minutes*60,max(0,remaining-135))
    shape=trial.config.get("length",2048)
    mode=trial.config.get("mode","full")
    baseline={"full":.307,"lora":.516,"4k":.87,"8k":2.29}
    estimate=profile.get((shape,mode),baseline["4k" if shape==4096 else "8k" if shape==8192 else mode])
    estimate=max(.04,float(estimate))
    # A deliberately wide step ceiling prevents fast arms exhausting nominal budgets.
    step_ceiling=max(64,math.ceil(wall/estimate*1.65))
    interval=max(60,min(1800,round(interval_s/estimate)))
    config={**trial.config,"steps":step_ceiling,"interval":interval,"stage":f"phase-{trial.phase}",
            "micro":trial.config.get("micro",micro),"warmup":min(200,max(15,interval//5))}
    return config,wall,{"median_update_s_used":estimate,"planned_examples_max":step_ceiling*config.get("batch",32),
                         "estimated_pre_monitor_updates":int(wall/estimate),"evaluation_interval":interval}


def stalled(records):
    if len(records)<4:
        return None
    tail=records[-3:]
    if all(max(x["anchor_delta"].values())>.22 for x in tail):
        return "repeated large held-out language-anchor regression"
    if (tail[-1]["usable"]<tail[0]["usable"] and tail[-1]["answer_nll"]>tail[0]["answer_nll"]+.10):
        return "held-out generation and answer likelihood both regressed"
    if (all(x["usable"]==0 and x["paired_usable"]==0 for x in tail)
            and tail[-1]["first_top_1"]<=tail[0]["first_top_1"]
            and tail[-1]["teacher_pair_both_positive"]<=tail[0]["teacher_pair_both_positive"]
            and tail[-1]["answer_nll"]>=tail[0]["answer_nll"]-.025
            and tail[-1]["margin_mean"]<=tail[0]["margin_mean"]+.02):
        return "generation, first tokens, conditional margins and answer NLL all stalled"
    return None


def clock_budget(hours,quota,charge,setup):
    if not (0<hours<=11 and quota>0 and charge in (1,2) and 0<=setup<720):
        raise ValueError("Invalid quota or wall budget")
    # 30 minutes reserve for end-of-session evaluation, app telemetry, and output commit.
    limit=min(hours*3600,(quota-.25)*3600/charge)-setup-1800
    if limit<1200:
        raise ValueError("Insufficient quota for the committed campaign")
    return limit
