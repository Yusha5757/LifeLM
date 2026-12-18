"""Generate verified fictional record-binding examples and disjoint evaluations."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import re

from lifelm_v02_week_3.inference.prompting import format_prompt


INDEPENDENT_SHA256 = "0e20ae12bb58ee99a6d83c51cacd7f5f4224a6fac4c055ce70dbdaf5e6c86d1b"


@dataclass(frozen=True)
class Family:
    id: str
    keys: str
    values: str
    record: str
    question: str
    paraphrase: str
    context: str
    distractor: str


TRAIN = (
    Family("camera-storage", "tripod|flash|camera strap|battery case|kit lens|lens hood|filter tube|meter",
           "tall cabinet|low cabinet|green box|orange bin|plastic chest|small drawer|long shelf",
           "The {key} goes in the {value}.", "Where does the {key} go?", "Give the storage location for the {key}.",
           "The equipment manager left these packing notes.", "Keep the lights off in the store room."),
    Family("lesson-helper", "reading group|art group|music group|science group|drama group|study group|chess group",
           "Amir|Mina|Devon|Nelly|Tara|Evan|Finn|June",
           "For the {key}, ask {value} to help.", "Who helps the {key}?", "Name the helper assigned to the {key}.",
           "The school office posted a list of helpers.", "The list is for afternoon lessons."),
    Family("boat-label", "mail boat|fishing boat|repair boat|patrol boat|tug|ferry|survey boat",
           "moon|kite|fern|bear|whale|robin|rose|star",
           "The {key} has a tag marked {value}.", "What mark is on the {key}?", "Read the tag on the {key}.",
           "The dock workers record the tags before departure.", "The blue fuel drums stay on the dock."),
    Family("shop-day", "repair bench|order counter|return desk|gift counter|lamp stall|map kiosk|ticket booth",
           "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday",
           "The {key} opens on {value}.", "What day does the {key} open?", "Read the opening day for the {key}.",
           "These are the changes to the market timetable.", "The market has two entrances."),
    Family("meter-reading", "east well|west well|test well|main tank|reserve tank|north tank|deep well",
           "12 liters|17 liters|23 liters|35 liters|41 liters|52 liters|63 liters|78 liters",
           "At noon the {key} held {value}.", "How much did the {key} hold at noon?", "Give the recorded volume for the {key}.",
           "A field worker collected the level readings.", "The chart lists only observations from one day."),
    Family("game-card", "guard|runner|captain|miner|builder|scout|fisher",
           "brook|stone|feather|spoon|sail|mist|spark|plum",
           "Write {value} next to the {key} on the score card.", "What word should appear next to the {key}?",
           "Give the word assigned to the {key}.",
           "A volunteer drafted the labels for a game.", "Every player starts with three counters."),
    Family("trail-desk", "river path|forest path|valley path|ridge path|marsh path|hill path|lakeside path",
           "table five|red canopy|stone gate|west window|wooden bench|yellow tent|rear entrance",
           "Get the permit for the {key} at the {value}.", "Where should I get the permit for the {key}?",
           "Name the permit pickup location for the {key}.",
           "The walking club shared its permit instructions.", "Hats are useful in warm weather."),
    Family("stage-light", "front platform|left stage|rear platform|reading stage|back curtain|right stage|entry arch",
           "yellow|navy|jade|orange|violet|pink|green|white",
           "Shine a {value} light onto the {key}.", "Which color goes on the {key}?", "Give the light color for the {key}.",
           "The stage crew received the following instructions.", "All power leads have been checked."),
    Family("field-message", "west station|pump station|hill station|north station|road station|main shed|gate station",
           "CLEAR|CHECK|READY|PAUSE|SEND|ALERT|WAIT|WATCH",
           "Transmit the word {value} to the {key}.", "What word should I transmit to the {key}?",
           "Read the dispatch word for the {key}.",
           "The radio operator wrote the message plan on a card.", "The operators should speak slowly."),
    Family("archive-room", "winter packet|spring packet|summer packet|autumn packet|budget packet|audit packet|plan packet",
           "room nine|room four|small office|basement office|annex desk|front office|east wing",
           "The {key} is filed in the {value}.", "Where is the {key} filed?", "Name the filing location of the {key}.",
           "A clerk listed the file locations for the archive.", "Keep drinks out of the archive."),
    Family("fixture-material", "gate hinge|north rail|door stop|sign bracket|lamp clip|roof hook|shelf peg",
           "stainless steel|black rubber|copper|oak|soft pine|hard plastic|glass|canvas",
           "Make the {key} from {value}.", "What is the {key} made from?", "Give the specified material for the {key}.",
           "These are the instructions for the repair shop.", "Wear safety glasses near the workbench."),
    Family("counter-price", "paper flag|paper badge|small ribbon|cloth band|name card|desk plaque|felt patch",
           "6 tokens|8 tokens|11 tokens|14 tokens|19 tokens|25 tokens|31 tokens",
           "The price of the {key} is {value}.", "What does the {key} cost?", "Give the price listed for the {key}.",
           "A small fair printed a price list.", "The stall will take tokens after lunch."),
    Family("garden-card", "west bench|east bench|stone pot|long trough|square bed|round bed|window box",
           "sage|lemon balm|thyme|rosemary|parsley|oregano|mint|basil",
           "Plant {value} by the {key}.", "Which herb belongs by the {key}?", "Name the herb assigned to the {key}.",
           "The gardeners sketched the planting plan.", "Check that each plant gets enough water."),
    Family("instrument-check", "bass drum|flute|cello|violin|tuba|snare drum|clarinet",
           "8 am|9 am|10 am|11 am|noon|1 pm|2 pm|3 pm",
           "The {key} will be checked at {value}.", "When will you check the {key}?", "Give the scheduled time for the {key}.",
           "The music teacher sent the room schedule.", "The custodian has the spare keys."),
    Family("stamp-mark", "entry sheet|exit sheet|transfer sheet|review sheet|return sheet|checklist|work order",
           "two dots|wide stripe|small square|three lines|large arrow|tiny circle|half moon",
           "Put a stamp showing {value} on the {key}.", "What stamp should be on the {key}?",
           "Describe the stamp assigned to the {key}.",
           "The office uses marks to distinguish forms.", "Discard the paper covers."),
    Family("fold-count", "art display|cloth rack|long table|food table|banner frame|brochure stand|coat rack",
           "two folds|four folds|six folds|eight folds|ten folds|twelve folds|five folds",
           "The fabric for the {key} needs {value}.", "How many folds does the fabric for the {key} need?",
           "Give the required fold count for the {key}.",
           "The sewing group left preparation notes.", "Pins are kept in the small tin."),
    Family("bakery-tray", "first batch|second batch|family batch|morning batch|noon batch|evening batch|small batch",
           "black tray|silver tray|large pan|white plate|flat board|wooden tray|round tray",
           "Bake the {key} using the {value}.", "Which tray or pan is used for the {key}?",
           "Name the cookware assigned to the {key}.",
           "The bakery recorded the equipment separately for each batch.", "Set the oven temperature before starting."),
    Family("hall-decoration", "floor lamp|entry table|banner rail|gift stand|guest counter|reading lamp|curtain rod",
           "paper flowers|red leaves|blue stars|silver bells|foam hearts|gold dots|long ribbons",
           "Decorate the {key} with {value}.", "What goes on the {key} as a decoration?",
           "Name the decoration chosen for the {key}.",
           "The planning team posted its choices for decorating the hall.", "Clear the walkways before people arrive."),
)


DEV = (
    Family("proof-correction", "cover proof|opening page|title proof|back cover|inside flap|appendix proof",
           "River Notes|Quiet Streets|Small Journeys|Rain Map|Night Routes|City Birds",
           'Keep the signed heading "{value}" for the {key}.', "What was the signed heading for the {key}?",
           "Give the corrected heading for the {key}.",
           "The printer was told to trust the signed proof and to discard the sample.", "A sample page says Draft Text in large letters."),
    Family("rehearsal-cue", "flute solo|opening scene|closing scene|dance solo|duet|first verse",
           "hands raised|three knocks|one long whistle|two claps|a short buzz|four taps",
           "The cue '{value}' starts the {key}.", "Which assigned cue starts the {key}?", "Name the signal for the {key}.",
           "These notes came from the rehearsal director.", "A double bell ends the rehearsal itself."),
    Family("stall-method", "fruit table|puzzle table|seed table|tea table|knitwear table|basket table",
           "front payment desk|side payment desk|back booth|tally station|lower platform|central counter",
           "Buyers from the {key} should pay at the {value}.", "Where do I pay after buying something from the {key}?",
           "Name the payment location serving the {key}.",
           "There is a separate place to pay for items from each table.", "The entrance kiosk sells maps and handles no payments."),
    Family("soil-depth", "research plot|pumpkin bed|tomato bed|bean trench|flower plot|vegetable bed",
           "13 centimeters|24 centimeters|36 centimeters|47 centimeters|59 centimeters|62 centimeters",
           "A marker at {value} is the target depth for the {key}.", "What is the target depth for the {key}?",
           "Read the desired depth for the {key}.",
           "The marking guide covers several plots.", "Old markers that say ten centimeters should be taken out."),
    Family("tool-mode", "model bench|cutting bench|wiring bench|sanding bench|fitting bench|shaping bench",
           "slow feed|coarse mode|reverse mode|test mode|fine mode|steady feed",
           "At the {key}, use the setting '{value}'.", "Which setting is in effect at the {key}?",
           "Give the specified working mode for the {key}.",
           "The foreman made a checklist for an inspection.", "Do not use the setting labeled demonstration during the check."),
)


CONFIRM = (
    Family("exhibit-route", "shell exhibit|fossil exhibit|clock exhibit|photo exhibit|model exhibit|fabric exhibit",
           "arched hall|courtyard passage|tower staircase|side hallway|wide corridor|rear walkway",
           "Visitors who want the {key} should take the {value}.", "Which route takes visitors to the {key}?",
           "Name the correct walkway to the {key}.",
           "A museum recorded the alternative routes during renovations.", "The main staircase is closed."),
    Family("thread-color", "left pocket|back pocket|upper pocket|inner pocket|outer pocket|front pocket",
           "ochre|beige|chartreuse|burgundy|ultramarine|umber",
           "Only the {key} has its matching seam labeled {value} on this row.", "What was the matching seam label for the {key}?",
           "Return the seam label assigned to the {key}.",
           "The fabric worksheet labels each pocket seam.", "The lining will be unmarked."),
    Family("hiking-shift", "first aid crew|guide crew|radio crew|resupply crew|repair crew|registration crew",
           "dawn shift|breakfast shift|midday shift|afternoon shift|dusk shift|night shift",
           "The roster puts the {key} on the {value}.", "When will the {key} work according to the roster?",
           "Give the shift for the {key}.",
           "A camp handbook gives the confirmed shifts.", "The old roster shows other times and is invalid."),
    Family("manual-revision", "diagram sheet|wire plan|equipment manual|routing chart|front checklist|circuit guide",
           "revision three|revision five|revision seven|revision eight|revision eleven|revision twelve",
           "Take {value} to get the approved edition of the {key}.", "Which revision of the {key} should I use?",
           "Give the approved revision for the {key}.",
           "The files in this list have all been reviewed.", "Revision one is a rejected test printing."),
    Family("parcel-sleeve", "glass parcel|round parcel|book parcel|fragile parcel|seed parcel|flat parcel",
           "woven sleeve|liner sheet|cushion bag|padded sleeve|dry sack|foil wrapper",
           "Keep the {key} inside the {value}.", "Which wrapping is specified for the {key}?",
           "Name the wrapper or sleeve chosen for the {key}.",
           "A package inspector wrote the approved wrapping instructions.", "No parcel should be left loose."),
)


STYLES = (
    ("paragraph", False), ("lines", False), ("paragraph", True), ("lines", True),
)
DIRECT = (
    "Reply with only the requested value.",
    "Write the value alone.",
    "Return just the value from the records.",
)
MISSING = (
    "Reply with only the value. Write unknown if the records do not supply it.",
    "Give the requested value alone. If it is missing, write unknown.",
)
TRACE = (
    "Copy the supporting record first, then write the answer.",
    "Quote the record that answers the question and give the value.",
    "Show the one record you used, followed by the value.",
)


def canonical(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def contains(phrase, sentence):
    return f" {canonical(phrase)} " in f" {canonical(sentence)} "


def normalize_hash(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def passage(family, facts, noise, style, lead):
    if style == "paragraph":
        records = " ".join(facts[:1] + [noise] + facts[1:])
    else:
        records = "\n".join(facts[:2] + [noise] + facts[2:])
    if lead:
        return f"{family.context}\n{records}"
    return f"{family.context} {records}"


def prompt_text(note, question, instruction, question_first):
    if question_first:
        return f"{question}\n{note}\n{instruction}"
    return f"{note}\n{question} {instruction}"


def row(family, group, keys, values, swap, reverse, query, style_ix, missing_channel, alternate=False):
    assigned = [values[0 ^ swap], values[1 ^ swap], values[2]]
    selected_key = keys[query]
    answerable = query < len(assigned)
    selected_value = assigned[query] if answerable else "unknown"
    order = [0, 2, 1]
    shift = style_ix % 3
    order = order[shift:] + order[:shift]
    if reverse:
        order.reverse()
    by_key = {key: family.record.format(key=key, value=value) for key, value in zip(keys[:3], assigned, strict=True)}
    facts = [by_key[keys[index]] for index in order]
    noise = "Keep this page with the other notes." if alternate else family.distractor
    style, question_first = STYLES[style_ix % len(STYLES)]
    note = passage(family, facts, noise, style, lead=style_ix % 2)
    question = family.question.format(key=selected_key)
    paraphrase = family.paraphrase.format(key=selected_key)
    instruction = MISSING[style_ix % len(MISSING)] if missing_channel else DIRECT[style_ix % len(DIRECT)]
    direct = prompt_text(note, question, instruction, question_first)
    control = prompt_text(note, paraphrase, instruction, question_first)
    if answerable:
        trace = prompt_text(note, paraphrase, TRACE[style_ix % len(TRACE)], question_first)
        evidence = by_key[selected_key]
        trace_answer = f"{evidence}\nAnswer: {selected_value}"
        # Resolve the requested key by enumerating the rendered rows, rather than
        # trusting the value assigned to the generator's current query index.
        matches = [fact for fact in facts if contains(selected_key, fact)]
        candidates = {value for value in assigned if contains(value, matches[0])} if len(matches) == 1 else set()
        if len(matches) != 1 or evidence != matches[0] or candidates != {selected_value}:
            raise ValueError(f"Ambiguous evidence in {group}, query {selected_key!r}: {matches!r}")
    else:
        trace = control
        trace_answer = selected_value
        if contains(selected_key, note):
            raise ValueError(f"Missing entity is visible in {group}")
    return dict(group_id=group, family=family.id, kind="distractor" if alternate else
                "answerable" if answerable else "missing", prompt=direct, answer=selected_value,
                trace_prompt=trace, trace_answer=trace_answer, control_prompt=control,
                query=selected_key, source_order=[keys[index] for index in order], assignment_swap=bool(swap))


def synthetic(split, families, count, seed):
    rng = random.Random(seed)
    groups, previous = [], set()
    for index in range(count):
        family = families[index % len(families)]
        while True:
            keys = rng.sample(family.keys.split("|"), 4)
            values = rng.sample(family.values.split("|"), 3)
            scene = (family.id, tuple(sorted(keys)), tuple(sorted(values)))
            if scene not in previous:
                previous.add(scene)
                break
        group = f"{split}-{index:04d}"
        style_ix = rng.randrange(24)
        missing_channel = split != "train" or index % 3 == 0
        conditions = list(product((0, 1), repeat=3))
        if split == "train":
            extra = rng.randrange(2)
            conditions = [(0, reverse, query) for reverse, query in product((0, 1), repeat=2)]
            conditions.extend((1, extra, query) for query in (0, 1))
            if not missing_channel and index % 2:
                conditions.extend(((0, 0, 2), (0, 1, 2)))
        else:
            extra = rng.randrange(2)
            conditions = [(0, reverse, query) for reverse, query in product((0, 1), repeat=2)]
            conditions.extend((1, extra, query) for query in (0, 1))
        items = [row(family, group, keys, values, swap, order, query, style_ix, missing_channel)
                 for swap, order, query in conditions]
        if missing_channel:
            items.append(row(family, group, keys, values, 0, 0, 3, style_ix, missing_channel))
        if split != "train":
            items.append(row(family, group, keys, values, 0, 0, 0, style_ix, missing_channel, alternate=True))
        groups.append(items)
    return groups


def independent():
    fixture = Path(__file__).with_name("independent_confirmation.json")
    raw = fixture.read_bytes()
    if sha256(raw).hexdigest() != INDEPENDENT_SHA256:
        raise ValueError("Independent fixture identity mismatch")
    source = json.loads(raw)
    groups = []
    for item in source["fixtures"]:
        cells = [("answerable", s, q, o, "distractor") for s, q, o in product((0, 1), repeat=3)]
        cells.append(("missing", 0, 2, 0, "distractor"))
        if "changed_distractor" in item:
            cells.extend(("distractor", 0, q, 0, "changed_distractor") for q in (0, 1))
        rows = []
        for kind, swap, query, order, noise in cells:
            facts = [template.format(value=item["values"][index ^ swap])
                     for index, template in enumerate(item["records"])]
            if order:
                facts.reverse()
            direct = " ".join([item["intro"], facts[0], item[noise], facts[1],
                               "\n" + item["questions"][query], source["instruction"]])
            answer = item["values"][query ^ swap] if query != 2 else "unknown"
            rows.append(dict(group_id=item["id"], family=item["id"], kind=kind, prompt=direct,
                             answer=answer, trace_prompt=None, trace_answer=None, control_prompt=None,
                             criterion=item["criterion"], query=query, assignment_swap=bool(swap),
                             source_order=[order, order ^ 1]))
        groups.append(rows)
    return groups


def tokens(tokenizer, question, answer):
    text = format_prompt(question, "qa")
    prompt = tokenizer.encode(text).ids
    joint = tokenizer.encode(text + " " + answer).ids
    if joint[:len(prompt)] != prompt or len(joint) == len(prompt) or 0 in joint or 1 in joint:
        raise ValueError(f"Invalid token or BPE target boundary in {question!r}, answer {answer!r}")
    return len(prompt), len(joint) - len(prompt)


def counts(values):
    ordered = sorted(values)
    return {"min": ordered[0], "median": ordered[len(ordered) // 2],
            "p95": ordered[(len(ordered) - 1) * 95 // 100], "max": ordered[-1], "total": sum(ordered)}


def audit(tokenizer, splits):
    summaries = {}
    seen = {}
    for name, groups in splits.items():
        rows = [item for group in groups for item in group]
        direct_hashes = {canonical(item["prompt"]) for item in rows}
        if len(direct_hashes) != len(rows):
            raise ValueError(f"Duplicate direct prompt in {name}")
        source = Counter(item["family"] for item in rows)
        kinds = Counter(item["kind"] for item in rows)
        distinct = Counter(item["answer"].casefold() for item in rows)
        positions = Counter(item["source_order"].index(item["query"])
                            for item in rows if item["kind"] == "answerable")
        prompts, answers, control_lengths, trace_lengths = [], [], [], []
        for item in rows:
            sizes = tokens(tokenizer, item["prompt"], item["answer"])
            prompts.append(sizes[0])
            answers.append(sizes[1])
            variants = [item["prompt"]]
            if name == "train":
                variants.extend((item["control_prompt"], item["trace_prompt"]))
                control_lengths.append(tokens(tokenizer, item["control_prompt"], item["answer"])[1])
                trace_lengths.append(tokens(tokenizer, item["trace_prompt"], item["trace_answer"])[1])
            for variant in set(variants):
                key = canonical(variant)
                old = seen.setdefault(key, (name, item["answer"]))
                if old != (name, item["answer"]):
                    raise ValueError(f"Target conflict or normalized split collision involving {name}, {item['group_id']}")
        summaries[name] = dict(groups=len(groups), rows=len(rows), families=source,
                               kind_counts=kinds, distinct_answers=len(distinct), answer_frequency=distinct,
                               source_position_counts={str(k): v for k, v in positions.items()},
                               prompt_tokens=counts(prompts), answer_tokens=counts(answers), sha256=normalize_hash(groups))
        if control_lengths:
            summaries[name]["control_aux_target_tokens"] = counts(control_lengths)
            summaries[name]["trace_aux_target_tokens"] = counts(trace_lengths)
    for key in ("dev", "confirm", "independent"):
        overlap = set(summaries["train"]["families"]) & set(summaries[key]["families"])
        if overlap:
            raise ValueError(f"Family overlap with {key}: {overlap}")
    return dict(
        schema="lifelm-s3-fictional-records-v1",
        provenance="Original fictional records and mechanically verified labels. Independent fixtures authored by the Phase B adversarial reviewer.",
        privacy="No real person, institution, user transcript, private source text, or service credential was intentionally included.",
        license="Project-authored synthetic material. Uses no third-party corpus rows.",
        independence="Named relation families are split. Independent cases preserve the exact Phase B fixture prompts. Repeated language within a relation remains.",
        independent_fixture_sha256=INDEPENDENT_SHA256,
        unknown_note="During training only one third of grouped source assignments mention unknown as an allowed answer. One prompt per such group is unanswerable. The same instruction is present on their answerable counterparts.",
        target_note="Units and multiword spans are preserved. Selected-record traces copy exactly one evidence sentence before the verified value.",
        split_summaries=summaries,
    )


def prepare(tokenizer):
    splits = dict(train=synthetic("train", TRAIN, 972, 301213),
                  dev=synthetic("dev", DEV, 20, 193115),
                  confirm=synthetic("confirm", CONFIRM, 20, 908741),
                  independent=independent())
    return dict(splits, audit=audit(tokenizer, splits))
