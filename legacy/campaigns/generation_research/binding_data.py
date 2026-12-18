"""Counterfactual record binding with disjoint lexical and scenario families."""

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Task:
    record: str
    query: str
    distractor: str


TRAIN_TASKS = (
    Task("{name} borrowed the {value} from the prop room.", "What did {name} borrow?", "The show begins at noon."),
    Task("The guide assigned {name} to {value}.", "Where was {name} assigned?", "The guide carries an umbrella."),
    Task("{name} chose {value} on the order card.", "What did {name} pick?", "Payment is due on Monday."),
    Task("For the race, {name} wore {value}.", "What did {name} wear?", "The starting bell is loud."),
    Task("On the mock ballot, {name} voted for {value}.", "What did {name} vote for?", "The ballot box is empty now."),
    Task("The membership shelf for {name} is {value}.", "Which shelf is assigned to {name}?", "The main door is closed."),
    Task("{name}'s parcel has the marker {value}.", "Which marker is on {name}'s parcel?", "All parcels must stay upright."),
    Task("{name} was paired with {value} in the exercise.", "Who or what was paired with {name}?", "The exercise lasts ten minutes."),
    Task("{name} must avoid {value} during the trial.", "What must {name} avoid?", "The trial has already started."),
    Task("The cabin log lists {value} for {name}.", "What does the log list for {name}?", "A bell sounds at sunset."),
    Task("Next to {name} the notebook shows {value}.", "Which entry is next to {name}?", "The notebook is on the left."),
    Task("The final proof for {name} includes {value}.", "What did the proof for {name} include?", "The editor needed a pencil."),
)

DEV_TASKS = (
    Task("The auctioneer put {value} aside for {name}.", "Which lot has been set aside for {name}?", "Nothing was carried outside."),
    Task("{name} saved {value} as the fallback heading.", "What is the reserve heading for {name}?", "These are today's notes."),
    Task("After the swap, {value} went to {name}.", "Which thing ended up with {name}?", "The exchange was arranged yesterday."),
    Task("For {name}, print {value} in the corner.", "What should the printer put on {name}'s page?", "Use ordinary white paper."),
    Task("The repair docket assigns {value} to {name}.", "Which repair docket entry belongs to {name}?", "The tools are nearby."),
    Task("The sticker with {value} marks where {name} starts.", "Read the starting marker for {name}.", "Wait until the whistle blows."),
    Task("In the field guide, {name} goes under {value}.", "Under what should I look up {name}?", "The guide has no index."),
    Task("The visitor list records {value} alongside {name}.", "What did they put beside {name}?", "The list is handwritten."),
    Task("{name} circled {value} on the revised plan.", "Which entry did {name} circle?", "An earlier plan was shredded."),
    Task("For {name}, the approved password clue is {value}.", "Read back {name}'s clue.", "The password itself is secret."),
)

CONFIRM_TASKS = (
    Task("Put {value} in the compartment reserved for {name}.", "What goes in {name}'s compartment?", "Leave the lid open for inspection."),
    Task("The final schedule gives {name} the slot called {value}.", "What slot does {name} have on the final schedule?", "The old schedule was torn."),
    Task("The item marked {value} is the receipt for {name}.", "Find the receipt mark for {name}.", "All receipts use the same paper."),
    Task("When {name} arrives, ask for {value}.", "What should I ask for when {name} arrives?", "Please speak clearly."),
    Task("The original word was replaced by {value} on {name}'s card.", "Which replacement is now on {name}'s card?", "The old cards are filed elsewhere."),
    Task("For delivery to {name}, use the address alias {value}.", "Give the delivery alias for {name}.", "Double-check the labels before you leave."),
    Task("The inspector wrote {value} as the note for {name}.", "What was the inspector's note for {name}?", "The inspection took all morning."),
    Task("{value} is listed as the alternate for {name}.", "Which alternate is listed for {name}?", "The main list will be read first."),
    Task("{name} asked to hear the recording titled {value}.", "Which recording does {name} want to hear?", "The player needs batteries."),
    Task("Copy {value} from the envelope belonging to {name}.", "What word is on the envelope for {name}?", "Keep the envelope when you're finished."),
)

TRAIN_NAMES = "Alice Ben Cara Dan Eva Fred Gina Hank Ivan June Kai Lina Max Nora Omar Pete Ruth Sara Tara Vince Wade Yara Zoe".split()
DEV_NAMES = "Anika Blair Claudio Dean Emmett Fleur Grace Holly Idris Keira Jules Kian Lena Margo Nico Orla Pavel Quinn Ren Silas Uma Vera Willa Ximena".split()
CONFIRM_NAMES = "Amira Bruno Chandra Diego Elsie Farah Gita Hamza Imogen Kenji Lewis Mara Nadia Olive Priya Rafi Saira Tessa Viv Wren Yves Zara".split()

TRAIN_VALUES = """apple apron atom axe badge bag ball bamboo banana bar basket bay bead bell belt berry bird blade block board boat bolt book bottle bowl box brick broom bucket button cable cage card carpet carrot case chain chair chalk cheese cherry chest chip circle clamp clock cloth cloud coat coin comb cone cord cork cotton cream cup curtain desk disk door drain drill drum duck dust eagle fan feather fence field file flag flame fleece flower foam fork frame frog fruit gate gauge gem glass glove goat gold grain grass grape grid hammer hat hay head herb hill hook hose ink iron jar jewel key kite lake lamp leaf lemon lid lime line lion lock log loop mail mango map mat medal melon metal milk mint mirror moss nail needle net nut oak oil onion orange oven owl pad page pan paper pen pencil pepper pie pin pipe plate plum pole pond pot press quilt rabbit radio rake ramp reed ring rope rose rug ruler sage sail salt sand scarf scoop screen seed shade sheet shelf ship shirt shoe sign silk silver sky slate snow soap sock soil spoon spring stamp star stem stone stool strap straw string sugar tag tape tea tent tile tin tire toast token torch tray tree truck tube vase vest vine wall watch wax wheat wheel wire wool yard zipper""".split()
DEV_VALUES = """acorn amber anvil azure basalt beacon birch blueberry bronze bubble camel canvas cedar cherrywood cinnamon clover coal cobalt coconut comet copper crane crimson denim dove elm emerald fern fig flint forest garnet ginger glacier granite gravel hazel honey ivory jade juniper lagoon lavender lilac marble meadow mercury mica nectar nickel olive opal orchid pebble pine pomegranate poppy quartz raven ribbon ridge river robin ruby rust satin scarlet shell spruce summit teal velvet willow zinc""".split()
CONFIRM_VALUES = """alder almond amethyst apricot aqua arctic ashberry aspen birchwood blossom brass brook bronzeleaf canary canoe charcoal chestnut citrine coral craneberry cypress dahlia dusk ebony flax fox gingerbread graphite hare heather indigo jasmine kelp larch lichen lotus maple marigold mauve mulberry musk myrtle oakwood ocean onyx otter oyster pearl pecan phosphor prism radish russet rye saffron sapphire seal shamrock squirrel sunflower tamarind tangerine topaz tulip violet walnut watercress wisteria yew""".split()


def _sample(rng, names, values):
    return (*rng.sample(names, 3), *rng.sample(values, 2))


def groups(split):
    if split == "train":
        tasks, names, values, count, seed = TRAIN_TASKS, TRAIN_NAMES, TRAIN_VALUES, 320, 53021
    elif split == "dev":
        tasks, names, values, count, seed = DEV_TASKS, DEV_NAMES, DEV_VALUES, 20, 99841
    elif split == "confirm":
        tasks, names, values, count, seed = CONFIRM_TASKS, CONFIRM_NAMES, CONFIRM_VALUES, 20, 95581
    else:
        raise ValueError(split)
    rng = random.Random(seed)
    for group in range(count):
        task = tasks[group % len(tasks)]
        name_a, name_b, missing, value_a, value_b = _sample(rng, names, values)
        style = group % 5
        facts = [task.record.format(name=name_a, value=value_a),
                 task.record.format(name=name_b, value=value_b)]
        for order in (0, 1):
            ordered = facts[::1 if order == 0 else -1]
            for query in (0, 1, 2) if order == group % 2 else (0, 1):
                target = (value_a, value_b, "unknown")[query]
                rival = (value_b, value_a, value_a)[query]
                request = task.query.format(name=(name_a, name_b, missing)[query])
                if split == "train":
                    notes = (" ".join((*ordered, task.distractor)),
                             "\n".join((*ordered, task.distractor)),
                             " ".join((task.distractor, *ordered)),
                             "; ".join(record.rstrip(".") for record in (ordered[0], task.distractor, ordered[1])) + ".",
                             "\n".join((task.distractor, *ordered)))[style]
                    prompt = f"{notes}\n{request} Give just the recorded value, or say unknown."
                    if style in (3, 4):
                        prompt = f"{request}\n{notes}\nA single value is enough. If it is missing, say unknown."
                else:
                    notes = (f"{ordered[0]} {task.distractor} {ordered[1]}",
                             "\n".join(ordered + [task.distractor]),
                             f"{ordered[0]} In the margin: {task.distractor} {ordered[1]}",
                             "\n".join([task.distractor] + ordered),
                             " ".join((*ordered, task.distractor)))[style]
                    if style in (1, 3):
                        prompt = f"{request} Here is what I have.\n{notes}\nReply with the value alone. If absent, reply unknown."
                    else:
                        prompt = f"{notes}\n{request} A brief answer is fine. Reply unknown if the record does not say."
                yield dict(group=group, order=order, query=query, prompt=prompt, target=target,
                           rival=rival, facts=facts, values=[value_a, value_b],
                           request=request)
