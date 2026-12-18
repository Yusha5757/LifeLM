"""Separate evidence for more exposure from evidence for adoption."""


def bridge_gain(candidate, parent, groups, items):
    a, b = candidate["summary"], parent["summary"]
    return (a["complete"] >= b["complete"] + groups
            and a["usable_proxy"] >= b["usable_proxy"] + items
            and all(a["by_kind"].get(kind, {}).get("usable_proxy", 0) >= metrics["usable_proxy"]
                    for kind, metrics in b["by_kind"].items()))


def mixed_order(bridge, lookup):
    b, p = bridge["summary"], lookup["summary"]
    return (b["complete"], b["usable_proxy"], b["decision"],
            p["complete"], p["exact"], -p["known_false_unknown"])


def lookup_safe(candidate, parent, excess):
    a, b = candidate["summary"], parent["summary"]
    return (a["complete"] >= b["complete"]
            and a["exact"] >= max(0, b["exact"] - 4)
            and a["known_false_unknown"] <= b["known_false_unknown"] + excess
            and a["missing_exact"] >= max(0, b["missing_exact"] - 2))


def merits_one_more_boundary(bridge, lookup, base_bridge, base_lookup, cfg):
    a, b = bridge["summary"], base_bridge["summary"]
    l, p = lookup["summary"], base_lookup["summary"]
    genuine_precursor = (bridge_gain(bridge, base_bridge, 0, cfg["bridge_rescue_item_gain"])
                         and a["decision"] >= b["decision"] + 4)
    lookup_transfer = l["complete"] >= p["complete"] + cfg["dev_complete_gain"]
    return (genuine_precursor or lookup_transfer) and lookup_safe(lookup, base_lookup, cfg["max_extra_false_unknown"])


def extend_eligible(bridge, lookup, base_bridge, base_lookup, cfg):
    return (bridge_gain(bridge, base_bridge, cfg["bridge_group_gain"], cfg["bridge_item_gain"])
            and lookup_safe(lookup, base_lookup, cfg["max_extra_false_unknown"]))


def make_composites(lookup, bridge):
    if not lookup or not bridge:
        raise ValueError("Both training sources are required")
    return [group + bridge[index % len(bridge)] for index, group in enumerate(lookup)]
