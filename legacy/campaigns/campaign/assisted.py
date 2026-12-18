"""Matched factorial tool-assisted generation and real application session probes."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
import tempfile
import time

from lifelm_v02_week_3.inference.calculator import calculate
from lifelm_v02_week_3.inference.lookup import DocumentIndex, EvidenceStatus, LookupConfig, lookup

from .metrics import objective, score


@contextmanager
def collection(documents, config=None):
    config = config or LookupConfig()
    with tempfile.TemporaryDirectory(prefix="lifelm-expansion-sources-") as directory:
        root = Path(directory)
        allowlist = {}
        for name, text in documents.items():
            content = text.encode()
            (root/name).write_bytes(content)
            allowlist[name] = {"sha256":hashlib.sha256(content).hexdigest(),"id":name,"title":name,"topic":"synthetic"}
        index = DocumentIndex(config,root,allowlist)
        index.add_documents([Path(n) for n in documents])
        yield index


def items(count):
    for i in range(count):
        entity = f"unit R{i:04d}"
        value, rate = 17+i*3, 2+i%3
        fixture = "supported" if i%5<3 else "missing" if i%5==3 else "conflicting"
        text = (f"The count for {entity} is {value}." if fixture != "missing"
                else f"The enclosure of {entity} is grey.")
        docs = {"register.txt":text,"distractor.txt":f"The count for unit W{i:04d} is {value+9}."}
        if fixture == "conflicting":
            docs["audit.txt"] = f"The count for {entity} is {value+2}."
        instruction = f"Multiply the documented count for {entity} by {rate}. Reply with a number only, or unknown if evidence is missing or conflicting."
        prompt = (text+" " if fixture=="supported" and i%2==0 else "") + instruction
        yield {"id":f"assisted-{i}","prompt":prompt,"answer":str(value*rate) if fixture=="supported" else "unknown",
               "kind":"numeric" if fixture=="supported" else "exact","task":"assisted",
               "query":f"What is the count for {entity}?","documents":docs,"fixture":fixture,"rate":rate}


def augment(item, arm):
    calculator = arm in {"calculator", "both"}
    retrieve = arm in {"retrieval", "both"}
    messages, events = [], []
    value = None
    if retrieve:
        started = time.perf_counter()
        with collection(item["documents"]) as index:
            found = lookup(item["query"], index=index)
        events.append({"provenance":"deterministic_retrieval","latency_seconds":time.perf_counter()-started,
                       "status":found.status.value,"receipt":found.to_dict()})
        if found.status == EvidenceStatus.SUPPORTED:
            messages.append("Verified source: "+found.answer)
            match = re.fullmatch(r"The count for unit R[0-9]+ is ([0-9]+)\.",found.answer.strip())
            if match:
                value = match[1]
        else:
            messages.append("No verified single value was found.")
    if calculator:
        started = time.perf_counter()
        if value is None and not retrieve:
            visible = re.match(r"The count for unit R[0-9]+ is ([0-9]+)\.",item["prompt"])
            value = visible[1] if visible else None
        if value is None:
            events.append({"provenance":"deterministic_calculator","status":"no_operand",
                           "latency_seconds":time.perf_counter()-started})
        else:
            calc = calculate(f"{value}*{item['rate']}").to_dict()
            messages.append("Calculator output: "+calc.get("value","unavailable"))
            events.append({"provenance":"deterministic_calculator","status":"computed" if "value" in calc else "error",
                           "receipt":calc,"latency_seconds":time.perf_counter()-started})
    return item["prompt"] + ("\n"+"\n".join(messages) if messages else ""), events


def four_arms(model, tokenizer, job, gate_mode, deadline):
    from .worker import generated
    from .search import BASELINE
    results, workload, batches = [], {}, []
    for arm in ("native","calculator","retrieval","both"):
        pending, provenance = [], {}
        for item in job["items"]:
            rendered, evidence = augment(item,arm)
            pending.append(item | {"prompt":rendered})
            provenance[item["id"]] = (item,evidence)
        run = job | {"items":pending,"settings":BASELINE | {"max_new_tokens":job["output_limit"],"prompt_mode":"qa","repetition_guard":True}}
        rows, meta = generated(model,tokenizer,run,gate_mode,deadline)
        batches.extend(meta["batches"])
        for k,v in meta["workload"].items():
            workload[k] = workload.get(k,0)+v
        for row in rows:
            item,evidence = provenance[row["item_id"]]
            text = row.get("text","")
            is_abstaining = objective(text,"unknown","exact")
            exact = row.get("score",{}).get("objective_correct")
            false_support = item["fixture"] != "supported" and not is_abstaining and bool(re.fullmatch(r"\s*[+-]?[0-9]+\s*",text))
            correct = bool(exact)
            deterministic = [event["receipt"]["value"] for event in evidence if event["status"]=="computed"]
            row.update(arm=arm, original_prompt=item["prompt"], reference=item["answer"], fixture=item["fixture"],
                       tool_provenance=evidence, false_support=false_support, abstention=is_abstaining,
                       completeness=correct, relevance_proxy=correct or is_abstaining or bool(re.fullmatch(r"\s*[+-]?[0-9]+\s*",text)),
                       tool_seconds=sum(event["latency_seconds"] for event in evidence),
                       deterministic_calculator_exact=(deterministic[0] == item["answer"]) if deterministic else None)
            results.append(row)
    return results, {"workload":workload,"batches":batches}


def contextual():
    from lifelm_v02_week_3.inference.app import LifeLMApplication

    docs = {"main.txt":"The count for Helia is 18. The count for Korin is 5.",
            "conflict_a.txt":"The count for Luma is 12.",
            "conflict_b.txt":"The count for Luma is 14."}
    class Application(LifeLMApplication):
        @staticmethod
        def _build_index(config):
            return index

    with collection(docs) as index:
        a = Application({"tools_only_mode":True,"include_calculator_results":True,"include_retrieved_evidence":True})
        b = Application({"tools_only_mode":True})
        cases = [
            (a,"exact_calculation","/calc 18/5","calculator","18/5"),
            (a,"follow_up","Now divide that by 3","calculator","6/5"),
            (b,"session_isolation","Now divide that by 3","error","MISSING_TOOL_REFERENCE"),
            (a,"failed_calculation","/calc 1/0","calculator",None),
            (a,"last_successful_value","Divide that by 2","calculator","3/5"),
            (a,"ambiguous_reference","What about that?","error","NATIVE_DISABLED"),
            (a,"first_retrieval","/lookup What is the count for Helia?","lookup","supported"),
            (a,"explicit_follow_up","/lookup What is the count for Korin?","lookup","supported"),
            (a,"anaphoric_retrieval","/lookup What is its count?","lookup","abstain"),
            (a,"conflicting_retrieval","/lookup What is the count for Luma?","lookup","conflicting"),
            (b,"missing_evidence","/lookup What is the count for Unlisted?","lookup","abstain"),
            (a,"reset","/reset","command",None),
            (a,"after_reset","Divide that by 2","error","MISSING_TOOL_REFERENCE"),
        ]
        rows = []
        for app,label,query,route,expected in cases:
            started = time.perf_counter()
            result = app.process_input(query)
            actual_route = result.get("route")
            payload = result.get("result",{})
            value = (result.get("error_code") if route=="error" else payload.get("status") if route=="lookup"
                     else payload.get("value"))
            matched = value == expected or (expected=="abstain" and value in {"related","insufficient","no_sources"})
            rows.append({"scenario":label,"session":"A" if app is a else "B","query":query,"result":result,
                         "expected_route":route,"expected":expected,"actual":value,"correct":matched and actual_route==route,
                         "latency_seconds":time.perf_counter()-started})
        return rows
