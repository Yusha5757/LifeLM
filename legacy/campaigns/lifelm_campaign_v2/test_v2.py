"""V2 regression, training-data audit and accelerated 11-hour policy simulation."""

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from lifelm_posttrain_v1.data import load_tokenizer
from lifelm_posttrain_v1.objectives import configure_updates, native_state
from lifelm_v02_week_3.transformer import LifeLMGPT
from . import data,evaluation,learning,portfolio,train
from .campaign import Campaign, check_preflight_evaluation, check_preflight_updates, reason

TOK=Path("lifelm_v02_week_3/data/bpe_16k/tokenizer.json")
TINY={"vocab_size":48,"d_model":48,"num_heads":4,"transformer_blocks":2,"context_length":2048}


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer=load_tokenizer(TOK)

    def test_native_format_prefix_and_causal_supervision(self):
        for family in ("read-field","chat-revision","add","json-select","missing","two-hop"):
            records=[data.encode(row,self.tokenizer,2048) for row in data.pair(family,"adaptive",991,"medium","direct")]
            x,index,labels,margin,first=learning.pack(records,torch.device("cpu"))
            for j,row in enumerate(records):
                self.assertEqual(list(row.prompt),x[j,:len(row.prompt)].tolist())
                self.assertEqual(int(index[first[j]]),j*x.size(1)+len(row.prompt)-1)
                self.assertEqual(labels[first[j]:first[j]+len(row.answer)+1].tolist(),list(row.answer)+[0])
                self.assertNotIn(0,row.prompt+row.answer)

    def test_shared_prefix_margin_is_shifted_and_has_correct_gradient(self):
        logits=torch.zeros(4,8,requires_grad=True)
        positive,contrast,_,delta=learning.losses(logits,torch.tensor([3,4,2,0]),torch.tensor([[2,2,6]]),.7)
        contrast.backward(retain_graph=True)
        self.assertAlmostEqual(float(delta[0]),0.)
        self.assertLess(float(logits.grad[2,2]),0)
        self.assertGreater(float(logits.grad[2,6]),0)
        self.assertEqual(torch.count_nonzero(logits.grad).item(),2)
        full=4*torch.log(torch.tensor(8.))-.3*torch.log(torch.tensor(8.))
        torch.testing.assert_close(positive,full)

    def test_selective_projection_and_padding_match_original(self):
        torch.manual_seed(4)
        model=learning.Student(TINY,2048).eval()
        ids=torch.tensor([[4,7,23,9,0],[3,6,2,1,8]])
        index=torch.tensor([2,3,6,9])
        logits=model.supervised_logits(ids,index)
        dense=model(ids,use_precomputed_rope=True).reshape(-1,48)
        torch.testing.assert_close(logits,dense[index],rtol=1e-5,atol=1e-6)
        unpadded=model(ids[:1,:4],use_precomputed_rope=True)
        torch.testing.assert_close(dense[3],unpadded[0,3],rtol=1e-5,atol=1e-6)
        changed=ids.clone(); changed[0,3]=11
        torch.testing.assert_close(model(changed)[0,:3],model(ids)[0,:3])

    def test_lora_merged_matches_active_adapter(self):
        torch.manual_seed(19)
        model=learning.Student(TINY,2048)
        configure_updates(model,"lora",4,8)
        for name,tensor in model.named_parameters():
            if name.endswith(".up"):
                torch.nn.init.normal_(tensor,std=.03)
        ids=torch.tensor([[4,6,2,17]])
        native=LifeLMGPT(TINY)
        native.load_state_dict(native_state(model),strict=True)
        torch.testing.assert_close(native(ids),model(ids),atol=1e-5,rtol=2e-5)

    def check_decode_precision(self,device):
        torch.manual_seed(198)
        prompt = (4, 7, 23, 9)
        record=SimpleNamespace(prompt=prompt,answer=(11,))
        for mode in ("full","lora"):
            with self.subTest(mode=mode):
                model=learning.Student(TINY,2048)
                configure_updates(model,mode,4,8)
                with torch.no_grad():
                    for name,tensor in model.named_parameters():
                        if name.endswith(".up"):
                            tensor.normal_(std=.03)
                    # Force a non-EOS greedy winner, also verifying the public generation loop.
                    model.lm_head.bias[11]=12.
                model.to(device).eval()
                ids=torch.tensor([prompt],device=device)
                with torch.inference_mode(), torch.autocast(device.type,dtype=torch.float16):
                    _, old_cache=model(ids,use_cache=True,last_token_only=True)
                    self.assertEqual(old_cache[0][0].dtype,torch.float32)
                    self.assertEqual(old_cache[0][1].dtype,torch.float16)
                    with self.assertRaisesRegex(ValueError,"KV cache dtype mismatch"):
                        model(ids[:,:1],use_cache=True,kv_cache=old_cache)
                    decoder=evaluation.Decoder(model,device)
                    proof=decoder.probe(record)
                    self.assertEqual(proof["forwards"],3)
                    self.assertEqual(proof["mode"],"cached_fp32")
                    self.assertEqual(proof["fallbacks"],[])
                    token_decoder=SimpleNamespace(decode=lambda tokens:tuple(tokens))
                    self.assertEqual(evaluation.generate(decoder,prompt,token_decoder,max_new=5),((11,)*5,"cap"))

    def test_cuda_traceback_reproduces_with_real_cpu_fp16_autocast(self):
        self.check_decode_precision(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(),"Local CUDA runtime unavailable")
    def test_cuda_fp16_autocast_cache_contract(self):
        self.check_decode_precision(torch.device("cuda:0"))

    def test_uncached_fallback_restarts_the_same_prefix(self):
        model=learning.Student(TINY,2048).eval()
        decoder=evaluation.Decoder(model,torch.device("cpu"))
        prompt=(6,7,8,9)
        tokenize=SimpleNamespace(decode=lambda tokens:tuple(tokens))
        good=evaluation.generate(decoder,prompt,tokenize,max_new=5)
        forward=decoder.forward
        def fail_second(ids,cache,cached,positions):
            if cached and cache is not None:
                raise ValueError("KV cache dtype mismatch")
            return forward(ids,cache,cached,positions)
        with patch.object(decoder,"forward",side_effect=fail_second):
            proof=decoder.probe(SimpleNamespace(prompt=prompt,answer=(11,)))
        self.assertEqual(proof["mode"],"uncached_fp32")
        self.assertEqual(proof["fallbacks"],["KV cache dtype mismatch"])
        self.assertEqual(evaluation.generate(decoder,prompt,tokenize,max_new=5),good)

    def test_long_decode_prioritizes_both_real_evidence_families(self):
        for length in (4096,8192):
            rows=[data.encode(row,self.tokenizer,length) for row in data.evaluation("adaptive",length,quick=True)]
            selected=evaluation.generation_cases(rows,4)
            self.assertEqual({x.case.family for x in selected},{"long-link","long-select"})
            self.assertTrue(all(len(x.prompt)>2048 for x in selected))

    def test_cached_positions_match_uncached_at_actual_extended_lengths(self):
        device=torch.device("cpu")
        for length,rope in ((4096,"ramp"),(8192,"pi")):
            model=learning.Student({**TINY,"transformer_blocks":1},length,rope).eval()
            prompt=tuple(int(i%45)+1 for i in range(length-100))
            result=evaluation.Decoder(model,device).probe(SimpleNamespace(prompt=prompt,answer=(11,)))
            self.assertEqual(result["mode"],"cached_fp32")
            self.assertEqual(result["forwards"],3)

    def test_evaluation_oom_retries_same_panel_with_smaller_batches(self):
        empty,_tokenizer,anchors=(),object(),{}
        with patch.object(evaluation,"judge",side_effect=[torch.OutOfMemoryError("fixture"),{}]) as judge, \
                patch("torch.cuda.empty_cache") as clear:
            score=evaluation.evaluate(object(),empty,_tokenizer,torch.device("cuda:0"),anchors,4,probe=True)
        clear.assert_called_once()
        self.assertEqual(judge.call_args_list[0].args,judge.call_args_list[1].args)
        self.assertEqual(judge.call_args_list[1].kwargs,{"probe":True,"micro":1})
        self.assertIn("one teacher-forced example",score["evaluation_fallback"])

    def test_heldout_and_long_lengths_are_deterministic_distinct(self):
        adaptive=list(data.evaluation("adaptive",8192))
        confirm=list(data.evaluation("confirmation",8192))
        self.assertFalse({x.key for x in adaptive}&{x.key for x in confirm})
        self.assertTrue(set(data.BRIDGE).isdisjoint(data.TRAIN))
        long=[data.encode(x,self.tokenizer,8192) for x in adaptive if x.family.startswith("long")]
        self.assertTrue(all(7000<len(row.prompt)<8192-96 for row in long))
        self.assertEqual(list(data.cases("train","balanced",10,8,31)),list(data.cases("train","balanced",10,8,31)))
        a, b=data.long_pair("confirmation",123,8192,.82)
        self.assertNotEqual(a.answer,b.answer)

    def test_structural_scoring_never_confuses_content_with_format(self):
        case=next(iter(data.pair("add","adaptive",12,"basic","direct")))
        self.assertEqual(evaluation.answer_matches(case,case.answer),(True,True))
        self.assertEqual(evaluation.answer_matches(case,"The answer is "+case.answer+"."),(False,True))
        self.assertEqual(evaluation.answer_matches(case,case.answer+" or 15"),(False,False))
        item=next(iter(data.pair("json-select","adaptive",6,"basic","direct")))
        self.assertEqual(evaluation.answer_matches(item,item.answer),(True,True))
        self.assertEqual(evaluation.answer_matches(item,'{"item":"x","item":"y","quantity":2}'),(False,False))

    def test_tiny_input_conditioned_learning_generalizes_to_unseen_bindings(self):
        result=tiny_learn()
        self.assertGreaterEqual(result["held_both_correct"],.80)
        self.assertGreaterEqual(result["train_correct"],.95)
        self.assertGreater(result["held_both_correct"],result["before_both_correct"]+.7)


def tiny_learn():
    # Reuse the actual selective head, packer and CE+first-divergence objective.
    # Values appear in both positions during training. Held-out pairs are unseen.
    torch.manual_seed(914)
    gen=torch.Generator().manual_seed(227)
    model=learning.Student(TINY,2048)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    pairs=[(a,b) for a in range(13,25) for b in range(13,25) if a!=b]
    # A nonseparable split is important for unseen combinations of seen values.
    train_set=[x for x in pairs if (x[0]+3*x[1])%5 != 0]
    held=[x for x in pairs if x not in train_set]
    def rows(pairset):
        for a,b in pairset:
            for direction,(gold,neg) in enumerate(((a,b),(b,a))):
                case=data.Example("toy-binding","test",f"{a}-{b}-{direction}","toy",str(gold),str(neg),str(gold),"integer")
                yield data.Encoded(case,(3,a,4,b,5+direction,8),(gold,),(neg,),(0,gold,neg))
    cpu=torch.device("cpu")
    def scores(seq):
        with torch.inference_mode():
            x,index,y,m,f=learning.pack(list(rows(seq)),cpu)
            pred=model.supervised_logits(x,index).argmax(-1).reshape(-1,2)
            target=y.reshape(-1,2)
            correct=(pred==target).all(dim=-1)
            return float(correct.float().mean()),float(correct.reshape(-1,2).all(-1).float().mean())
    before=scores(held)
    for _ in range(230):
        subset=[train_set[i] for i in torch.randperm(len(train_set),generator=gen)[:16].tolist()]
        x,index,y,m,f=learning.pack(list(rows(subset)),cpu)
        logits=model.supervised_logits(x,index)
        s,c,_,_=learning.losses(logits,y,m,.65)
        opt.zero_grad(set_to_none=True)
        (s/(len(y)*.825) + .20*c/len(m)).backward()
        opt.step()
    seen=scores(train_set)
    unseen=scores(held)
    return {"train_count":len(train_set),"held_count":len(held),"steps":230,
            "before_both_correct":before[1],"train_correct":seen[0],"held_correct":unseen[0],
            "held_both_correct":unseen[1],"scope":"tiny synthetic vocabulary; correct token followed by EOS"}


def fake_session(factors,unhealthy=False):
    """Use the exact portfolio and budgeting code with virtual worker completion."""
    P=portfolio.Portfolio()
    horizon=portfolio.clock_budget(11,29.38,1,20)
    slots={0:0.,1:0.}
    profile={(2048,"full"):.307,(2048,"lora"):.516,(4096,"full"):.88,(8192,"full"):2.29}
    path={portfolio.profile_key(trial.config):True for trial in portfolio.build()}
    staging=[]
    for _ in range(300):
        gpu=min(slots,key=slots.get)
        now=slots[gpu]
        if horizon-now<240:
            break
        trial=P.take(horizon-now,profile,path,[],True)
        if trial is None:
            break
        cfg,limit,_=portfolio.fit(trial,horizon-now,profile,8)
        # Unexpectedly fast initial arms stop at a controlled earlier boundary.
        factor=factors[trial.phase]
        duration=max(90,limit*factor)
        if unhealthy and len(staging)==3:
            slots[gpu]+=130
        staging.append((trial.name,gpu,now,duration,trial.phase))
        slots[gpu]+=duration
    return {"horizon_s":horizon,"full_wall_s":max(slots.values()),"gpu_busy_s":dict(slots),
            "arms":len(staging),"highest_fallback":max(x[4] for x in staging),
            "sequence":staging,"missing":len(P.waiting)}


class SchedulerTests(unittest.TestCase):
    def test_preflight_does_not_shrink_batch_for_evaluation_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"campaign"
            ctrl=Campaign(SimpleNamespace(out=out,hours=11,quota=29.38,charge=1,setup=0))
            def profile(trial,gpu,config,seconds,preflight,applied_limit):
                ctrl.preflight[trial.name]={"status":"FAIL","reason":"evaluation"} if config["mode"]=="full" else {
                    "status":"PASS","median_update_s":.5}
            with patch.object(ctrl,"launch",side_effect=profile) as launch, patch.object(ctrl,"wait_profile"):
                with self.assertRaisesRegex(RuntimeError,"full"):
                    ctrl.run_preflight()
            self.assertEqual([call.args[0].name for call in launch.call_args_list],
                             ["short-full-m8","short-lora-m8","short-lora-m16"])

    def test_preflight_rejects_unscored_and_shallow_long_boundary(self):
        probe={"forwards":3,"mode":"cached_fp32","max_abs_difference":.0001,"prompt_tokens":3650}
        score={"evaluation_precision":"fp32","decode_probe":probe,"decoded":4,"answer_nll":1.,"long_decoded":4}
        proof={"boundary":"ref","score":score,"identity":{"config":{"length":4096}}}
        summary={"verified_export":{"boundary":"ref","native_probe":{**probe,"prompt_tokens":60}},
                 "exposure":{"long_examples":5}}
        check_preflight_evaluation(summary,proof)
        for invalid in (None,{**score,"decode_probe":{**probe,"forwards":1}},
                        {**score,"long_decoded":0},{**score,"decode_probe":{**probe,"prompt_tokens":65}}):
            with self.assertRaisesRegex(ValueError,"Incomplete generation"):
                check_preflight_evaluation(summary,{**proof,"score":invalid})
    def test_runtime_retries_verified_interruption_and_cools_failed_device(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"campaign"
            ctrl=Campaign(SimpleNamespace(out=out,hours=11,quota=29.38,charge=1,setup=0))
            trial=portfolio.build()[0]
            run=out/"runs"/trial.name
            run.mkdir()
            (run/"latest.json").touch()
            log=run/"stdout.log"
            job={"label":trial.name,"trial":trial,"directory":run,"stdout":log,"config":{"micro":8},
                 "process":Mock(**{"poll.return_value":1}),"attempted_resume":False,"begin":0.,
                 "wall":400.,"start":None,"stopping":None}
            ctrl.active[0]=job
            with patch.object(ctrl,"same_boundary") as check, patch.object(ctrl,"launch") as launch:
                ctrl.process_due(0,job)
            check.assert_called_once_with(job,"latest.json")
            self.assertIs(launch.call_args.kwargs["existing"],job)
            self.assertTrue(ctrl.recovery_events[-1]["exact"])
            log.write_text("GPU has fallen off the bus")
            ctrl.active[0]=job
            ctrl.process_due(0,job)
            self.assertIn(0,ctrl.cooldown)
            self.assertEqual(ctrl.retry[0].config["micro"],4)
            self.assertFalse(ctrl.recovery_events[-1]["exact"])
            log.write_text("SHA-256 mismatch")
            ctrl.active[1]=job
            with patch.object(ctrl,"preserve") as preserve:
                ctrl.process_due(1,job)
            preserve.assert_not_called()
            self.assertTrue(ctrl.stopped)
            self.assertIn("integrity",ctrl.exit_reason)

    def test_runtime_finalizes_at_deadline_and_on_disk_pressure(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"campaign"
            ctrl=Campaign(SimpleNamespace(out=out,hours=11,quota=29.38,charge=1,setup=0))
            worker=Mock(**{"poll.return_value":None})
            job={"label":"active","process":worker,"begin":10.,"wall":400.,"stopping":None}
            with patch("lifelm_campaign_v2.campaign.time.monotonic",return_value=20.), \
                    patch.object(ctrl,"remaining",return_value=104):
                ctrl.process_due(0,job)
            worker.terminate.assert_called_once()
            self.assertIn("deadline",job["stopping"][0])
            ctrl.gpus=[0,1]
            with patch.object(ctrl,"available_disk",return_value=0), patch.object(ctrl,"launch") as launch:
                ctrl.loop()
            launch.assert_not_called()
            self.assertIn("storage",ctrl.exit_reason)

    def test_preflight_requires_finite_committed_updates_and_memory(self):
        gib=1024**3
        row={"event":"update","applied":True,"grad_norm":.3,"sft":1.,"contrast":.2,"kl":.1,
             "anchor_ce":.1,"lr":1e-5,"amp_scale":256.,"seconds":.35}
        end={"event":"end"}
        memory={"capacity":15*gib,"free_before":14*gib,"peak_allocated":7*gib,"peak_reserved":8*gib,
                "headroom":6*gib}
        summary={"memory":memory,"successful":3,"precision":"fp16"}
        check_preflight_updates([row,row,row,end],summary,{"successful":3})
        for rows, altered, proof in (
            ([row,row,end],summary,{"successful":3}),
            ([row,row,{**row,"grad_norm":float("inf")},end],summary,{"successful":3}),
            ([row,row,row,end],summary,{"successful":2}),
            ([row,row,row,end],{**summary,"memory":{**memory,"free_before":9*gib,"headroom":gib}},{"successful":3}),
        ):
            with self.assertRaisesRegex(ValueError,"Incomplete materialized FP16 preflight"):
                check_preflight_updates(rows,altered,proof)

    def test_empty_primary_queue_zero_scores_and_fast_finish(self):
        first=fake_session((.13,1,1,1),unhealthy=True)
        self.assertGreaterEqual(first["highest_fallback"],3)
        self.assertGreaterEqual(first["full_wall_s"],9*3600)
        self.assertGreater(min(first["gpu_busy_s"].values()),8*3600)
        self.assertGreater(first["arms"],25)

    def test_expected_throughput_budget(self):
        first=fake_session((.80,.95,.95,.95))
        self.assertGreater(first["full_wall_s"],10*3600)
        self.assertLessEqual(first["full_wall_s"],first["horizon_s"]+1)

    def test_promotion_requires_answer_change_and_family_breadth(self):
        score={"usable":5,"families":2,"paired_usable":1,"anchor_delta":{"english":.04},
               "correct":7,"teacher_pair_both_positive":12,"first_top_1":20,"margin_mean":.40}
        p=portfolio.Portfolio()
        c={"name":"good","length":2048,"receipt":{"score":score}}
        choice=p.take(3300,{},{"short":True,"4k":True,"8k":True},[c],True)
        self.assertEqual(choice.parent,"good")
        self.assertFalse(evaluation.promotion({**score,"paired_usable":0}))

    def test_disk_time_and_long_preflight_restrict_launch(self):
        p=portfolio.Portfolio()
        self.assertIsNone(p.take(100,{},{"short":True},[],True))
        self.assertIsNone(p.take(600,{},{"short":True},[],False))
        while p.take(4000,{},{"short":True,"4k":False,"8k":False},[],True):
            pass
        self.assertTrue(any("4096" in x["reason"] for x in p.dropped))

    def test_optional_rope_failure_preserves_independent_verified_profiles(self):
        p=portfolio.Portfolio()
        verified={"short":True,"4096-full-pi":True,"8192-lora-pi":True}
        runs=[]
        while trial:=p.take(4000,{},verified,[],True):
            runs.append(trial.name)
        self.assertIn("long4-pi",runs)
        self.assertIn("long8-lora",runs)
        self.assertNotIn("long4-frequency-ramp",runs)
        self.assertNotIn("long8-pi",runs)

    def test_failures_distinguish_device_oom_and_fatal_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"worker.log"
            for message,classification in (("GPU has fallen off the bus","device"),
                                            ("RuntimeError: CUDA out of memory","oom"),
                                            ("SHA-256 mismatch","integrity"),
                                            ("Nonfinite instruction/contrastive objective","numerical")):
                path.write_text(message)
                self.assertEqual(reason(path),classification)

    def test_invalid_recovery_path_is_rejected_before_deserializing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"Malformed recovery boundary"):
                train.validate_pair(Path(tmp),{"folder":"../boundary-00000001","attempt":1})

    def test_plateau_guard_needs_repeated_behavior_evidence(self):
        score={"usable":0,"paired_usable":0,"first_top_1":0,"teacher_pair_both_positive":1,
               "answer_nll":3.,"margin_mean":.01,"anchor_delta":{"english":.01}}
        self.assertIsNone(portfolio.stalled([score]*3))
        self.assertIn("stalled",portfolio.stalled([score]*4))


if __name__=="__main__":
    unittest.main()
