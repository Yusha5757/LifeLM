FIRST GENERATIN TOKENS:
Settings:
model=model,
        prompt_ids=prompt_ids,
        context_length=config["context_length"],
        eos_id=eos_id,
        max_new_tokens=50,
        temperature=0.85,
        top_k=None,
        top_p=0.92,
        repetition_penalty=1.1,
        seed=42

OUTPUT:
((lifelm-v02) ) knight@fedora:~/Life OS/Machine Learning/Projects/Main PROJECT/Project Life LM v2$ python -m lifelm_v02_week_3.inference.demo
Prompt: Machine Learning is
Generated IDs: [259, 1458, 279, 4862, 291, 515, 4237, 328, 15143, 293, 2615, 1254, 3646, 621, 339, 515, 5676, 12, 1757, 878, 291, 2856, 11467, 385, 17, 604, 199, 4551, 293, 1142, 365, 1079, 762, 2338, 12, 821, 1171, 1521, 821, 5559, 673, 2, 301, 623, 571, 282, 1717, 14393, 14, 903]
Generated tokens: 50
Continuation:  a field of scientific and data science that seeks to address complex issues such as data mining, machine learning and social sciences [1].
According to Striart's definition, "the term "trust" is also used in various disciplines. It
Full text: Machine Learning is a field of scientific and data science that seeks to address complex issues such as data mining, machine learning and social sciences [1].
According to Striart's definition, "the term "trust" is also used in various disciplines. It
Stop reason: max_tokens
((lifelm-v02) ) knight@fedora:~/Life OS/Machine Learning/Projects/Main PROJECT/Project Life LM v2$ 
