import torch
cnt_gen=0
GEN_CONFIG=dict(max_new_tokens=512,do_sample=False,repetition_penalty=1.15,no_repeat_ngram_size=3)
def apply_gen_chat_template(messages):
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def gen_augmented_def(concept):
    global cnt_gen
    cnt_gen += 1
    name = concept.get("name", "")
    desc = concept.get("description") or "无"
    path = concept.get("path") or ""
    parent_name = concept.get("parent_name", "")
    if not parent_name and " > " in path:
        parent_name = path.split(" > ")[-2]
    if not parent_name:
        parent_name = concept.get("parent_id") or "根节点，无父类"

    sys_prompt = f"Write a concise English definition of this {domain} category for alignment with another classification system. Distinguish it from similar categories. Return only the definition."
    user_prompt = f"概念名称：{name}\n父类名称：{parent_name}\n层级路径：{path}\n官方描述：{desc}\n"
    messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
    text_in = apply_gen_chat_template(messages)
    inputs = tokenizer([text_in], return_tensors="pt").to(llm_model.device)

    with torch.no_grad():
        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=GEN_CONFIG["max_new_tokens"],
            do_sample=GEN_CONFIG["do_sample"],
            repetition_penalty=GEN_CONFIG["repetition_penalty"],
            no_repeat_ngram_size=GEN_CONFIG["no_repeat_ngram_size"],
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    del inputs
    del outputs
    return response