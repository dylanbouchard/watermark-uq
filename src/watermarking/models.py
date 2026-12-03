"""Per-model settings shared by the generation scripts (answers, reflexive, teacher-forced).

Every script builds its prompts with `chat_text` and its vLLM engine with `llm_kwargs`, so a
model is treated the same way in every pass.
"""

# system: a system message to add (Nemotron Nano v2 switches reasoning off when "/no_think"
#         appears in a system or user message; its template removes the marker from the text).
# llm:    extra arguments for vllm.LLM.
# token_prompts: give vLLM the prompt as token ids from the model's own tokenizer instead of text.
#         Ministral 3's Hugging Face tokenizer has a known wrong pre-tokenization pattern (transformers
#         warns: fix_mistral_regex), which vLLM 0.34 does not correct, so it runs with Mistral's own
#         tokenizer (tokenizer_mode "mistral"); token ids avoid re-encoding control tokens such as
#         [INST] from text.
MODEL_SETTINGS = {
    "nvidia/NVIDIA-Nemotron-Nano-9B-v2": {"system": "/no_think"},
    "mistralai/Ministral-3-8B-Instruct-2512": {"llm": {"tokenizer_mode": "mistral"}, "token_prompts": True},
}


def llm_kwargs(model):
    return dict(MODEL_SETTINGS.get(model, {}).get("llm", {}))


def _with_system(messages, model, thinking):
    system = MODEL_SETTINGS.get(model, {}).get("system")
    if not system or thinking:
        return list(messages)
    if messages and messages[0]["role"] == "system":
        return [dict(messages[0], content=f"{system} {messages[0]['content']}")] + list(messages[1:])
    return [{"role": "system", "content": system}] + list(messages)


def chat_prompt(tokenizer, messages, model, thinking=False):
    """What to give vLLM for one chat: the prompt text (chat_text), or {"prompt_token_ids": [...]}
    for models with token_prompts."""
    if MODEL_SETTINGS.get(model, {}).get("token_prompts"):
        ids = tokenizer.apply_chat_template(_with_system(messages, model, thinking), tokenize=True,
                                            add_generation_prompt=True)
        return {"prompt_token_ids": list(ids)}
    return chat_text(tokenizer, messages, model, thinking)


def chat_text(tokenizer, messages, model, thinking=False):
    """The model's chat template applied to `messages`, ending where the reply starts, with the
    reasoning phase off unless thinking=True (enable_thinking for Qwen 3 and Gemma 4, the system
    marker for Nemotron; templates without a switch ignore both)."""
    return tokenizer.apply_chat_template(_with_system(messages, model, thinking), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)
