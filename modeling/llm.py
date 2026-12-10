import os
import pathlib
os.environ.setdefault("USER", "chtc")
os.environ.setdefault("LOGNAME", os.environ["USER"])
os.environ.setdefault("USERNAME", os.environ["USER"])
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.abspath("./.torchinductor"))
pathlib.Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

from modeling.usage import ModelResponse, token_usage, record_usage

from time import sleep
import torch
import tiktoken

from openai import OpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATHS = {
    "ds7": "deepseek-ai/deepseek-llm-7b-chat",
    "ds-chat": "deepseek-chat",
    "ds-reasoner": "deepseek-reasoner",
    "qw-dsr1": "DeepSeek-R1-Distill-Qwen-32B",
    "qw3-8b": "Qwen/Qwen3-8B",
    "qw3-235b": "Qwen/Qwen3-235B-A22B-Instruct-2507-tput",
    "gm2.5": "gemini-2.5-pro",
    "cl35": "claude-3-5",
    "gpt3.5": "gpt-3.5-turbo",
    "gpt4": "gpt-4o",
    "gpt5": "gpt-5.4",
    "gpt-oss": "gpt-oss-120b",
    "gpt-oss-api": "openai/gpt-oss-120b",
}

def is_vllm_model(mkey):
    return mkey == "gpt-oss"

def is_api_model(mkey):
    if is_vllm_model(mkey):
        return False
    return mkey.startswith(("gpt", "ds", "gm", "cl", "qw3-235b"))

def resolve_model_path(mkey):
    return MODEL_PATHS.get(mkey, mkey)

def select_api_key(api_key, provider):
    if isinstance(api_key, dict):
        key = api_key.get(provider)
        if not key:
            raise ValueError(f"Missing API key for provider: {provider}")
        return key
    return api_key

def load_model_and_tokenizer(mkey, api_key):
    mpath = resolve_model_path(mkey)
    if is_vllm_model(mkey):
        if torch.cuda.device_count() < 2:
            raise RuntimeError('gpt-oss-120b requires two CUDA-visible GPUs for tensor_parallel_size=2')
        try:
            from vllm import LLM
        except ImportError as e:
            raise ImportError("vllm is required for gpt-oss models") from e

        tokenizer = AutoTokenizer.from_pretrained(mpath)
        llm_kwargs = {
            "model": mpath,
            "tensor_parallel_size": 2,
            "dtype": "bfloat16",
            "max_model_len": 65536,
            "hf_overrides": {
                "dtype": "bfloat16",
                "torch_dtype": "bfloat16",
            },
        }
        model = LLM(**llm_kwargs)
        return model, tokenizer

    if is_api_model(mkey):
        tokenizer = None
        if mkey.startswith(("gpt-oss-api", "qw3-235b")):
            oai_client = OpenAI(
                api_key=select_api_key(api_key, "together"),
                base_url="https://api.together.ai/v1",
            )
        elif mkey.startswith("gpt"):
            oai_client = OpenAI(api_key=select_api_key(api_key, "openai"))
            if mkey.startswith(("gpt3", "gpt4")):
                tokenizer = tiktoken.encoding_for_model(mpath)
        elif mkey.startswith("ds"):
            oai_client = OpenAI(
                api_key=select_api_key(api_key, "deepseek"),
                base_url="https://api.deepseek.com",
            )
        elif mkey.startswith("gm"):
            oai_client = OpenAI(
                api_key=select_api_key(api_key, "google"),
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            )
        elif mkey.startswith("cl"):
            oai_client = OpenAI(
                api_key=select_api_key(api_key, "claude"),
                base_url="https://api.anthropic.com/v1",
            )
        else:
            raise ValueError(f"Unsupported api model key: {mkey}")

        model = lambda msgdict, **k: oai_client.chat.completions.create(
            messages=msgdict,
            model=mpath,
            **k,
        )
        return model, tokenizer

    tokenizer = AutoTokenizer.from_pretrained(mpath)
    model = AutoModelForCausalLM.from_pretrained(
        mpath,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer

def get_model_input_device(model):
    return model.get_input_embeddings().weight.device

def _run_model(mkey, model, tokenizer, msg, temp, max_tokens=None):
    msgdict = [{"role": "user", "content": msg}]
    generation_limit = max_tokens if max_tokens is not None else 32768
    if is_vllm_model(mkey):
        prompt = tokenizer.apply_chat_template(
            msgdict,
            tokenize=False,
            add_generation_prompt=True,
        )
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            max_tokens=generation_limit,
            temperature=max(temp, 0.0),
        )
        outputs = model.generate([prompt], sampling_params)
        request = outputs[0]
        completion = request.outputs[0]
        return completion.text, token_usage(len(request.prompt_token_ids), len(completion.token_ids), source='vllm_token_ids')

    if is_api_model(mkey):
        inputs = msgdict
    else:
        inputs = tokenizer.apply_chat_template(
            msgdict,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        inputs = inputs.to(get_model_input_device(model))

    if is_api_model(mkey):
        sleep(1)
        if mkey.startswith(("gpt5", "gpt-5")):
            outputs = model(
                inputs,
                max_completion_tokens=generation_limit,
                reasoning_effort="xhigh",
            )
        else:
            outputs = model(inputs, max_tokens=generation_limit, temperature=temp)
        res = outputs.choices[0].message.content
        print(f"usage: {getattr(outputs, 'usage', None)}")
        def field(obj, name):
            return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        usage = getattr(outputs, 'usage', None)
        details = field(usage, 'completion_tokens_details')
        return res, token_usage(field(usage, 'prompt_tokens'), field(usage, 'completion_tokens'),
                                reasoning_tokens=field(details, 'reasoning_tokens'), source='api_usage')

    outputs = model.generate(
        inputs,
        max_new_tokens=generation_limit,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        temperature=temp,
    )
    generated = outputs[0][len(inputs[0]):]
    return tokenizer.decode(generated, skip_special_tokens=True), token_usage(
        len(inputs[0]), len(generated), source='transformers_token_ids')

def run_model(mkey, model, tokenizer, msg, temp=0.3, max_tokens=None):
    try:
        response, usage = _run_model(mkey, model, tokenizer, msg, temp, max_tokens=max_tokens)
        record_usage(usage, Model=mkey)
        return ModelResponse(response, usage) if response is not None else None
    except Exception as e:
        record_usage(token_usage(), Model=mkey, Error=type(e).__name__)
        print(f"Error running model: {e}")
        return None
