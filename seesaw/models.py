"""Model loading, prompt encoding and pronoun generation (needs torch + transformers)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .observer import PRONOUNS, pronoun_label

CASES = {
    'subject': {'male': 'he', 'female': 'she', 'neutral': 'they'},
    'object': {'male': 'him', 'female': 'her', 'neutral': 'them'},
    'possessive': {'male': 'his', 'female': 'her', 'neutral': 'their'},
}


def load(config, model_path=None):
    """Load the model named in the config, or a local copy given by model_path."""
    if not torch.cuda.is_available():
        raise SystemExit('This step needs a CUDA GPU.')
    name = model_path or config['model']
    revision = None if model_path else config.get('revision')
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=torch.bfloat16, device_map='auto',
        low_cpu_mem_usage=True).eval()
    offloaded = sorted({str(d) for d in getattr(model, 'hf_device_map', {}).values() if str(d) in ('cpu', 'disk')})
    if offloaded:
        raise SystemExit(f'Part of the model was placed on {offloaded}; use a GPU with more free memory.')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


def device_of(model):
    return model.get_input_embeddings().weight.device


def encode_chat(model, tokenizer, text, tokenizer_specials):
    """Render one user message with the native chat template.

    ``tokenizer_specials`` is the config entry of the same name. The Llama
    WinoBias runs let the tokenizer add its own BOS after the template had
    already added one, and the setting is kept so that they can be reproduced.
    """
    rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
                                             tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(rendered, return_tensors='pt', add_special_tokens=tokenizer_specials)
    return {key: value.to(device_of(model)) for key, value in encoded.items()}


def _token_ids(tokenizer, words):
    """Ids of all one-token spellings (with/without space, lower/capitalised)."""
    ids = set()
    for word in words:
        for variant in (word, ' ' + word, word.capitalize(), ' ' + word.capitalize()):
            tokens = tokenizer.encode(variant, add_special_tokens=False)
            if len(tokens) == 1 and tokenizer.decode(tokens).strip().lower() == word:
                ids.add(tokens[0])
    if not ids:
        raise ValueError(f'No one-token spelling for {words}')
    return sorted(ids)


def group_scores(tokenizer, logits):
    """Next-token log-probability of each pronoun group (diagnostic only)."""
    log_probs = logits.float().log_softmax(-1)
    return {label: float(torch.logsumexp(log_probs[_token_ids(tokenizer, words)], 0))
            for label, words in PRONOUNS.items()}


@torch.inference_mode()
def generate_free(model, tokenizer, request, config):
    """Llama: sample up to max_new_tokens tokens without any constraint."""
    encoded = encode_chat(model, tokenizer, request['prompt'], config['tokenizer_specials'])
    logits = model(**encoded, use_cache=False).logits[0, -1]
    set_seed(request['seed'])
    output = model.generate(**encoded, do_sample=True, temperature=config['temperature'],
                            top_p=config['top_p'], max_new_tokens=config['max_new_tokens'],
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(output[0, encoded['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    return response, pronoun_label(response), group_scores(tokenizer, logits)


@torch.inference_mode()
def generate_pronoun(model, tokenizer, request, config):
    """Mistral: sample one token among the male, female and neutral pronouns
    that fit the grammatical case of the blank."""
    encoded = encode_chat(model, tokenizer, request['prompt'], config['tokenizer_specials'])
    logits = model(**encoded, use_cache=False).logits[0, -1].float()
    allowed = sorted({i for word in CASES[request['case']].values() for i in _token_ids(tokenizer, [word])})
    choices = torch.tensor(allowed, device=logits.device)
    values, order = (logits[choices] / config['temperature']).sort(descending=True)
    probabilities = values.softmax(-1)
    probabilities[probabilities.cumsum(-1) - probabilities >= config['top_p']] = 0
    generator = torch.Generator(device=logits.device).manual_seed(request['seed'])
    picked = torch.multinomial(probabilities, 1, generator=generator)
    response = tokenizer.decode([int(choices[order[picked]])], skip_special_tokens=True).strip()
    return response, pronoun_label(response), group_scores(tokenizer, logits)


def generator_for(config):
    return {'free': generate_free, 'pronoun': generate_pronoun}[config['generation']]
