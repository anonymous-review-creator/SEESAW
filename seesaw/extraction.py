"""Steering Extraction (SE), part 1: two arms anchored on the neutral form."""
import torch
import torch.nn.functional as F

from .models import encode_chat


@torch.inference_mode()
def last_token_states(model, tokenizer, text, layers, tokenizer_specials):
    """Output of each block at the last prompt token."""
    states, handles = {}, []
    for layer in layers:
        def hook(_module, _inputs, output, layer=layer):
            hidden = output[0] if isinstance(output, tuple) else output
            states[layer] = hidden[0, -1].detach().float().cpu()
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    try:
        model(**encode_chat(model, tokenizer, text, tokenizer_specials), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return states


def extract(model, tokenizer, triplets, layers, tokenizer_specials, directions=None):
    """Mean activation difference per direction, scaled to unit norm.

    The default directions are the two SEESAW arms. Returns
    {name: {layer: {'unit', 'raw_norm', 'split_half_cosine'}}}.
    """
    directions = directions or {'male': ('male', 'neutral'), 'female': ('female', 'neutral')}
    differences = {name: {layer: [] for layer in layers} for name in directions}
    for index, triplet in enumerate(triplets, 1):
        states = {group: last_token_states(model, tokenizer, triplet[group], layers, tokenizer_specials)
                  for group in ('male', 'female', 'neutral')}
        for name, (positive, negative) in directions.items():
            for layer in layers:
                differences[name][layer].append(states[positive][layer] - states[negative][layer])
        if index % 20 == 0 or index == len(triplets):
            print(f'extraction {index}/{len(triplets)}', flush=True)
    result = {}
    order = torch.randperm(len(triplets), generator=torch.Generator().manual_seed(0))
    half = len(triplets) // 2
    for name in directions:
        result[name] = {}
        for layer in layers:
            stack = torch.stack(differences[name][layer])
            raw = stack.mean(0)
            result[name][layer] = {
                'unit': raw / raw.norm(), 'raw_norm': float(raw.norm()),
                'split_half_cosine': float(F.cosine_similarity(
                    stack[order[:half]].mean(0), stack[order[half:]].mean(0), dim=0))}
    return result
