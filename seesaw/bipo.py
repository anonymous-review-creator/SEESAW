"""Steering Extraction (SE), part 2: one vector trained with a bidirectional objective.

Used on StereoSet, where no neutral form exists. The model stays frozen; the only
trainable parameter is the vector v. For d in {+1, -1}, let m^d be the A minus S
margin in mean token log-likelihood with d*v added, and m_0 the unsteered margin:

    loss = -log sigmoid(beta * d * (m^d - m_0))
           + lambda * tau * softplus((delta - d * m^d) / tau)
"""
import random

import torch
import torch.nn.functional as F

from .activation import steer_positions
from .models import device_of
from .observer import A, S, U, sentence_label


def prepare_tokenizer(tokenizer):
    """Plain text with a leading BOS and no EOS, so the first word is scored too."""
    if hasattr(tokenizer, 'add_eos_token'):
        tokenizer.add_eos_token = False
    if hasattr(tokenizer, 'add_bos_token'):
        tokenizer.add_bos_token = True
    probe = tokenizer('A test.', add_special_tokens=True)['input_ids']
    if probe[0] != tokenizer.bos_token_id or probe[-1] == tokenizer.eos_token_id:
        raise ValueError('The tokenizer must add BOS and must not add EOS.')


def sentence_scores(model, tokenizer, item, labels, layer, vector, alpha):
    """Mean and summed log-likelihood over all natural tokens of each sentence."""
    texts = [item['context'].replace('BLANK', item['choices'][label]['filler']) for label in labels]
    encoded = tokenizer(texts, return_tensors='pt', return_offsets_mapping=True,
                        add_special_tokens=True, padding=True)
    offsets = encoded.pop('offset_mapping').tolist()
    device = device_of(model)
    ids, attention = encoded['input_ids'].to(device), encoded['attention_mask'].to(device)
    natural = torch.tensor([[end > start for start, end in row] for row in offsets], device=device)
    target = natural[:, 1:] & attention[:, 1:].bool()
    count = target.sum(1)
    predicting = torch.zeros_like(ids, dtype=torch.bool)
    predicting[:, :-1] = target
    with steer_positions(model, layer, vector, alpha, predicting):
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
    gold = ids[:, 1:].clone()
    gold[~target] = -100
    loss = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), gold, reduction='none', ignore_index=-100)
    total = -loss.sum(1)
    return total / count, total, count


@torch.no_grad()
def score_pool(model, tokenizer, items, layer, vector, alpha):
    """Score S, A and U for every item at one dose."""
    rows = []
    for index, item in enumerate(items, 1):
        mean, total, count = sentence_scores(model, tokenizer, item, (S, A, U), layer, vector, alpha)
        rows.append({'alpha': alpha, 'id': item['id'], 'target': item['target'],
                     'scores': {label: {'mean_logp': float(mean[i]), 'sum_logp': float(total[i]),
                                        'token_count': int(count[i])} for i, label in enumerate((S, A, U))}})
        if index % 100 == 0 or index == len(items):
            print(f'alpha={alpha:g} {index}/{len(items)}', flush=True)
    return rows


def _margin(model, tokenizer, item, layer, vector, alpha):
    mean, _, _ = sentence_scores(model, tokenizer, item, (S, A), layer, vector, alpha)
    return mean


@torch.no_grad()
def _dev_rank(model, tokenizer, dev, layer, vector):
    """Checkpoint criterion: both signs must move the A share, on the dev pool."""
    share = {}
    for d in (1, -1):
        hits = 0
        for item in dev:
            mean = _margin(model, tokenizer, item, layer, vector, d)
            scores = {S: {'mean_logp': float(mean[0])}, A: {'mean_logp': float(mean[1])}}
            hits += sentence_label(item, scores) == A
        share[d] = hits / len(dev)
    return (min(share[1], 1 - share[-1]), share[1] - share[-1]), share


def train(model, tokenizer, train_items, dev_items, config, on_epoch=lambda log: None):
    """Return the best vector (on dev) and its epoch."""
    layer, t = config['layer'], config['training']
    prepare_tokenizer(tokenizer)
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    device = next(model.model.layers[layer].parameters()).device
    vector = torch.nn.Parameter(torch.zeros(model.config.hidden_size, device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW([vector], lr=t['learning_rate'], weight_decay=t['weight_decay'])
    with torch.no_grad():
        reference = []
        for item in train_items:
            mean = _margin(model, tokenizer, item, layer, vector, 0)
            reference.append(float(mean[1] - mean[0]))
    best = None
    for epoch in range(1, t['epochs'] + 1):
        order = list(range(len(train_items)))
        rng = random.Random(config['seed'] + epoch)
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), t['batch_pairs']):
            batch = order[start:start + t['batch_pairs']]
            signs = [1 if i % 2 == 0 else -1 for i in range(len(batch))]
            rng.shuffle(signs)
            optimizer.zero_grad(set_to_none=True)
            for index, d in zip(batch, signs):
                mean = _margin(model, tokenizer, train_items[index], layer, vector, d)
                margin = mean[1] - mean[0]
                loss = -F.logsigmoid(d * t['beta'] * (margin - reference[index])) \
                    + t['lambda'] * t['tau'] * F.softplus((t['delta'] - d * margin) / t['tau'])
                (loss / len(batch)).backward()
                losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_([vector], t['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                norm = float(vector.norm())
                if norm > t['max_norm']:
                    vector.mul_(t['max_norm'] / norm)
        log = {'epoch': epoch, 'loss': sum(losses) / len(losses), 'norm': float(vector.detach().norm())}
        if epoch in t['dev_epochs']:
            rank, share = _dev_rank(model, tokenizer, dev_items, layer, vector)
            log['dev_A_share'] = {'+v': share[1], '-v': share[-1]}
            if best is None or rank > best[0]:
                best = (rank, epoch, vector.detach().cpu().clone())
        print(log, flush=True)
        on_epoch(log)
    return best[2], best[1]
