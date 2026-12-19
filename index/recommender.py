"""Shared training and full-catalog constrained search over fixed-length IDs."""

import json
import logging
import math
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F
from transformers import (
    T5Config,
    T5ForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
from transformers.modeling_outputs import BaseModelOutput


def make():
    cfg = T5Config(
        vocab_size=3086,
        d_model=128,
        d_ff=1024,
        num_heads=6,
        d_kv=64,
        num_layers=4,
        num_decoder_layers=4,
        dropout_rate=0.1,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
        use_cache=False,
    )
    cfg._attn_implementation = "eager"
    return T5ForConditionalGeneration(cfg)


def records(sequences, phase):
    data = []
    for u, s in enumerate(sequences):
        for p in (
            range(1, len(s) - 2) if phase == "train" else (len(s) - (2 if phase == "valid" else 1),)
        ):
            data.append([u, s[p]] + s[max(0, p - 20) : p] + [-1] * max(0, 20 - p))
    return np.asarray(data, dtype=np.int64)


def encode(batch, tokens, *, include_eos=False):
    ix = batch[:, 2:]
    used = ix.ne(-1)
    x = tokens[ix.clamp_min(0)].masked_fill(~used[:, :, None], 0).flatten(1)
    if not include_eos:
        # Paper objective: the four identifier positions are the complete target.
        return x, tokens[batch[:, 1]]
    # The supplemental T5 runs also train the standard end-of-sequence marker.
    x = F.pad(x, (0, 1))
    x.scatter_(1, used.long().sum(1, keepdim=True) * tokens.shape[1], 1)
    return x, F.pad(tokens[batch[:, 1]], (0, 1), value=1)


def trie(tokens, device):
    depth = tokens.shape[1]
    tables = []
    nodes = {(): 0}
    rows = tokens.tolist()
    for d in range(depth):
        nxt = {}
        arcs = defaultdict(dict)
        for item, row in enumerate(rows):
            k = tuple(row[:d])
            dst = item if d + 1 == depth else nxt.setdefault(tuple(row[: d + 1]), len(nxt))
            arcs[nodes[k]][row[d]] = dst
        a = np.zeros((len(nodes), max(map(len, arcs.values())), 2), dtype=np.int64)
        for n, edges in arcs.items():
            a[n, : len(edges)] = sorted(edges.items())
        tables.append(torch.as_tensor(a, device=device))
        nodes = nxt
    return tables


@torch.no_grad()
def search(model, x, tables, width=20):
    # Compute log probabilities over the entire vocabulary before applying trie masks.
    batch = len(x)
    device = x.device
    attention = x.ne(0)
    mem = model.encoder(input_ids=x, attention_mask=attention, return_dict=True).last_hidden_state
    scores = torch.zeros((batch, 1), device=device)
    nodes = torch.zeros((batch, 1), dtype=torch.long, device=device)
    seq = nodes[:, :, None]
    for table in tables:
        beams = seq.size(1)
        logits = (
            model(
                encoder_outputs=BaseModelOutput(last_hidden_state=mem.repeat_interleave(beams, 0)),
                attention_mask=attention.repeat_interleave(beams, 0),
                decoder_input_ids=seq.flatten(0, 1),
                use_cache=False,
            )
            .logits[:, -1, :]
            .float()
        )
        logp = logits.log_softmax(-1).view(batch, beams, -1)
        arcs = table[nodes]
        ids, dst = arcs[..., 0], arcs[..., 1]
        cand = logp.gather(2, ids).masked_fill(ids == 0, -torch.inf) + scores[:, :, None]
        scores, idx = cand.flatten(1).topk(min(width, cand.size(1) * cand.size(2)), dim=1)
        nodes = dst.flatten(1).gather(1, idx)
        parent = idx // cand.size(2)
        seq = torch.cat(
            [
                seq.gather(1, parent[:, :, None].expand(-1, -1, seq.size(2))),
                ids.flatten(1).gather(1, idx)[:, :, None],
            ],
            2,
        )
    if not torch.isfinite(scores).all() or nodes.size(1) != width:
        raise ValueError("Beam search did not return the requested number of valid items")
    return nodes, scores


def metrics(rank):
    return {
        **{f"HR@{k}": float(((rank > 0) & (rank <= k)).mean()) for k in (1, 5, 10)},
        **{
            f"NDCG@{k}": float(
                np.where((rank > 0) & (rank <= k), 1 / np.log2(1 + np.maximum(rank, 1)), 0).mean()
            )
            for k in (5, 10)
        },
    }


@torch.no_grad()
def evaluate(model, data, tokens, tables, changed, device, out=None, *, include_eos=False):
    model.eval()
    items = []
    scores = []
    for block in data.split(48):
        x, _ = encode(block, tokens, include_eos=include_eos)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, log = search(model, x, tables, width=min(20, len(tokens)))
        items.append(pred.cpu().numpy())
        scores.append(log.cpu().numpy())
    top = np.concatenate(items)
    target = data[:, 1].cpu().numpy()
    assert (np.diff(np.sort(top, axis=1), axis=1) > 0).all()
    ranks = ((top == target[:, None]) * np.arange(1, top.shape[1] + 1)).sum(1)
    if out is not None:
        np.savez_compressed(
            out,
            user=data[:, 0].cpu().numpy(),
            target=target,
            rank=ranks,
            top20=top,
            scores=np.concatenate(scores),
            reassigned=changed[target],
        )
    return metrics(ranks)


def train(root, seed, sequences, tokens, device, epochs=200, *, include_eos=False):
    """Initialize a new T5. Only validation users influence checkpoint choice."""
    torch.manual_seed(seed)
    model = make().to(device)
    vocab = torch.tensor(tokens, device=device)
    tables = trie(tokens, device)
    tr, valid = [torch.as_tensor(records(sequences, p), device=device) for p in ("train", "valid")]
    micro, bs = 128, 512
    steps = epochs * math.ceil(len(tr) / bs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optimizer, math.ceil(steps * 0.01), steps)
    details = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "seed": seed,
        "training_queries": len(tr),
        "valid_users": len(valid),
        "effective_batch": bs,
        "micro": micro,
        "epochs": epochs,
        "lr": 0.0005,
        "max_history": 20,
        "beam": 20,
        "pretraining": None,
        "include_eos": include_eos,
        "selection": "valid NDCG@10, HR@10, earliest epoch",
    }
    (root / "gr_config.json").write_text(json.dumps(details, indent=2))
    best = (-1.0, -1.0)
    stale = 0
    updates = 0
    for e in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in tr[torch.randperm(len(tr), device=device)].split(bs):
            optimizer.zero_grad(set_to_none=True)
            for sub in batch.split(micro):
                x, y = encode(sub, vocab, include_eos=include_eos)
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    loss = model(input_ids=x, attention_mask=x.ne(0), labels=y).loss
                    # T5 averages over positions. Section 3.3 sums the four
                    # conditional losses for each target before averaging items.
                    if not include_eos:
                        loss = loss * y.shape[1]
                    val = loss * len(sub) / len(batch)
                val.backward()
                running += val.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            sched.step()
            updates += 1
        logging.getLogger(__name__).info(
            "Recommender epoch %d, train loss %.6f", e, float(running) / math.ceil(len(tr) / bs)
        )
        if e % 10 and e != epochs:
            continue
        metrics_valid = evaluate(model, valid, vocab, tables, None, device, include_eos=include_eos)
        key = (metrics_valid["NDCG@10"], metrics_valid["HR@10"])
        logging.getLogger(__name__).info("Validation NDCG@10 %.6f, HR@10 %.6f", *key)
        if key > best:
            best, stale = key, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": e,
                    "validation": metrics_valid,
                    "updates": updates,
                    "tokens": vocab.cpu(),
                    "include_eos": include_eos,
                },
                root / "rec_best.pt",
            )
        else:
            stale += 1
            if stale >= 5:
                break


def evaluate_selected(root, sequences, tokens, changed, device, *, include_eos=False):
    selected = torch.load(root / "rec_best.pt", map_location="cpu", weights_only=True)
    if selected["include_eos"] != include_eos:
        raise ValueError("This checkpoint uses a different target format")
    if not np.array_equal(selected["tokens"].numpy(), tokens):
        raise ValueError("The recommender checkpoint belongs to a different catalog")
    model = make()
    model.load_state_dict(selected["model"])
    model = model.to(device)
    test = torch.tensor(records(sequences, "test"), device=device)
    values = evaluate(
        model,
        test,
        torch.tensor(tokens, device=device),
        trie(tokens, device),
        changed,
        device,
        root / "predictions.npz",
        include_eos=include_eos,
    )
    return {
        "selected_epoch": selected["epoch"],
        "validation": selected["validation"],
        "mean_results": {k.lower().replace("hr@", "hit@"): v for k, v in values.items()},
        "users": len(test),
    }
