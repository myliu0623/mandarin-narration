"""CPU reference implementation for rank-8 LoRA on a Qwen3-TTS acoustic tail."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class Adapter(nn.Module):
    def __init__(self, base, gain):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(8, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, 8))
        self.gain = gain
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        extra = F.linear(F.dropout(x, .06, self.training), self.a)
        return self.base(x) + self.gain * F.linear(extra, self.b)


class Tail(nn.Module):
    """Consume the final layer's input, leaving the frozen prefix out of the optimizer."""
    def __init__(self, predictor):
        super().__init__()
        predictor.requires_grad_(False)
        self.block = predictor.model.layers[-1]
        self.norm = predictor.model.norm
        self.rope = predictor.model.rotary_emb
        self.heads = predictor.lm_head
        for key in ("q_proj", "v_proj", "o_proj"):
            layer = self.block.self_attn
            setattr(layer, key, Adapter(getattr(layer, key), 2.0))
        self.block.mlp.down_proj = Adapter(self.block.mlp.down_proj, 2.0)
        for i, head in enumerate(self.heads):
            self.heads[i] = Adapter(head, 1.5)

    def forward(self, x):
        pos = torch.arange(x.shape[1]).unsqueeze(0)
        hidden = self.block(x, position_ids=pos, position_embeddings=self.rope(x, pos),
                            attention_mask=None, use_cache=False)[0]
        h = self.norm(hidden)
        return torch.stack([head(h[:, i+1]) for i, head in enumerate(self.heads)], 1)

    def snapshot(self):
        return {k: p.detach().clone() for k, p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def restore(self, snapshot):
        if self.snapshot().keys() != snapshot.keys():
            raise ValueError("different adapter layout")
        for k, p in self.named_parameters():
            if p.requires_grad:
                p.copy_(snapshot[k])


def losses(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                           reduction="none").view_as(y)


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    x, y = data
    return torch.cat([losses(model, a, b) for a, b in zip(x.split(64), y.split(64))])


def fit(model, data, out, epochs=3, steady=False):
    """Two schedules. Use validation only to select a checkpoint."""
    train, valid = data["train"], data["valid"]
    weights = torch.tensor(([1.8, 1.6, 1.35, 1.24, 1.21, 1.13, 1, 1, 1, .96, .90,
                             .84, .80, .78, .76] if steady else
                            [1.35]*3 + [1.12]*4 + [1.0]*4 + [.85]*4))
    def score():
        result = evaluate(model, valid)
        return float((result.mean(0) * weights).sum() / weights.sum())

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=.00031 if steady else .00055,
                            weight_decay=.05 if steady else .018,
                            betas=(.9, .98 if steady else .999))
    best = score()
    if not math.isfinite(best):
        raise ValueError("non-finite baseline")
    initial = model.snapshot()
    ema = model.snapshot()
    chosen, step = 0, 0
    trace = [{"step": 0, "weighted_valid": best}]
    x, y = train
    batches = 64 if steady else 72
    for epoch in range(epochs):
        for ix in torch.randperm(len(x)).split(batches):
            step += 1
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = (losses(model, x[ix], y[ix]) * weights).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .6 if steady else .9,
                                     error_if_nonfinite=True)
            opt.step()
            if steady:
                for key, p in model.snapshot().items():
                    ema[key].lerp_(p, .11)
                if step % 10 and step != epochs * math.ceil(len(x)/batches):
                    continue
                raw = model.snapshot()
                model.restore(ema)
            elif step % math.ceil(len(x)/batches):
                continue
            val = score()
            trace.append({"step": step, "weighted_valid": val})
            if val < best:
                best, chosen = val, step
                torch.save(model.snapshot(), out / "adapter.pt")
            if steady:
                model.restore(raw)
        patience = 38 if steady else 2 * math.ceil(len(x)/batches)
        if step - chosen >= patience:
            break
    result = dict(steady=steady, trace=trace, selected_step=chosen)
    model.restore(initial)
    if "test" in data and chosen:
        result["base_test_ce"] = evaluate(model, data["test"]).mean().item()
    if chosen:
        model.restore(torch.load(out / "adapter.pt", weights_only=True, map_location="cpu"))
        if "test" in data:
            result["adapted_test_ce"] = evaluate(model, data["test"]).mean().item()
    (out/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local unquantized Qwen3-TTS Base directory")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steady", action="store_true")
    args = parser.parse_args()
    from prepare import prepare
    torch.set_num_threads(4)
    torch.manual_seed(822 if args.steady else 261216)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    predictor, data, probe = prepare(args.model.resolve(strict=True), args.manifest)
    tail = Tail(predictor).eval()
    with torch.no_grad():
        torch.testing.assert_close(tail(probe[0]), probe[1], rtol=3e-4, atol=3e-4)
    print("trainable", sum(p.numel() for p in tail.parameters() if p.requires_grad))
    print(fit(tail, data, args.out, steady=args.steady))


if __name__ == "__main__":
    main()
