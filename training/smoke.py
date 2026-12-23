"""No downloads. Exercise real Qwen layers with tiny random inputs, never a voice."""
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSTalkerCodePredictorConfig
from qwen_tts.core.models.modeling_qwen3_tts import (
    Qwen3TTSTalkerCodePredictorModelForConditionalGeneration as Predictor,
)
from lora import Tail, fit


def run(steady):
    torch.manual_seed(42)
    cfg = Qwen3TTSTalkerCodePredictorConfig(
        hidden_size=32, intermediate_size=64, num_attention_heads=4,
        num_key_value_heads=2, vocab_size=64, num_code_groups=16, num_hidden_layers=2, head_dim=8)
    cfg._attn_implementation = "sdpa"
    cp = Predictor(cfg, SimpleNamespace(hidden_size=32)).eval()
    with torch.no_grad():
        data = torch.randn(36, 16, 32)
        hidden = cp.model(inputs_embeds=data, use_cache=False, output_hidden_states=True)
        x = hidden.hidden_states[-2].clone()
        base = cp.forward_finetune(inputs_embeds=data, use_cache=False).logits
    tail = Tail(cp).eval()
    torch.testing.assert_close(tail(x), base, rtol=3e-4, atol=3e-4)
    # Repeated rows are deliberate here, to test saving and reloading an adapter.
    toy = (x[:4].repeat(6, 1, 1), torch.zeros(24, 15, dtype=torch.long))
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)
        result = fit(tail, dict(train=toy, valid=toy, test=toy), out, steady=steady)
        assert result["selected_step"] > 0 and (out/"adapter.pt").is_file(), result
        assert result["adapted_test_ce"] < result["base_test_ce"]
        print("synthetic regression passed", "steady" if steady else "trial")


if __name__ == "__main__":
    torch.set_num_threads(2)
    run(False)
    run(True)
