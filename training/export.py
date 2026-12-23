"""Add a trained adapter to a fresh copy of a compatible Qwen3-TTS F16 projector."""
import argparse
import shutil
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch


def layers(reader):
    tensors = {t.name: t.data for t in reader.tensors}
    for path, key in [("self_attn.q_proj", "attn_q"), ("self_attn.v_proj", "attn_v"),
                      ("self_attn.o_proj", "attn_out"), ("mlp.down_proj", "ffn_down")]:
        yield "block." + path, tensors[f"a.gen.code.blk.4.{key}.weight"], 2.
    heads = tensors["a.gen.code.head.weight"]
    if heads.shape != (15, 2048, 1024):
        raise ValueError("expected 15 x 2048 x 1024 acoustic heads")
    for i, head in enumerate(heads):
        yield f"heads.{i}", head, 1.5


def merge(reader, state):
    targets = list(layers(reader))
    if set(state) != {key + ending for key, _, _ in targets for ending in (".a", ".b")}:
        raise ValueError("unexpected adapter keys")
    for key, dest, scale in targets:
        a, b = state[key + ".a"], state[key + ".b"]
        if (dest.dtype not in (np.float32, np.float16)
                or tuple(a.shape) != (8, dest.shape[1])
                or tuple(b.shape) != (dest.shape[0], 8)):
            raise ValueError("incompatible tensor: " + key)
        updated = dest.astype("float32") + (b.float() @ a.float()).numpy() * scale
        if not np.isfinite(updated).all() or abs(updated).max() > np.finfo(dest.dtype).max:
            raise ValueError("invalid weights: " + key)
        # Preserve the sign bit of zero when a value is unchanged.
        np.copyto(dest, updated, where=updated != dest, casting="same_kind")
    reader.data.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("projector", "adapter", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    state = torch.load(args.adapter, weights_only=True, map_location="cpu")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
        tmp = Path(folder) / "model.gguf"
        shutil.copyfile(args.projector, tmp)
        merge(gguf.GGUFReader(str(tmp), mode="r+"), state)
        # No replacement of another run's result.
        args.out.hardlink_to(tmp)


if __name__ == "__main__":
    main()
