"""Extract the input to the last acoustic decoder layer in memory."""
import hashlib
import json

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, sosfiltfilt


def clips(manifest):
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    splits = [r["split"] for r in rows]
    if splits.count("reference") != 1 or not {"train", "valid"} <= set(splits):
        raise ValueError("need one reference and separate train/valid recordings")
    if set(splits) - {"train", "valid", "test", "reference"}:
        raise ValueError("unknown split")
    seen = set()
    parsed = []
    for row in rows:
        path = manifest.parent / row["wav"]
        text = row["text"].strip()
        y, sr = sf.read(path, dtype="float32")
        if sr != 24000 or y.ndim != 1 or not 12000 <= len(y) <= 720000 or not text:
            raise ValueError(f"expected 0.5–30 s, mono, 24 kHz, nonempty text: {path.name}")
        if not np.isfinite(y).all() or np.std(y) < 1e-6:
            raise ValueError("invalid or silent waveform")
        key = hashlib.sha256(y.tobytes()).digest()
        if key in seen:
            raise ValueError("identical audio reused in manifest")
        seen.add(key)
        y = sosfiltfilt(butter(2, 68, "highpass", fs=sr, output="sos"), y)
        y *= min(.11 / np.std(y), .89 / max(abs(y)))
        y[:480] *= np.linspace(0, 1, 480)
        y[-500:] *= np.linspace(1, 0, 500)
        parsed.append((row["split"], text, y.astype("float32")))
    return parsed


def encode(codec, y):
    x = torch.from_numpy(y).unsqueeze(0)
    mask = torch.ones_like(x, dtype=torch.long)
    codes = codec.encode(x, padding_mask=mask, return_dict=True).audio_codes[0]
    if codes.ndim != 2 or codes.size(1) != 16:
        raise ValueError("expected 16 code groups")
    return codes


def hidden(net, tokenizer, ref_text, ref, speaker, text, codes):
    talker = net.talker
    c = net.config
    t = talker.config
    def ids(s):
        return torch.tensor([tokenizer.encode(s)])
    def audio(seq):
        return talker.get_input_embeddings()(torch.tensor([seq]))
    def linguistic(seq):
        return talker.text_projection(talker.get_text_embeddings()(seq))
    bos, eos, pad = linguistic(torch.tensor(
        [[c.tts_bos_token_id, c.tts_eos_token_id, c.tts_pad_token_id]])).chunk(3, dim=1)
    prefix = linguistic(ids("<|im_start|>assistant\n"))
    lang = audio([t.codec_think_id, t.codec_think_bos_id,
                  t.codec_language_id["chinese"], t.codec_think_eos_id])
    meta = torch.cat([lang, speaker.reshape(1, 1, -1),
                      audio([t.codec_pad_id])], dim=1)
    meta = meta + torch.cat([pad.expand(-1, 5, -1), bos], dim=1)
    context, _ = net.generate_icl_prompt(text_id=ids(text), ref_id=ids(ref_text),
        ref_code=ref, tts_pad_embed=pad, tts_eos_embed=eos, non_streaming_mode=True)
    prompt = torch.cat([prefix, meta, context], dim=1)
    frames = talker.get_input_embeddings()(codes[:, 0])
    for i, layer in enumerate(talker.code_predictor.get_input_embeddings()):
        frames = frames + layer(codes[:, i+1])
    seq = torch.cat([prompt, pad + frames[None]], dim=1)
    result = talker.model(inputs_embeds=seq, use_cache=False, return_dict=True)
    return result.last_hidden_state[0, prompt.shape[1]-1:-1]


@torch.no_grad()
def prepare(directory, manifest):
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
    from transformers import Qwen2TokenizerFast
    recordings = clips(manifest)
    net = Qwen3TTSForConditionalGeneration.from_pretrained(
        str(directory), local_files_only=True, use_safetensors=True,
        attn_implementation="sdpa", dtype=torch.float32).eval().requires_grad_(False)
    if net.speaker_encoder is None:
        raise ValueError("use the Base checkpoint")
    tok = Qwen2TokenizerFast.from_pretrained(str(directory), local_files_only=True, fix_mistral_regex=True)
    codec = net.speech_tokenizer.model.eval().float()
    _, ref_text, wave = next(row for row in recordings if row[0] == "reference")
    ref = encode(codec, wave)
    speaker = net.extract_speaker_embedding(wave, 24000)
    cp = net.talker.code_predictor
    grouped, probe = {}, None
    for split, text, y in recordings:
        if split == "reference":
            continue
        codes = encode(codec, y)
        h = hidden(net, tok, ref_text, ref, speaker, text, codes)
        # Capture exactly what Qwen passes to its last predictor layer.
        saved = []
        hook = cp.model.layers[-1].register_forward_pre_hook(
            lambda module, inputs: saved.append(inputs[0].detach().clone()))
        try:
            logits, _ = net.talker.forward_sub_talker_finetune(codes, h)
        finally:
            hook.remove()
        if len(saved) != 1 or len(saved[0]) != len(codes):
            raise RuntimeError("unexpected predictor layout")
        grouped.setdefault(split, []).append((saved[0], codes[:, 1:]))
        if probe is None and split == "train":
            probe = (saved[0][:4].clone(), logits[:4].clone())
    data = {key: tuple(torch.cat(batch) for batch in zip(*pairs))
            for key, pairs in grouped.items()}
    return cp, data, probe
