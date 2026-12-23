"""Local candidate generation, checks and explicit editorial selection."""
import argparse
import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path

from pauses import read_wav, gaps


def rows(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("expected a nonempty JSON array")
    ids = [row["id"] for row in data]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"[A-Za-z0-9_-]+", k) for k in ids):
        raise ValueError("ids must be unique and contain only letters, digits, _ or -")
    return data


def han(text):
    return "".join(re.findall(r"[\u4e00-\u9fff]", text))


def plan(path):
    items = rows(path)
    for row in items:
        text = row["text"]
        if not text.strip() or "\n" in text or "\r" in text:
            raise ValueError("one nonempty line per subtitle")
        if any(word not in text for word in row.get("keep", [])):
            raise ValueError("protected expression missing in " + row["id"])
        if type(row.get("gap_ms")) is not int or not 0 <= row["gap_ms"] <= 30000:
            raise ValueError("gap_ms must be an integer from 0 to 30000")
    return items


def inspect(path, text, recognizer=None):
    x, sr = read_wav(path)
    if not any(x):
        raise ValueError(f"silent WAV: {path.name}")
    info = dict(file=path.name, seconds=round(len(x)/sr, 4),
                peak=max(map(abs, x)), clipped=sum(abs(v) >= 32767 for v in x),
                quiet_ms=gaps(x, sr, minimum=140))
    if recognizer:
        import numpy as np
        stream = recognizer.create_stream()
        stream.accept_waveform(sr, np.asarray(x, dtype=np.float32)/32768)
        recognizer.decode_stream(stream)
        transcript = stream.result.text
        info.update(transcript=transcript, check_han=han(text) != han(transcript))
    return info


def generate(args):
    items = plan(args.script)
    if bool(args.reference) != bool(args.transcript):
        raise ValueError("provide reference audio and transcript together")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be distinct")
    model = None
    if args.asr:
        import sherpa_onnx
        model = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(args.asr), tokens=str(args.asr.with_name("tokens.txt")),
            language="zh", use_itn=False, num_threads=2)
    args.out.mkdir(parents=True, exist_ok=False)
    base = [args.engine, "-m", str(args.model), "-mm", str(args.projector),
            "--tts-lang", "zh", "--temp", str(args.temperature), "--top-k", "50",
            "--top-p", ".98", "-t", "4", "-tb", "4", "-c", "2048"]
    if args.reference:
        base.extend(["--tts-speaker-file", str(args.reference),
                     "--tts-speaker-text", args.transcript.read_text(encoding="utf-8").strip()])
    failures = 0
    with (args.out / "takes.jsonl").open("x", encoding="utf-8") as log:
        for row in items:
            spoken = row.get("spoken", row["text"])
            for seed in args.seeds:
                path = args.out / f"{row['id']}-{seed}.wav"
                result = dict(id=row["id"], seed=seed, spoken=spoken, file=path.name,
                              temperature=args.temperature, model=args.model.name,
                              projector=args.projector.name, reference=bool(args.reference))
                cmd = base + ["-p", spoken, "-s", str(seed), "-n",
                              str(max(150, 64 + len(spoken)*9)), "--output", str(path)]
                try:
                    job = subprocess.run(cmd, stdin=subprocess.DEVNULL, timeout=600)
                    if job.returncode:
                        raise RuntimeError(f"llama-tts returned {job.returncode}")
                    result.update(inspect(path, row["text"], model))
                except (ValueError, OSError, EOFError, RuntimeError,
                        subprocess.TimeoutExpired, wave.Error) as error:
                    result["error"] = type(error).__name__ if isinstance(
                        error, subprocess.TimeoutExpired) else str(error)
                    failures += 1
                log.write(json.dumps(result, ensure_ascii=False) + "\n")
                log.flush()
    if failures:
        raise SystemExit(f"{failures} failed takes. See takes.jsonl")


def stamp(samples, rate):
    sec, ms = divmod(round(1000 * samples / rate), 1000)
    return f"{sec//3600:02}:{sec//60%60:02}:{sec%60:02},{ms:03}"


def assemble(script, selection, out):
    items, takes = plan(script), rows(selection)
    if [x["id"] for x in items] != [x["id"] for x in takes]:
        raise ValueError("selection must cover the full script in order")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    subtitles, clock, rate = [], 0, None
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "book"
        stage.mkdir()
        with wave.open(str(stage / "book.wav"), "wb") as book:
            for i, (item, take) in enumerate(zip(items, takes), 1):
                path = selection.parent / take["audio"]
                x, sr = read_wav(path)
                if rate is None:
                    rate = sr
                    book.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                if rate != sr or not any(x):
                    raise ValueError(f"rate mismatch or silent WAV: {path.name}")
                start, end = stamp(clock, rate), stamp(clock + len(x), rate)
                subtitles.append(f"{i}\n{start} --> {end}\n{item['text']}\n\n")
                with wave.open(str(path), "rb") as part:
                    book.writeframesraw(part.readframes(len(x)))
                gap = round(item["gap_ms"]*rate/1000)
                book.writeframesraw(b"\0\0"*gap)
                clock += len(x) + gap
        (stage/"book.srt").write_text("".join(subtitles), encoding="utf-8")
        with wave.open(str(stage/"book.wav"), "rb") as book:
            if book.getnframes() != clock:
                raise RuntimeError("exported duration mismatch")
        stage.rename(out)
    return len(items), stamp(clock, rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="task", required=True)
    gen = subs.add_parser("generate")
    gen.add_argument("--engine", default="llama-tts")
    gen.add_argument("--model", required=True, type=Path)
    gen.add_argument("--projector", required=True, type=Path)
    gen.add_argument("--seeds", type=int, nargs="+", default=[57, 426, 844])
    gen.add_argument("--temperature", type=float, default=.82)
    gen.add_argument("--reference", type=Path)
    gen.add_argument("--transcript", type=Path)
    gen.add_argument("--asr", type=Path, help="local SenseVoice ONNX file beside tokens.txt")
    assemble_cmd = subs.add_parser("book")
    for action in (gen, assemble_cmd):
        action.add_argument("script", type=Path)
        action.add_argument("out", type=Path)
    assemble_cmd.add_argument("selection", type=Path)
    check = subs.add_parser("check")
    check.add_argument("script", type=Path)
    args = parser.parse_args()
    if args.task == "generate":
        generate(args)
    elif args.task == "book":
        print(*assemble(args.script, args.selection, args.out))
    else:
        print(len(plan(args.script)), "segments")


if __name__ == "__main__":
    main()
