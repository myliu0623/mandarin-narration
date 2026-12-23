"""Inspect quiet spans or relocate a confirmed quiet interval, with no resampling."""
import argparse
import json
import math
import sys
import wave
from array import array
from pathlib import Path


def read_wav(path):
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError("need mono 16-bit PCM WAV")
        rate = stream.getframerate()
        if rate % 200 or rate < 8000:
            raise ValueError("use a rate divisible by 200, e.g. 24000")
        samples = array("h", stream.readframes(stream.getnframes()))
        if len(samples) != stream.getnframes() or not samples:
            raise ValueError("empty or incomplete WAV")
    if sys.byteorder == "big":
        samples.byteswap()
    return samples, rate


def write_wav(path, samples, rate):
    if sys.byteorder == "big":
        samples = samples[:]
        samples.byteswap()
    with Path(path).open("xb") as handle, wave.open(handle, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())


def level(buf):
    power = sum(v * v for v in buf) / len(buf)
    return 10 * math.log10(max(power, 1e-6) / 32768**2)


def gaps(samples, rate, db=-38.0, minimum=60):
    """Return half-open millisecond ranges. A low RMS can also be a consonant."""
    width = rate // 200
    spans, start = [], None
    n = len(samples) // width
    for i in range(n + 1):
        if i < n and level(samples[i * width:(i + 1) * width]) < db:
            if start is None:
                start = i
        elif start is not None:
            if (i - start) * 5 >= minimum:
                spans.append([start * 5, i * 5])
            start = None
    return spans


def move(samples, rate, start, length, target, db=-38.0):
    """Move room tone. Both cut points and the insertion point use input time."""
    if any(v % 5 for v in (start, length, target)) or length <= 0:
        raise ValueError("positions and positive duration must be multiples of 5 ms")
    end = start + length
    if start - 10 <= target <= end + 10:
        raise ValueError("destination must be separate from the source")
    if not -100 <= db <= -30:
        raise ValueError("use a quiet threshold between -100 and -30 dBFS")
    quiet = gaps(samples, rate, db, 5)
    for left, right in ((start, end), (target, target)):
        if not any(a <= left - 10 and right + 10 <= b for a, b in quiet):
            raise ValueError("edit outside a quiet region or less than 10 ms margin")
    a, b, dest = (v * rate // 1000 for v in (start, end, target))
    room = samples[a:b]
    if dest < a:
        return samples[:dest] + room + samples[dest:a] + samples[b:]
    return samples[:a] + samples[b:dest] + room + samples[dest:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--db", type=float, default=-38)
    parser.add_argument("--minimum", type=int, default=60)
    parser.add_argument("--move", type=int, nargs=3, metavar=("START_MS", "LENGTH_MS", "TO_MS"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.move) != bool(args.out):
        parser.error("specify --move and --out together")
    samples, rate = read_wav(args.wav)
    if args.move:
        samples = move(samples, rate, *args.move, db=args.db)
        write_wav(args.out, samples, rate)
    print(json.dumps(dict(rate=rate, frames=len(samples), quiet_ms=gaps(
        samples, rate, args.db, args.minimum))))


if __name__ == "__main__":
    main()
