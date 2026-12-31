"""Build the IZ97_KO_MASK required for the M80 automatic routing experiment.
Use the 262144-row target GGUF. Each output byte is a 0/1 token flag.
Run with python3 M76-ko-mask.py model.gguf ko.bin
"""
from pathlib import Path
import hashlib
import re
import struct
import sys

def read_tokens(src):
    with src.open("rb") as f:
        def num(fmt):
            return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))[0]

        def string():
            size = num("Q")
            if size > 32_000_000:
                raise ValueError("unexpected GGUF string length")
            return f.read(size).decode("utf-8")

        def value(t, want=False):
            if t == 8:
                return string()
            if t == 9:
                elem, size = num("I"), num("Q")
                if size > 2_000_000 or elem == 9:
                    raise ValueError("unexpected metadata array")
                if want:
                    if elem != 8 or size != 262144:
                        raise ValueError("wrong token array")
                    return [string() for _ in range(size)]
                if elem == 8:
                    for _ in range(size):
                        f.seek(num("Q"), 1)
                else:
                    f.seek(size * struct.calcsize("<" + "BbHhIif?xxQqd"[elem]), 1)
            else:
                return num("BbHhIif?xxQqd"[t])

        if f.read(4) != b"GGUF" or num("I") not in (2, 3):
            raise ValueError("expected GGUF v2 or v3")
        num("Q")
        for _ in range(num("Q")):
            name, kind = string(), num("I")
            wanted = name == "tokenizer.ggml.tokens"
            data = value(kind, wanted)
            if wanted:
                return data
    raise ValueError("tokenizer not found")

def main():
    tokens = read_tokens(Path(sys.argv[1]))
    visible = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    extra = [i for i in range(256) if i not in visible]
    lookup = {chr(i): i for i in visible}
    lookup.update({chr(256+i): v for i,v in enumerate(extra)})
    syllable = re.compile("[\uac00-\ud7a3]")
    def contains_syllable(token):
        try:
            raw = bytes(lookup[c] for c in token)
        except KeyError:
            raw = token.encode("utf-8")
        return bool(syllable.search(raw.decode("utf-8", "ignore")))
    data = bytes(map(contains_syllable, tokens))
    if len(data) != 262144 or sum(data) != 4421:
        raise ValueError("model mismatch")
    digest = hashlib.sha256(data).hexdigest()
    if digest != "c02beaef1ab1bc513e6652dc512553547197395ce28c22d4cccbc30d3aac6a6e":
        raise ValueError("vocabulary order differs from the tested model")
    with Path(sys.argv[2]).open("xb") as dest:
        dest.write(data)
    print(len(data), sum(data), digest)

if __name__ == "__main__":
    main()
