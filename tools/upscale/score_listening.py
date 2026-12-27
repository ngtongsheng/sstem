"""Scores the line the listening page copies, against the sealed key.

A model passes when the listener chose its version in at least 8 of its 10 pairs. Writes `listening.json`.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from listening import KEY, MODELS
from paths import UPSCALE

RESULT = UPSCALE / "listening.json"
PASS_AT = 8
LINE = re.compile(r"upscale-ab v1 ([0-9a-f]{8}) ((?:\d+[AB] ?)+)")


def score(line: str, key: bytes) -> dict:
    """{sha256, line, models: {model: {chosen, of, passed}}}; ValueError on a line that does not fit the key."""
    match = LINE.fullmatch(line.strip())
    if not match:
        raise ValueError("not an answer line: expected 'upscale-ab v1 <8 hex> 1A 2B ...'")
    sha256 = hashlib.sha256(key).hexdigest()
    if match[1] != sha256[:8]:
        raise ValueError(f"the line belongs to key {match[1]}, this key is {sha256[:8]}")
    pairs = json.loads(key)["pairs"]
    given = [(int(answer[:-1]), answer[-1].lower()) for answer in match[2].split()]
    answers = dict(given)
    if len(given) != len(pairs) or set(answers) != {pair["pair"] for pair in pairs}:
        raise ValueError(f"need one answer for each of the {len(pairs)} pairs, got {len(given)}")
    models = {}
    for model in MODELS:
        own = [pair for pair in pairs if pair["model"] == model]
        chosen = sum(answers[pair["pair"]] == pair["upscaled"] for pair in own)
        models[model] = {"chosen": chosen, "of": len(own), "passed": chosen >= PASS_AT}
    return {"sha256": sha256, "line": line.strip(), "models": models}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("line")
    parser.add_argument("--key", type=Path, default=KEY)
    parser.add_argument("--result", type=Path, default=RESULT)
    arguments = parser.parse_args()
    try:
        result = score(arguments.line, arguments.key.read_bytes())
    except ValueError as error:
        sys.exit(str(error))
    arguments.result.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"key sha256 {result['sha256']}")
    for model, count in result["models"].items():
        verdict = "pass" if count["passed"] else "fail"
        print(f"{model}: {count['chosen']} of {count['of']}, {verdict} (pass at {PASS_AT})")


if __name__ == "__main__":
    main()
