"""Loopback, serial SystemOne text endpoint for the optional Clef-2 engine."""

import sys
if sys.platform == "win32":
    # Use the same WMI guard as the other Terminal entry points.
    sys.modules["_wmi"] = None

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer

MODELS = ("clef-2-strata", "clef-2")
DEFAULTS = {
    "true": "The proposition is true or the answer is yes.",
    "false": "The proposition is false or the answer is no.",
}


def require(condition):
    if not condition:
        raise ValueError("invalid SystemOne request")


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def encode(req, tokenizer):
    require(isinstance(req, dict) and set(req) == {"model", "questions", "state"})
    qs = req["questions"]
    require(req["model"] in MODELS and isinstance(req["state"], (dict, str, list)))
    require(isinstance(qs, dict) and 1 <= len(qs) <= 64)
    ids, meta, fields = [], [len(qs)], {}
    count = 0

    def push(value, span=False):
        start = len(ids)
        text = (
            value
            if isinstance(value, str)
            else json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        ids.extend(tokenizer.encode(text, parse_special=True))
        require(len(ids) <= 2048)
        if span:
            require(len(ids) > start)
            meta.extend((start, len(ids)))

    push(
        "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. "
        "Each answer must be exactly one of that field's allowed options.<|im_end|>\n<|im_start|>user\nSTATE:\n"
    )
    push(req["state"])
    push("\n\nSCHEMA FIELDS:\n")
    for i, (name, q) in enumerate(qs.items(), 1):
        require(
            name
            and isinstance(q, dict)
            and not set(q) - {"type", "criteria", "instructions"}
        )
        kind, criteria, ins = q.get("type"), q.get("criteria"), q.get("instructions")
        require(ins is None or isinstance(ins, (str, list, dict)))
        if kind == "noul":
            require(
                criteria is None
                or isinstance(criteria, dict)
                and not criteria.keys() - DEFAULTS.keys()
            )
            options = {**DEFAULTS, **(criteria or {})}
        elif kind == "choice":
            require(isinstance(criteria, dict) and "" not in criteria)
            options = dict(sorted(criteria.items()))
        else:
            require(kind == "score" and isinstance(criteria, list))
            options = {str(j): x for j, x in enumerate(criteria)}
        count += len(options)
        require(2 <= len(options) <= 255 and count <= 1024)
        fields[name] = list(options)
        meta.append(("noul", "choice", "score").index(kind))
        push(f"\nFIELD {i}\nID: {name}\nTYPE: {kind}\nINSTRUCTION: ")
        push(name if ins is None or ins == "" else ins, True)
        push("\nALLOWED OPTIONS:\n")
        meta.append(len(options))
        for j, (key, desc) in enumerate(options.items(), 1):
            push(f"OPTION {j}: ")
            item = {"option_id": key}
            if desc is not None:
                item["description"] = desc
            push(item, True)
            push("\n")
        push("END FIELD\n")
    push(
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
    )
    return ids, [count, *meta], fields


def response(req, fields, logits, n):
    if len(logits) != sum(map(len, fields.values())) or not all(
        map(math.isfinite, logits)
    ):
        raise RuntimeError("invalid engine scores")
    answers, offset = {}, 0
    for name, keys in fields.items():
        q = req["questions"][name]
        kind = q["type"]
        group = logits[offset : offset + len(keys)]
        offset += len(keys)
        best = max(group)
        weights = [math.exp(x - best) for x in group]
        total = sum(weights)
        p = dict(zip(keys, (x / total for x in weights)))
        if kind == "noul":
            answers[name] = dict(type=kind, noul=round(p["true"], 4))
            continue
        confidence = max(p.values())
        if req["model"] == "clef-2":  # Sparkles Workers alias
            confidence = max(
                0.0, (len(p) * sum(x * x for x in p.values()) - 1) / (len(p) - 1)
            )
        ans = dict(
            type=kind,
            confidence=round(confidence, 4),
            probabilities={k: round(x, 4) for k, x in p.items()},
        )
        if kind == "choice":
            ans["choice"] = max(q["criteria"], key=p.get)
        else:
            ans["score"] = round(sum(i * p[k] for i, k in enumerate(keys)), 4)
            ans["legend"] = dict(zip(keys, q["criteria"]))
        answers[name] = ans
    return dict(
        model=req["model"], answers=answers, usage=dict(input_tokens=n, output_tokens=0)
    )


def read_until(engine, prefix):
    for line in engine.stdout:
        if line.startswith("ERR"):
            break
        if line.startswith(prefix):
            return line.split()
    raise RuntimeError("engine failed")


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def send_json(self, code, data):
        body = json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/v1/systemone":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            require(0 < size <= 65536 and "Transfer-Encoding" not in self.headers)
            raw = self.rfile.read(size)
            require(len(raw) == size)
            req = json.loads(raw.decode(), object_pairs_hook=unique)
            json.dumps(req, ensure_ascii=False, allow_nan=False).encode()
            ids, meta, fields = encode(req, self.server.tokenizer)
        except (ValueError, RecursionError, OverflowError):
            return self.send_json(400, {"error": "invalid schema or context"})
        engine = self.server.engine
        try:
            engine.stdin.write(
                "CLEF "
                + ",".join(map(str, meta))
                + " "
                + ",".join(map(str, ids))
                + "\n"
            )
            engine.stdin.flush()
            line = read_until(engine, "CLEF ")
            if len(line) < 2 or int(line[1]) != len(ids):
                raise RuntimeError("incomplete prefill")
            result = response(req, fields, list(map(float, line[2:])), len(ids))
        except (OSError, RuntimeError, ValueError):
            return self.send_json(503, {"error": "scoring failed"})
        self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--hf", required=True)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--trunk", required=True)
    parser.add_argument("--ple", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--port", type=int, default=18112)
    parser.add_argument("--expert-cache", type=int, default=1536, help="GPU expert slots (1-10240)")
    args = parser.parse_args()
    if not 1 <= args.expert_cache <= 10240:
        parser.error("--expert-cache must be between 1 and 10240")
    terminal = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(terminal), str(terminal / "tools")]
    from strata_control.childenv import quiet_crash_env
    from strata_tokenizer import Tokenizer

    cmd = [
        args.engine,
        "--serve",
        "--pack",
        args.pack,
        "--native",
        args.trunk,
        "--native-dense-gguf",
        args.trunk,
        "--ple-gguf",
        args.ple,
        "--expert-profile",
        args.profile,
        "--expert-cache",
        str(args.expert_cache),
        "--ssd-experts",
        "--ple-io",
        "mmap",
        "--gpu",
        "0",
        "--kv",
        "int8",
        "--max-context",
        "2056",
        "--prefill",
        "512",
        "--prompt-cache",
        "0",
        "--spec",
        "2",
    ]
    env = dict(
        os.environ,
        STRATA_CLEF_HF=args.hf,
        STRATA_PREFILL_CPU_SHARE="0",
        STRATA_HC_Q8="0",
    )
    env.pop("STRATA_PREFILL_DUMP_R_ALL", None)
    env.pop("STRATA_PREFILL_DUMP_R", None)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.timeout = 1
        server.tokenizer = Tokenizer.from_gguf(Path(args.trunk))
        with subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=quiet_crash_env(env)
        ) as engine:
            server.engine = engine
            try:
                read_until(engine, "READY")
                print("READY", flush=True)
                while engine.poll() is None:
                    server.handle_request()
            finally:
                engine.terminate()


if __name__ == "__main__":
    main()
