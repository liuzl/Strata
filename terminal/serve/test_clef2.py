"""CPU checks for the single-record Clef pipe and SystemOne response."""

import contextlib
import io
import json
import unittest
from unittest import mock

if __package__:
    from . import clef2
else:
    import clef2


class Tokens:
    def encode(self, value, parse_special):
        assert parse_special
        return list(value)


class ClefTest(unittest.TestCase):
    def setUp(self):
        self.req = dict(
            model="clef-2-strata",
            state="中文",
            questions={
                "act": dict(type="choice", criteria={"z": "last", "a": "first"}),
                "ok": dict(type="noul"),
                "level": dict(type="score", criteria=["low", "high"]),
            },
        )

    def test_expert_cache_limit_before_start(self):
        argv = "clef2 --engine e --hf h --pack p --trunk t --ple g --profile f --expert-cache".split()
        for slots in ("0", "-1", "10241", "1.5"):
            with mock.patch("sys.argv", argv + [slots]), contextlib.redirect_stderr(
                io.StringIO()
            ):
                with self.assertRaises(SystemExit) as error:
                    clef2.main()
                self.assertEqual(error.exception.code, 2)

    def test_wire(self):
        ids, meta, fields = clef2.encode(self.req, Tokens())
        self.assertEqual(meta[:2], [6, 3])
        self.assertEqual(fields["act"], ["a", "z"])
        last = 0
        for i, key in enumerate(fields):
            kind, a, b, count, c, d, e, f = meta[2 + i * 8 : 10 + i * 8]
            self.assertEqual((kind, count), ([1, 0, 2][i], 2))
            self.assertTrue(last < a < b < c < d < e < f < len(ids))
            self.assertEqual("".join(ids[a:b]), key)
            for x, y, label in ((c, d, fields[key][0]), (e, f, fields[key][1])):
                self.assertEqual(json.loads("".join(ids[x:y]))["option_id"], label)
            last = f
        self.assertTrue("".join(ids).endswith("JOINT SCHEMA DECISIONS:"))

    def test_answers(self):
        ids, _, fields = clef2.encode(self.req, Tokens())
        out = clef2.response(self.req, fields, [0, 0, 9999, -9999, 0, 0], len(ids))
        self.assertEqual(out["usage"], dict(input_tokens=len(ids), output_tokens=0))
        self.assertEqual(out["answers"]["act"]["choice"], "z")
        self.assertEqual(out["answers"]["act"]["confidence"], 0.5)
        self.assertEqual(out["answers"]["ok"]["noul"], 1)
        self.assertEqual(out["answers"]["level"]["score"], 0.5)
        for scores in ([0] * 5, [0] * 7, [float("nan")] * 6):
            with self.assertRaises(RuntimeError):
                clef2.response(self.req, fields, scores, len(ids))

    def test_reject(self):
        for patch in (
            dict(model="other"),
            dict(state="x" * 2049),
            dict(questions={}),
            dict(images=[]),
            dict(questions={"x": dict(type="score", criteria=[1])}),
        ):
            with self.assertRaises(ValueError):
                clef2.encode({**self.req, **patch}, Tokens())
        with self.assertRaises(ValueError):
            json.loads('{"a":1,"a":2}', object_pairs_hook=clef2.unique)
