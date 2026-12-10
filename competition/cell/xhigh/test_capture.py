"""Offline regression checks for the private xhigh capture and its ledger link."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

from run import decode_completion, save_attempt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ledger"))
from watch import parse


class CaptureTest(unittest.TestCase):
    def test_token_boundaries(self):
        tokenizer = Mock()
        tokenizer.decode.side_effect = lambda ids, **kwargs: "".join(map(chr, ids))
        for tokens, cap, expected, answer, closed, truncated in [
            ([32, 233, 10, 8, 65, 9], 6, " é\n", "A", True, False),
            ([32, 233], 2, " é", "", False, True),
            ([32, 9], 3, " ", "", False, False),
            ([8, 65], 2, "", "A", True, True),
        ]:
            with self.subTest(tokens=tokens):
                record, text = decode_completion(tokenizer, tokens, 8, 9, cap)
                self.assertEqual((text, record["answer"], record["closed"], record["truncated"]),
                                 (expected, answer, closed, truncated))
                self.assertEqual(record["reasoning_tokens"], len(expected))
                tokenizer.decode.assert_any_call(tokens[:len(expected)], skip_special_tokens=False,
                                                 clean_up_tokenization_spaces=False)

    def test_atomic_pair_and_ledger_pointer(self):
        api = Mock()
        api.create_commit.return_value.oid = "a" * 40
        record = dict(id="sample", seed=11, cap=32, reasoning_tokens=4,
                      final_tokens=1, generated_tokens=7, closed=True, truncated=False,
                      answer="A")
        records = []
        text = " áβ\n"
        api.create_commit.side_effect = OSError("offline")
        with self.assertRaises(OSError):
            save_attempt(api, "evaluation", records, record, text)
        self.assertEqual(records, [])
        api.create_commit.side_effect = None
        for phase, index in [("evaluation", "xhigh"), ("calibration", "calibration")]:
            with self.subTest(phase=phase):
                event = save_attempt(api, phase, records, record, text)
                blob, manifest = api.create_commit.call_args.kwargs["operations"]
                self.assertEqual(blob.path_or_fileobj, text.encode())
                self.assertTrue(event["source"].endswith("/" + "a"*40 + "/" + blob.path_in_repo))
                self.assertEqual(manifest.path_in_repo, f"outputs/{index}.jsonl")
                rows = [json.loads(row) for row in manifest.path_or_fileobj.splitlines()]
                self.assertEqual(rows, records)
                self.assertEqual(rows[-1]["reasoning_sha256"], hashlib.sha256(text.encode()).hexdigest())
                kind, metadata = parse("CELL_EVENT " + json.dumps(event))
                self.assertEqual(kind, "generation")
                self.assertEqual(metadata["source"], event["source"])
                self.assertEqual(metadata["phase"], phase)
                self.assertNotIn(text, json.dumps(metadata, ensure_ascii=False))
                self.assertNotIn(text.encode(), manifest.path_or_fileobj)


if __name__ == "__main__":
    unittest.main()
