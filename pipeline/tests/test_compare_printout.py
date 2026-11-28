import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import compare_printout  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "compare_printout"


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = compare_printout.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


def rec(name, type_, value, **extra):
    return {"name": name, "type": type_, "value": value, **extra}


class CompareTest(unittest.TestCase):
    def test_match_within_tolerance(self):
        code, out, _ = run(FIX / "expected.json", FIX / "actual_match.json")
        self.assertEqual(code, 0, out)
        self.assertIn("5 record(s) match", out)

    def test_every_difference_reported(self):
        code, out, _ = run(FIX / "expected.json", FIX / "actual_diff.json")
        self.assertEqual(code, 1)
        self.assertIn("q.shape: expected [1, 12, 8, 64], actual [1, 12, 8, 32]", out)
        self.assertIn("att[0,0,-1,:][1]: expected 0.2345, actual 0.2399", out)
        self.assertIn("wei[0]: shape differs: expected [2, 2], actual [1, 2]", out)
        self.assertIn("tokens: expected", out)
        self.assertIn("n_params: type differs", out)
        self.assertIn("extra: extra record in actual", out)

    def test_missing_record(self):
        exp = {"a": rec("a", "int", 1), "b": rec("b", "int", 2)}
        act = {"a": rec("a", "int", 1)}
        self.assertEqual(compare_printout.compare(exp, act), ["b: missing in actual"])

    def test_int_must_be_exact(self):
        exp = {"n": rec("n", "int", 10)}
        self.assertEqual(compare_printout.compare(exp, {"n": rec("n", "int", 10)}), [])
        self.assertEqual(len(compare_printout.compare(exp, {"n": rec("n", "int", 11)})), 1)
        self.assertEqual(len(compare_printout.compare(exp, {"n": rec("n", "int", 10.0)})), 1)

    def test_floats_rounded_to_decimals_then_atol(self):
        exp = {"x": rec("x", "floats", [0.12344], decimals=4)}
        # 0.12344 and 0.12336 both round to 0.1234
        self.assertEqual(compare_printout.compare(exp, {"x": rec("x", "floats", [0.12336], decimals=4)}), [])
        # one unit in the last place is still within the default atol 1e-4
        self.assertEqual(compare_printout.compare(exp, {"x": rec("x", "floats", [0.1235], decimals=4)}), [])
        # two units is not
        self.assertEqual(len(compare_printout.compare(exp, {"x": rec("x", "floats", [0.1236], decimals=4)})), 1)
        # unless atol is widened
        self.assertEqual(compare_printout.compare(exp, {"x": rec("x", "floats", [0.1236], decimals=4)}, atol=1e-3), [])

    def test_nested_floats_index_reported(self):
        exp = {"m": rec("m", "floats", [[0.5, 0.5], [0.25, 0.75]], decimals=2)}
        act = {"m": rec("m", "floats", [[0.5, 0.5], [0.25, 0.70]], decimals=2)}
        diffs = compare_printout.compare(exp, act)
        self.assertEqual(len(diffs), 1)
        self.assertTrue(diffs[0].startswith("m[1][1]:"), diffs)

    def test_scalar_float_and_structure_mismatch(self):
        exp = {"s": rec("s", "floats", 1.5, decimals=1)}
        self.assertEqual(compare_printout.compare(exp, {"s": rec("s", "floats", 1.5, decimals=1)}), [])
        self.assertIn("shape differs", compare_printout.compare(exp, {"s": rec("s", "floats", [1.5], decimals=1)})[0])

    def test_nan_handling(self):
        exp = {"s": rec("s", "floats", [float("nan")], decimals=2)}
        self.assertEqual(compare_printout.compare(exp, {"s": rec("s", "floats", [float("nan")], decimals=2)}), [])
        self.assertEqual(len(compare_printout.compare(exp, {"s": rec("s", "floats", [0.0], decimals=2)})), 1)

    def test_atol_flag(self):
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "a.json"
            b = Path(d) / "b.json"
            a.write_text(json.dumps({"version": 1, "records": [rec("x", "floats", [0.10], decimals=2)]}))
            b.write_text(json.dumps({"version": 1, "records": [rec("x", "floats", [0.13], decimals=2)]}))
            self.assertEqual(run(a, b)[0], 1)
            self.assertEqual(run(a, b, "--atol", "0.05")[0], 0)

    def test_input_errors_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            good = FIX / "expected.json"
            bad_json = Path(d) / "bad.json"
            bad_json.write_text("{not json")
            wrong_version = Path(d) / "v2.json"
            wrong_version.write_text(json.dumps({"version": 2, "records": []}))
            no_decimals = Path(d) / "nd.json"
            no_decimals.write_text(json.dumps({"version": 1, "records": [rec("x", "floats", [1.0])]}))
            dup = Path(d) / "dup.json"
            dup.write_text(json.dumps({"version": 1, "records": [rec("x", "int", 1), rec("x", "int", 1)]}))
            unknown = Path(d) / "unknown.json"
            unknown.write_text(json.dumps({"version": 1, "records": [rec("x", "tensor", 1)]}))
            for p in (bad_json, wrong_version, no_decimals, dup, unknown, Path(d) / "missing.json"):
                code, _, err = run(good, p)
                self.assertEqual(code, 2, p.name)
                self.assertIn("error:", err)


class ExtraTypesTest(unittest.TestCase):
    """ints, float, 2D floats and the ignored meta object."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, records, meta=None):
        doc = {"version": 1, "records": records}
        if meta is not None:
            doc["meta"] = meta
        path = self.dir / name
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path

    def test_ints_exact(self):
        exp = {"token_ids": rec("token_ids", "ints", [15496, 995, 0])}
        self.assertEqual(compare_printout.compare(exp, {"token_ids": rec("token_ids", "ints", [15496, 995, 0])}), [])
        diffs = compare_printout.compare(exp, {"token_ids": rec("token_ids", "ints", [15496, 996, 0])})
        self.assertEqual(len(diffs), 1)
        self.assertIn("token_ids", diffs[0])
        self.assertEqual(len(compare_printout.compare(exp, {"token_ids": rec("token_ids", "ints", [15496, 995])})), 1)

    def test_ints_2d_elementwise(self):
        exp = {"m": rec("m", "ints", [[58, 64], [139, 154]])}
        self.assertEqual(compare_printout.compare(exp, {"m": rec("m", "ints", [[58, 64], [139, 154]])}), [])
        diffs = compare_printout.compare(exp, {"m": rec("m", "ints", [[58, 64], [139, 155]])})
        self.assertEqual(diffs, ["m[1][1]: expected 154, actual 155"])
        diffs = compare_printout.compare(exp, {"m": rec("m", "ints", [[58, 64, 0], [139, 154, 0]])})
        self.assertEqual(diffs, ["m: shape differs: expected [2, 2], actual [2, 3]"])
        diffs = compare_printout.compare(exp, {"m": rec("m", "ints", [58, 64, 139, 154])})
        self.assertEqual(diffs, ["m: shape differs: expected [2, 2], actual [4]"])
        diffs = compare_printout.compare(exp, {"m": rec("m", "ints", [[58, 64], [139]])})
        self.assertEqual(diffs, ["m: shape differs: expected [2, 2], actual ragged"])

    def test_ints_2d_via_cli_and_validation(self):
        a = self.write("a.json", [rec("m", "ints", [[1, 2], [3, 4]])])
        b = self.write("b.json", [rec("m", "ints", [[1, 2], [3, 5]])])
        code, out, _ = run(a, b)
        self.assertEqual(code, 1)
        self.assertIn("m[1][1]: expected 4, actual 5", out)
        bad = self.write("bad.json", [rec("m", "ints", [[1, 2.0]])])
        self.assertEqual(run(bad, bad)[0], 2)

    def test_ints_rejects_floats_in_input(self):
        a = self.write("a.json", [rec("ids", "ints", [1, 2.0])])
        code, _, err = run(a, a)
        self.assertEqual(code, 2)
        self.assertIn("list of integers", err)

    def test_float_scalar(self):
        exp = {"loss": rec("loss", "float", 10.82314, decimals=4)}
        self.assertEqual(compare_printout.compare(exp, {"loss": rec("loss", "float", 10.82306, decimals=4)}), [])
        self.assertEqual(compare_printout.compare(exp, {"loss": rec("loss", "float", 10.8232, decimals=4)}), [])
        diffs = compare_printout.compare(exp, {"loss": rec("loss", "float", 10.8240, decimals=4)})
        self.assertEqual(len(diffs), 1)
        self.assertIn("loss: expected 10.8231, actual 10.8240", diffs[0])

    def test_float_scalar_atol_flag(self):
        a = self.write("a.json", [rec("loss", "float", 1.0, decimals=2)])
        b = self.write("b.json", [rec("loss", "float", 1.03, decimals=2)])
        self.assertEqual(run(a, b)[0], 1)
        self.assertEqual(run(a, b, "--atol", "0.05")[0], 0)

    def test_float_requires_decimals_and_scalar(self):
        a = self.write("a.json", [rec("loss", "float", 1.0)])
        self.assertEqual(run(a, a)[0], 2)
        b = self.write("b.json", [rec("loss", "float", [1.0], decimals=2)])
        self.assertEqual(run(b, b)[0], 2)

    def test_floats_2d_matrix(self):
        matrix = [[round((i * 10 + j) / 100, 4) for j in range(10)] for i in range(10)]
        exp = {"att": rec("att", "floats", matrix, decimals=4)}
        same = [[v + 0.00004 for v in row] for row in matrix]
        self.assertEqual(compare_printout.compare(exp, {"att": rec("att", "floats", same, decimals=4)}), [])
        off = [row[:] for row in matrix]
        off[3][7] += 0.01
        diffs = compare_printout.compare(exp, {"att": rec("att", "floats", off, decimals=4)})
        self.assertEqual(len(diffs), 1)
        self.assertTrue(diffs[0].startswith("att[3][7]:"), diffs[0])

    def test_floats_2d_shape_mismatch(self):
        exp = {"att": rec("att", "floats", [[0.1] * 10 for _ in range(10)], decimals=4)}
        act = {"att": rec("att", "floats", [[0.1] * 9 for _ in range(10)], decimals=4)}
        self.assertEqual(compare_printout.compare(exp, act), ["att: shape differs: expected [10, 10], actual [10, 9]"])
        act = {"att": rec("att", "floats", [0.1] * 100, decimals=4)}
        self.assertEqual(compare_printout.compare(exp, act), ["att: shape differs: expected [10, 10], actual [100]"])

    def test_nested_shape(self):
        self.assertEqual(compare_printout.nested_shape([[1, 2], [3, 4], [5, 6]]), [3, 2])
        self.assertEqual(compare_printout.nested_shape(1.0), [])
        self.assertIsNone(compare_printout.nested_shape([[1, 2], [3]]))

    def test_atol_must_be_finite_and_non_negative(self):
        a = self.write("a.json", [rec("loss", "float", 1.0, decimals=2)])
        b = self.write("b.json", [rec("loss", "float", 9.0, decimals=2)])
        for bad in ("nan", "inf", "-1"):
            self.assertEqual(run(a, b, "--atol", bad)[0], 2, bad)

    def test_meta_ignored(self):
        records = [rec("token_ids", "ints", [1, 2]), rec("loss", "float", 0.5, decimals=3)]
        a = self.write("a.json", records, meta={"torch": "2.5.1", "nanogpt_commit": "abc123"})
        b = self.write("b.json", records, meta={"torch": "2.6.0", "nanogpt_commit": "def456"})
        c = self.write("c.json", records)
        self.assertEqual(run(a, b)[0], 0)
        self.assertEqual(run(a, c)[0], 0)


if __name__ == "__main__":
    unittest.main()
