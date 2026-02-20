import csv
import json
import os
import tempfile
import unittest

from transformers.pipelines.base import CsvPipelineDataFormat, JsonPipelineDataFormat, PipelineDataFormat


class DataFormatSaveTest(unittest.TestCase):
    def test_csv_save_creates_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.csv")
            inp = os.path.join(tmp, "in.csv")
            with open(inp, "w") as f:
                f.write("text\nhello\n")
            fmt = CsvPipelineDataFormat(out, inp, "text")
            fmt.save([{"label": "POS", "score": 0.9}])
            self.assertTrue(os.path.exists(out))
            with open(out) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["label"], "POS")

    def test_json_save_creates_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.json")
            inp = os.path.join(tmp, "in.json")
            with open(inp, "w") as f:
                json.dump([{"text": "hello"}], f)
            fmt = JsonPipelineDataFormat(out, inp, "text")
            fmt.save({"result": "ok"})
            self.assertTrue(os.path.exists(out))
            with open(out) as f:
                data = json.load(f)
            self.assertEqual(data["result"], "ok")

    def test_save_binary_creates_pickle(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.csv")
            inp = os.path.join(tmp, "in.csv")
            with open(inp, "w") as f:
                f.write("text\nhello\n")
            fmt = CsvPipelineDataFormat(out, inp, "text")
            path = fmt.save_binary({"data": [1, 2, 3]})
            self.assertTrue(os.path.exists(path))
            self.assertTrue(path.endswith(".pickle"))

    def test_from_str_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.json")
            inp = os.path.join(tmp, "in.json")
            with open(inp, "w") as f:
                json.dump([{"text": "hello"}], f)
            fmt = PipelineDataFormat.from_str("json", out, inp, "text")
            self.assertIsInstance(fmt, JsonPipelineDataFormat)

    def test_from_str_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.csv")
            inp = os.path.join(tmp, "in.csv")
            with open(inp, "w") as f:
                f.write("text\nhello\n")
            fmt = PipelineDataFormat.from_str("csv", out, inp, "text")
            self.assertIsInstance(fmt, CsvPipelineDataFormat)

    def test_from_str_invalid_raises(self):
        with self.assertRaises(KeyError):
            PipelineDataFormat.from_str("xml", None, None, None)
