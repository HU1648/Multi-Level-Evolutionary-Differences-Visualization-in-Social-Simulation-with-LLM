import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock

from analysis import compare, macro, validate, windows
from simulate import MODEL, interpret, request, run_once, save


def answer(text, finish="stop", model=MODEL):
    return Obj(id="mock",model=model,usage=Obj(prompt_tokens=20,completion_tokens=10),
               choices=[Obj(finish_reason=finish,message=Obj(content=text))])


class CaptureTests(unittest.TestCase):
    def collect(self, responses):
        client=Mock()
        client.chat.completions.create.side_effect=responses
        with tempfile.TemporaryDirectory() as tmp:
            data=run_once(client,Path(tmp),3,2,1,6000)
            saved=json.loads(next(Path(tmp).glob("*/run.json")).read_text(encoding="utf8"))
        self.assertEqual(data,saved)
        return data,client

    def test_empty_not_delivered(self):
        data,client=self.collect([answer("")])
        self.assertEqual(client.chat.completions.create.call_count,1)
        self.assertFalse(data["events"][0]["valid"])
        self.assertFalse(data["runs"][0]["complete"])
        validate(data)

    def test_bad_label_and_cutoff(self):
        for text,finish,reason in [("{","length","length_truncated"),("{","stop","schema_invalid"),
                ('{"opinion":true,"reply":"ok"}',"stop","label_invalid"),('{"opinion":0,"reply":" "}',"stop","schema_invalid")]:
            data,_=self.collect([answer("message"),answer(text,finish)])
            self.assertEqual(data["events"][0]["error"],reason)
            s,_=validate(data)
            self.assertEqual(macro(s).iloc[-1].valid_n,2)

    def test_model_guard(self):
        c=Mock()
        with self.assertRaises(ValueError):
            request(c,"other","speaker","",{})
        c.chat.completions.create.assert_not_called()
        data,_=self.collect([answer("ok",model="other")])
        self.assertEqual(data["events"][0]["error"],"model_mismatch")

    def test_usage_and_transport(self):
        value=answer("ok")
        value.usage=None
        for response,reason in [(value,"usage_unknown"),(TimeoutError(),"transport_error")]:
            data,_=self.collect([response])
            self.assertEqual(data["events"][0]["error"],reason)
            self.assertIsNone(data["runs"][0]["input_tokens"])

    def test_valid_and_linked(self):
        data,_=self.collect([answer("msg"),answer('{"opinion":1,"reply":"同意"}')]*2)
        s,_=validate(data)
        self.assertEqual(set(s.attrs["quality"].values()),{"合格"})
        data["events"][0]["after"]=-1
        with self.assertRaises(ValueError):
            validate(data)

    def test_interrupt_keeps_checkpoint(self):
        client=Mock()
        client.chat.completions.create.side_effect=KeyboardInterrupt()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(KeyboardInterrupt):
                run_once(client,Path(tmp),3,2,1,6000)
            path=next(Path(tmp).glob("*/run.json"))
            data=json.loads(path.read_text(encoding="utf8"))
            self.assertFalse(data["runs"][0]["flow_finished"])
            self.assertEqual(data["runs"][0]["requests"][0]["status"],"in_flight")
            self.assertNotEqual(next(iter(validate(data)[0].attrs["quality"].values())),"合格")


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.data=json.loads(Path("data/demo.json").read_text(encoding="utf8"))

    def test_config_exclusions(self):
        for key,val in [("model","other"),("prompt_version","v3"),("scenario","别的话题")]:
            d=copy.deepcopy(self.data)
            d["runs"][0][key]=val
            self.assertTrue(compare(validate(d)[0],d["runs"]).empty)
        self.data["runs"][0]["agents"][0]["persona"]="另一人"
        self.assertTrue(compare(validate(self.data)[0],self.data["runs"]).empty)

    def test_shorter_and_missing(self):
        d=self.data
        d["runs"][0]["steps"]=3
        for name in ("states","events"):
            d[name]=[row for row in d[name] if row["run_id"]!="demo_A" or row["time_step"]<4]
        self.assertTrue(compare(validate(d)[0],d["runs"]).empty)
        for row in d["states"]:
            if row["run_id"]=="demo_A" and row["agent_id"]=="C" and row["time_step"]==3:
                row["opinion"]=None
        d["events"][2]["after"]=None
        s,_=validate(d)
        self.assertLess(macro(s).coverage.min(),1)
        with self.assertRaises(ValueError):
            windows(s,d["runs"],"demo_A","demo_B")

    def test_change_vs_persistence(self):
        s,_=validate(self.data)
        table=windows(s,self.data["runs"],"demo_A","demo_B",1).set_index("start")
        self.assertGreater(table.loc[2,"change"],0)
        self.assertEqual(table.loc[3,"change"],0)
        self.assertEqual(table.loc[2,"micro"],table.loc[3,"micro"])
