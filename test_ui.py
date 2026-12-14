import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class InterfaceTests(unittest.TestCase):
    def test_fixture_window_links_events(self):
        at=AppTest.from_file("app.py",default_timeout=40).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        at.selectbox[1].set_value((2,3)).run()
        at.selectbox[-2].set_value("A").run()
        at.selectbox[-1].set_value("demo_A-2").run()
        self.assertFalse(at.exception)
        self.assertIn("demo_A-2",at.json[0].value)
        self.assertIn("synthetic_fixture",at.json[0].value)
        self.assertNotIn("demo_A-1",at.selectbox[-1].options)

    def test_history_single_if_present(self):
        rid="real_a5c9e85799fb4b0c9098bd3c64534a9a"
        if not (Path("results")/rid/"run.json").exists():
            self.skipTest("本地历史真实样例未提供")
        at=AppTest.from_file("app.py",default_timeout=40).run()
        at.multiselect[0].set_value([rid]).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertAlmostEqual(at.dataframe[1].value.coverage.min(),2/3)
        at.selectbox[-1].set_value(rid+"-2").run()
        self.assertIn("parse_failed",at.json[0].value)

    def test_real_pair_if_present(self):
        import json
        candidates=[]
        for p in sorted(Path("results").glob("real_*/run.json")):
            r=json.loads(p.read_text(encoding="utf8"))["runs"][0]
            if r.get("eligible") and r.get("steps")==20:
                candidates.append(r["run_id"])
        if len(candidates)<2:
            self.skipTest("需要同组的两次合格真实运行")
        at=AppTest.from_file("app.py",default_timeout=40).run()
        at.multiselect[0].set_value(candidates[:2]).run()
        self.assertFalse(at.error)
        self.assertFalse(at.exception)
        self.assertEqual(at.dataframe[1].value.coverage.min(),1)
        at.selectbox[1].set_value((2,3)).run()
        event=at.selectbox[-1].options[-1]
        at.selectbox[-1].set_value(event).run()
        self.assertIn("model_self_report",at.json[0].value)
