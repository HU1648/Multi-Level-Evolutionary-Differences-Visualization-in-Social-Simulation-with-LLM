import json
import unittest
from pathlib import Path
from analysis import validate,macro,compare,windows

class TestKnownFixture(unittest.TestCase):
    def test_known_difference(self):
        d=json.loads(Path('data/demo.json').read_text(encoding='utf-8')); s,e=validate(d)
        self.assertEqual(len(s),30); self.assertEqual(len(e),8)
        p=compare(s,d['runs']).iloc[0]; self.assertEqual(p.macro_distance,0); self.assertGreater(p.agent_state_distance,0)
        self.assertEqual(windows(s,d['runs'],'demo_A','demo_B').iloc[0]['start'],2)
        self.assertEqual(macro(s).query("run_id == 'demo_A' and time_step == 2").iloc[0].support,1/3)
    def test_duplicate_rejected(self):
        d=json.loads(Path('data/demo.json').read_text(encoding='utf-8')); d['states'].append(d['states'][0])
        with self.assertRaises(ValueError): validate(d)

if __name__=='__main__': unittest.main()
