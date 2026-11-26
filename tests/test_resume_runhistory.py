"""Exercise ID allocation across filtered-history loads using installed SMAC."""
import json
from pathlib import Path
import tempfile
import unittest
from ConfigSpace import Configuration, ConfigurationSpace, Float
from smac.runhistory import RunHistory
from lib.obriy_runhistory import preserve_configuration_id_sequence


class ResumeRunHistoryTests(unittest.TestCase):
    def test_sparse_ids_survive_resume_and_second_reload(self):
        cs = ConfigurationSpace([Float('x', (0.0, 1.0))])
        rh = RunHistory()
        configs = [Configuration(cs, {'x': x}) for x in (0.1, 0.2, 0.3)]
        for config in configs:
            rh.add(config, cost=config['x'])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'runhistory.json'
            rh.save(path)
            data = json.loads(path.read_text())
            data['data'] = [row for row in data['data'] if row['config_id'] != 2]
            del data['configs']['2']
            data['stats'] = {'submitted': 2, 'finished': 2, 'running': 0}
            path.write_text(json.dumps(data))
            for expected_id, value in ((4, 0.4), (5, 0.5)):
                restored = RunHistory()
                restored.load(path, cs)
                preserve_configuration_id_sequence(restored)
                config = Configuration(cs, {'x': value})
                restored.add(config, cost=value)
                self.assertEqual(restored.get_config_id(config), expected_id)
                self.assertEqual(restored.get_config(3), configs[2])
                self.assertEqual(restored.get_cost(configs[2]), 0.3)
                restored.save(path)

    def test_empty_history_starts_at_one(self):
        cs = ConfigurationSpace([Float('x', (0.0, 1.0))])
        rh = RunHistory()
        preserve_configuration_id_sequence(rh)
        config = Configuration(cs, {'x': 0.2})
        rh.add(config, cost=1.0)
        self.assertEqual(rh.get_config_id(config), 1)


if __name__ == '__main__':
    unittest.main()
