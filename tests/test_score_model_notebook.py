"""Notebook scoring reuses observations while respecting each model's fidelity."""
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import score_model


NOTEBOOK = Path(__file__).resolve().parents[1] / 'scripts/post-processing/score_model.ipynb'


class ScoreModelNotebookTests(unittest.TestCase):
    def setUp(self):
        self.cells = {cell['id']: ''.join(cell['source'])
                      for cell in json.loads(NOTEBOOK.read_text())['cells']
                      if cell['cell_type'] == 'code'}
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / 'model'
        self.model.mkdir()
        (self.model / 'model.para').write_text('original parameters\n')
        self.parameters = dict(disk_pa='37', zone_1_Rc='40', grid_nx='1000',
                               grid_ny='1000', grid_size='800', distance_pc='1220')
        self.observations = {'sed': object(), 'pdi_V': {'pol_images': object()}}
        self.pipeline = SimpleNamespace(
            load_data=Mock(return_value=self.observations),
            obp=SimpleNamespace(prepare_pdi_observation=Mock(side_effect=lambda *a: object())),
            obm=SimpleNamespace(
                ParaFile=Mock(return_value=SimpleNamespace(params=self.parameters)),
                load_and_score_outputs=Mock(return_value=(12.5, {'sed': {'chi2': 12.5}}))))
        from lib.obriy_fidelity import load_fidelity_config
        self.ns = dict(Path=Path, SimpleNamespace=SimpleNamespace, json=json, math=math,
                       time=time, pipeline=self.pipeline, PROJECT_ROOT=self.root,
                       json_ready=score_model.json_ready, select_fidelity=score_model.select_fidelity,
                       load_fidelity_config=load_fidelity_config)
        self.run_cell('load-data')
        self.run_cell('helpers')
        self.options = SimpleNamespace(ebv=None, pdi_radial_bin_mas=25., plot_intermediate=False)

    def run_cell(self, name):
        exec(compile(self.cells[name], f'{NOTEBOOK}#{name}', 'exec'), self.ns)

    def metadata(self, products, stage='local'):
        fidelity = dict(stage=stage, products=products, budget=1., image_res=2)
        (self.model / 'config_used.json').write_text(json.dumps({'fidelity': fidelity}))
        return fidelity

    def score(self):
        return self.ns['score_existing_model'](self.model, self.options)

    def test_all_code_cells_compile(self):
        for name, source in self.cells.items():
            compile(source, f'{NOTEBOOK}#{name}', 'exec')

    def test_repeated_scoring_uses_loaded_data_and_local_products(self):
        fidelity = self.metadata(['sed'])
        original = json.dumps({'fidelity': fidelity, 'status': 'SUCCESS'})
        (self.model / 'evaluation.json').write_text(original)
        for _ in range(2):
            self.assertEqual(self.score()['cost'], 12.5)
        self.pipeline.load_data.assert_called_once()
        args = self.pipeline.obm.load_and_score_outputs.call_args.args
        self.assertEqual(args[0], fidelity)
        self.assertIs(args[2]['sed'], self.observations['sed'])
        self.assertEqual(args[4]['disk_pa'], 37.)
        self.assertEqual((self.model / 'evaluation.json').read_text(), original)
        self.assertEqual((self.model / 'model.para').read_text(), 'original parameters\n')

    def test_pdi_cache_reused_and_varies_with_grid_and_bin(self):
        self.metadata(['pdi_V'])
        self.assertEqual(self.score()['status'], 'SUCCESS')
        self.score()
        self.pipeline.obp.prepare_pdi_observation.assert_called_once()
        self.parameters['grid_size'] = '900'
        self.score()
        self.options.pdi_radial_bin_mas = 30.
        self.score()
        self.assertEqual(self.pipeline.obp.prepare_pdi_observation.call_count, 3)
        self.assertNotIn('prepared_observation', self.observations['pdi_V'])
        self.pipeline.load_data.assert_called_once()

    def test_nearest_fidelity_file_and_metadata_precedence(self):
        (self.root / 'fidelity.txt').write_text(
            'fidelity_stages:\n- name: first\n  products: [sed]\n'
            '- name: last\n  products: [alma]\n')
        resolve = self.ns['local_fidelity']
        self.assertEqual(resolve(self.model)[0]['stage'], 'last')
        self.assertEqual(resolve(self.model, 'first')[0]['products'], ['sed'])
        (self.model / 'fidelity.txt').write_text('fidelity_stages:\n- name: near\n  products: [sed]\n')
        self.assertEqual(resolve(self.model)[0]['stage'], 'near')
        fidelity = self.metadata(['pdi_V'])
        self.assertEqual(resolve(self.model)[0], fidelity)
        (self.model / 'config_used.json').unlink()
        (self.model / 'evaluation.json').write_text(json.dumps({'fidelity': fidelity}))
        self.assertEqual(resolve(self.model)[0], fidelity)

    def test_conflicting_missing_and_unloaded_fidelity_fail_before_scoring(self):
        self.assertEqual(self.score()['status'], 'FAILED')
        self.metadata(['sed'])
        self.ns['loaded_products'] = frozenset(['pdi_V'])
        self.assertIn('FIDELITY_PRODUCTS', self.score()['error']['message'])
        self.ns['loaded_products'] = frozenset(['sed', 'pdi_V'])
        (self.model / 'evaluation.json').write_text(json.dumps({
            'fidelity': dict(stage='different', products=['pdi_V'])}))
        self.assertIn('Conflicting', self.score()['error']['message'])
        self.pipeline.obm.load_and_score_outputs.assert_not_called()

    def test_failed_scoring_replaces_previous_success(self):
        self.metadata(['sed'])
        self.score()
        for result in [(1e99, {'failure': 'missing_sed_output'}), (float('nan'), {})]:
            self.pipeline.obm.load_and_score_outputs.return_value = result
            self.assertEqual(self.score()['status'], 'FAILED')
            saved = json.loads((self.model / 'scoring.json').read_text())
            self.assertEqual(saved['status'], 'FAILED')
            self.assertNotIn('cost', saved)

    def test_fixed_ebv_rejected_for_sed_and_forwarded_without_sed(self):
        self.options.ebv = .3
        self.metadata(['sed'])
        self.assertEqual(self.score()['status'], 'FAILED')
        self.pipeline.obm.load_and_score_outputs.assert_not_called()
        self.metadata(['pdi_V'])
        self.assertEqual(self.score()['status'], 'SUCCESS')
        self.assertEqual(self.pipeline.obm.load_and_score_outputs.call_args.args[3].ebv, .3)

    def test_invalid_folder_edit_clears_previous_selection(self):
        self.ns['model_dirs'] = [self.model]
        with self.assertRaisesRegex(ValueError, 'Set MODEL_FOLDER'):
            self.run_cell('choose-folder')
        self.assertEqual(self.ns['model_dirs'], [])


if __name__ == '__main__':
    unittest.main()
