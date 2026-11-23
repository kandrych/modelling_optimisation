"""Family galleries select by the requested objective, with explicit clustering controls."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, FileLink

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/post-processing'))
from model_analysis_utils import family_representatives, objective_design
import fit_assessment_utils as fa


class FamilyGalleryTests(unittest.TestCase):
    def setUp(self):
        self.pool = pd.DataFrame(dict(evaluation_id=list('bacd'), model_id=list('BACD'),
            history=['h']*4, physical_pool_key=['physical']*4,
            score_sed=[10., 10., 11., 30.], param__x=[.05, 0., .9, .5],
            param__fixed=[1.]*4))
        self.refs = {'x': dict(kind='linear', lower=0., upper=1.),
                     'fixed': dict(kind='linear', lower=0., upper=100.)}

    def test_distance_allowance_and_ties(self):
        original = self.pool.copy(deep=True)
        members, summary = family_representatives(self.pool, self.pool.score_sed,
                                                  self.refs, .5, .2)
        self.assertEqual(set(members.evaluation_id), set('abc'))
        self.assertEqual(summary.evaluation_id.tolist(), ['a', 'c'])
        self.assertEqual(summary.tied_minima.tolist(), [2, 1])
        self.assertEqual(set(json.loads(summary.iloc[0].best_ids)), set('ab'))
        self.assertEqual(json.loads(summary.iloc[0].distance_parameters), ['x'])
        _, broad = family_representatives(self.pool, self.pool.score_sed, self.refs, .5, .95)
        self.assertEqual(len(broad), 1)
        members, _ = family_representatives(self.pool, self.pool.score_sed, self.refs, 0., .2)
        self.assertEqual(set(members.evaluation_id), set('ab'))
        pd.testing.assert_frame_equal(original, self.pool)

    def test_constant_singleton_and_invalid_coordinates(self):
        constant = self.pool.assign(param__x=0.)
        members, summary = family_representatives(constant, constant.score_sed, self.refs)
        self.assertEqual(len(summary), 1)
        self.assertTrue(members.distance_to_best.eq(0.).all())
        _, summary = family_representatives(self.pool.iloc[:1], self.pool.score_sed.iloc[:1], self.refs)
        self.assertEqual(summary.n.tolist(), [1])
        with self.assertRaisesRegex(ValueError, 'exceeding'):
            family_representatives(self.pool, self.pool.score_sed, self.refs, max_models=2)
        with self.assertRaisesRegex(ValueError, 'finite and positive'):
            family_representatives(self.pool, self.pool.score_sed, self.refs, distance=np.nan)
        invalid = self.pool.copy()
        invalid.loc[0, 'param__x'] = np.nan
        with self.assertRaisesRegex(ValueError, 'missing/invalid'):
            family_representatives(invalid, invalid.score_sed, self.refs)

    def test_notebook_sed_only_gallery_and_rerun_cleanup(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] /
            'scripts/post-processing/model_analysis.ipynb').read_text())
        index = next(i for i, c in enumerate(notebook['cells']) if c.get('id') == 'family-model-fit-gallery')
        self.assertEqual(notebook['cells'][index-2]['id'], 'model-analysis-17')
        code = ''.join(notebook['cells'][index]['source']).replace(
            "FAMILY_PLOT_OBJECTIVE = 'All'", "FAMILY_PLOT_OBJECTIVE = 'SED'")
        figures = {'unrelated': None}
        views = {}
        rendered = []
        def plot(row, folder, sed_points, role):
            rendered.append(row.evaluation_id)
            return plt.figure()
        def show(name, fig):
            figures[name] = fig
            plt.close(fig)
        namespace = dict(pd=pd, np=np, Markdown=Markdown, FileLink=FileLink,
            display=lambda *args: None, figures=figures, pool_views=views,
            analysis_objectives=objective_design(), base_candidates=self.pool,
            records={eid: {'info': {}, 'scoring_metadata': {}} for eid in 'abcd'},
            view_references=self.refs, ABSOLUTE_ALLOWANCE=0., show=show,
            BEST_MODEL_SED_PHOTOMETRY=Path('/missing/photometry'),
            BEST_MODEL_REDDENING_LAW=Path('/missing/law'), BEST_MODEL_SED_RECIPE={},
            BEST_MODEL_SED_RECIPE_BY_HISTORY={})
        with patch('importlib.reload', side_effect=lambda module: module), \
                patch.object(fa, 'resolve_model_files', return_value=[]), \
                patch.object(fa, 'plot_fit_page', side_effect=plot):
            exec(code, namespace)
            self.assertEqual(rendered, ['a', 'c'])
            self.assertEqual(len(figures), 3)
            self.assertEqual(views['family_gallery_summary'].evaluation_id.tolist(), ['a', 'c'])
            exec(code.replace('SHOW_FAMILY_PLOTS = True', 'SHOW_FAMILY_PLOTS = False'), namespace)
            self.assertEqual(list(figures), ['unrelated'])
            self.assertNotIn('family_gallery_sed_audit', views)
            exec(code.replace("FAMILY_PLOT_OBJECTIVE = 'SED'", "FAMILY_PLOT_OBJECTIVE = 'All'"), namespace)
            self.assertTrue(views['family_gallery_inventory'].empty)
            self.assertNotIn('family_gallery_summary', views)


if __name__ == '__main__':
    unittest.main()
