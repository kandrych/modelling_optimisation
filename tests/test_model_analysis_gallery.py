"""Winner galleries keep objective/pool minima, ties and diagnostic provenance."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, FileLink

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/post-processing'))
from model_analysis_utils import GROUPS, objective_design, objective_winner_roles
import fit_assessment_utils as fa


class BestModelGalleryTests(unittest.TestCase):
    def winners(self):
        rows = [('SED', 'sed-pool', 'b', 1.), ('SED', 'sed-pool', 'a', 1.),
                ('INT', 'band', 'a', 9.), ('INT', 'chromatic', 'c', 100.),
                ('PIONIER', 'component', 'd', 2.)]
        data = pd.DataFrame(rows, columns=['selected_by', 'score_pool_key',
                                          'evaluation_id', 'objective_score'])
        data['view'] = 'available_per_objective'
        shared = data.iloc[:1].assign(view='shared_per_comparison',
                                      evaluation_id='other', objective_score=.1)
        return pd.concat([data, shared], ignore_index=True)

    def test_winners_preserve_separate_pools_and_all_ties(self):
        data = self.winners()
        original = data.copy(deep=True)
        roles = objective_winner_roles(data)
        self.assertEqual(len(roles), 4)
        sed = roles.loc[roles.objective.eq('SED')].iloc[0]
        self.assertEqual(sed.evaluation_id, 'a')
        self.assertEqual(sed.tied_minima, 2)
        self.assertEqual(json.loads(sed.tied_ids), ['a', 'b'])
        self.assertEqual(roles.query("objective == 'INT'").objective_score.tolist(), [9., 100.])
        self.assertEqual(roles.evaluation_id.nunique(), 3)
        pd.testing.assert_frame_equal(data, original)
        self.assertEqual(objective_winner_roles(data, ['PIONIER']).evaluation_id.tolist(), ['d'])
        self.assertTrue(objective_winner_roles(data, []).empty)
        self.assertTrue(objective_winner_roles(pd.DataFrame()).empty)

    def test_notebook_gallery_repeats_winners_and_reports_missing_files(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] /
            'scripts/post-processing/model_analysis.ipynb').read_text())
        code = ''.join(next(c for c in notebook['cells'] if c.get('id') == 'best-model-fit-gallery')['source'])
        candidates = pd.DataFrame(dict(evaluation_id=list('abcd'), model_id=list('ABCD'),
                                       history=['h']*4, cost=[99., 1., 500., 10.]))
        for columns in GROUPS.values():
            for column in columns:
                candidates[column] = 1.
        members = pd.DataFrame([
            dict(view='available_per_objective', comparison=objective, score_pool_key=key,
                 evaluation_id=eid)
            for objective, key, ids in [('SED', 'sed-pool', 'abc'), ('INT', 'band', 'ab'),
                                        ('INT', 'chromatic', 'c'), ('PIONIER', 'component', 'd')]
            for eid in ids])
        figures = {'unrelated_plot': None}
        displayed = []
        def show(name, fig):
            figures[name] = fig
            fig.canvas.draw()
            plt.close(fig)
        views = {'winners': self.winners(), 'members': members}
        namespace = dict(pd=pd, Markdown=Markdown, FileLink=FileLink, display=lambda *args: displayed.extend(args),
            objective_winner_roles=objective_winner_roles, analysis_objectives=objective_design(['PIONIER']),
            BEST_MODEL_OBJECTIVES=None, SHOW_BEST_MODEL_FIGURES=True, figures=figures,
            pool_views=views, base_candidates=candidates, records={eid: {'info': {}} for eid in 'abcd'},
            BEST_MODEL_SED_PHOTOMETRY=Path('/missing/photometry'),
            BEST_MODEL_REDDENING_LAW=Path('/missing/law'), BEST_MODEL_SED_RECIPE={},
            BEST_MODEL_SED_RECIPE_BY_HISTORY={}, show=show)
        with patch('importlib.reload', side_effect=lambda module: module), \
                patch.object(fa, 'resolve_model_files', return_value=[]):
            exec(code, namespace)
        self.assertEqual(len(figures), 5)  # Four objective/pool winners plus unrelated plot.
        self.assertEqual(views['best_model_selection'].evaluation_id.tolist(), ['a', 'c', 'd'])
        self.assertEqual(views['best_model_roles'].n_pool.tolist(), [3, 2, 1, 1])
        self.assertTrue(views['best_model_folder_audit'].status.eq('no matching saved realization').all())
        self.assertTrue(views['best_model_sed_audit'].status.str.startswith('Unavailable:').all())
        self.assertTrue(views['best_model_sed_points'].empty)
        self.assertIn('SED minimum', figures['available_per_objective_best_model_01']._suptitle.get_text())
        self.assertNotIn('INT minimum', figures['available_per_objective_best_model_01']._suptitle.get_text())
        self.assertIn('INT minimum', figures['available_per_objective_best_model_02']._suptitle.get_text())
        repeat_notes = [item.data for item in displayed
                        if isinstance(item, Markdown) and item.data.startswith('Already shown for:')]
        self.assertEqual(repeat_notes, ['Already shown for: SED minimum / pool sed-pool.'])
        # Rerunning with no objectives must remove stale gallery artifacts only.
        namespace['BEST_MODEL_OBJECTIVES'] = []
        exec(code, namespace)
        self.assertEqual(list(figures), ['unrelated_plot'])
        self.assertTrue(views['best_model_roles'].empty)
        self.assertNotIn('best_model_selection', views)


if __name__ == '__main__':
    unittest.main()
