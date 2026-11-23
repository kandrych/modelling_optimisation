"""Notebook reruns preserve user controls and avoid identical repeated work."""
import ast
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/post-processing'))
import model_analysis_utils as analysis
from observation_convergence_utils import parameter_reference
from run_summary_utils import SUBSETS


class NotebookCleanupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'scripts/post-processing/model_analysis.ipynb'
        cls.cells = [''.join(cell['source']) for cell in json.loads(path.read_text())['cells']]

    def context(self):
        pool = pd.DataFrame(dict(evaluation_id=list('abcd'), model_id=list('ABCD'),
            parameter_hash=list('abcd'), history=['h']*4, comparison_key=['original']*4,
            physical_pool_key=['physical']*4, products=['all']*4,
            usable=True, cost_terms_match=True, budget=1., configured_max_budget=1.,
            objective_key='All', param__x=[0., .1, .9, 1.], param__y=[0.]*4))
        for column in SUBSETS['All']:
            pool[column] = 1.
        pool['score_sed'] = [1., 1.1, 1.3, 2.]
        pool['cost'] = pool[SUBSETS['All']].sum(axis=1)
        space = {'hyperparameters': [dict(name=name, type='uniform_float', lower=0., upper=1.)
                                    for name in ['x', 'y']], 'conditions': [], 'forbiddens': []}
        records = {eid: {'scoring_metadata': dict(interferometry={}, products=[], pdi={}, alma_observed={})}
                   for eid in pool.evaluation_id}
        return dict(np=np, pd=pd, plt=plt, display=lambda *args: None,
            base_candidates=pool, evaluations=pool.copy(), SUBSETS=SUBSETS,
            GROUPS=analysis.GROUPS, records=records, configspaces={'h': space},
            PARAMETERS=None, HISTOGRAM_BINS=15, analysis_objectives=analysis.objective_design(),
            available_score_pools=analysis.available_score_pools,
            combined_parameter_definitions=analysis.combined_parameter_definitions,
            independent_parameters=analysis.independent_parameters,
            parameter_reference=parameter_reference, addition_design=analysis.addition_design,
            score_matrix=analysis.score_matrix)

    def test_supplement_rerun_redetects_parameters_without_changing_control(self):
        source = next(s for s in self.cells if s.startswith('full_pool_available ='))
        context = self.context()
        with patch('builtins.print'):
            exec(source, context)
            self.assertIsNone(context['PARAMETERS'])
            self.assertEqual(context['supplement_parameters'], ['x'])
            context['base_candidates']['param__x'] = 0.
            context['base_candidates']['param__y'] = [0., .2, .5, 1.]
            exec(source, context)
            self.assertIsNone(context['PARAMETERS'])
            self.assertEqual(context['supplement_parameters'], ['y'])
            context['PARAMETERS'] = ['x']
            original = context['PARAMETERS']
            exec(source, context)
            self.assertIs(context['PARAMETERS'], original)
            self.assertEqual(context['supplement_parameters'], ['x'])
            self.assertIsNot(context['supplement_parameters'], original)

    def test_independent_parameters_keep_types_ties_and_variation_distinct(self):
        frame = pd.DataFrame({'param__x': [1., 2.], 'param__y': [1., 1.],
            'param__fixed': [7., 7.], 'param__tied': ['x', 'x'],
            'param__category': ['a', 'b'], 'param__unknown': [1., 2.]})
        definitions = {name: {'type': kind} for name, kind in [
            ('x', 'uniform_float'), ('y', 'uniform_float'), ('fixed', 'constant'),
            ('tied', 'uniform_float'), ('category', 'categorical')]}
        self.assertEqual(analysis.independent_parameters(frame, definitions), ['x', 'category'])
        self.assertEqual(analysis.independent_parameters(frame, definitions, varied_only=False),
                         ['x', 'y', 'category'])

    def test_family_clustering_runs_once_per_distinct_allowance(self):
        context = self.context()
        context['base_candidates']['param__y'] = [0., .15, .8, 1.]
        source = next(s for s in self.cells if s.startswith('full_pool_available ='))
        with patch('builtins.print'):
            exec(source, context)
        context.update(FAMILY_ALLOWANCE=.5, RELATIVE_ALLOWANCES=[.5, .5, 1.],
            FAMILY_DISTANCE_CUTS=[.2, .5], ABSOLUTE_ALLOWANCE=0., MIN_MODELS=1,
            POINT_SIZE=16, POINT_ALPHA=.55, show=lambda name, fig: plt.close(fig),
            alternative_families=Mock(wraps=analysis.alternative_families),
            pareto_mask=analysis.pareto_mask, association_table=analysis.association_table)
        source = next(s for s in self.cells if 'family_members,family_summary=' in s)
        with patch('builtins.print'):
            exec(source, context)
        calls = context['alternative_families'].call_args_list
        self.assertEqual([call.args[3] for call in calls], [.5, 1.])
        self.assertNotIn('allowance', context['family_summary'])
        for allowance in [.5, 1.]:
            _, expected = analysis.alternative_families(context['pool'], context['scores'].All,
                context['references'], allowance, 0., [.2, .5])
            actual = context['family_resolution'].query('allowance == @allowance').drop(columns='allowance')
            pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True))

    def test_export_loops_save_each_figure_once(self):
        figures = {name: Mock() for name in ['available_per_objective_costs_01',
            'available_per_objective_score_weighted_01', 'shared_per_comparison_01', 'pareto_projection']}
        context = dict(figures=figures, OUTPUT_DIR=Path('/unused'))
        for source in self.cells:
            if '.savefig' not in source:
                continue
            tree = ast.parse(source)
            loops = [node for node in ast.walk(tree) if isinstance(node, ast.For)
                     and ast.unparse(node.iter) == 'figures.items()']
            for loop in loops:
                exec(compile(ast.Module(body=[loop], type_ignores=[]), '<export>', 'exec'), context)
        for name, figure in figures.items():
            figure.savefig.assert_called_once_with(Path('/unused') / (name + '.png'),
                                                   dpi=140, bbox_inches='tight')


if __name__ == '__main__':
    unittest.main()
