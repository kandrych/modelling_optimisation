"""Candidate availability must not be mistaken for an observational effect."""
import sys
from copy import deepcopy
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/post-processing'))
from observation_convergence_utils import parameter_reference
from model_analysis_utils import eligible_pool_candidates,available_score_pools,analyse_pool_views,select_physical_pools


class PoolViewTests(unittest.TestCase):
    def inputs(self):
        data=pd.DataFrame(dict(evaluation_id=list('abcdefg'),history=['h']*7,
            usable=[True]*7,cost_terms_match=[True]*5+[False,True],
            known_physical_metadata=[True]*7,cost=[1,2,3,4,5,6,7],
            budget=[3]*4+[1,3,3],configured_max_budget=[3]*7,
            parameter_hash=list('abcdafg'),score_sed=[1,2,3,4,5,6,np.inf],
            score_alma=[np.nan,2,1,1,1,1,1],param__x=np.linspace(0,1,7)))
        inventory=pd.DataFrame([dict(history='h',configspace_hash='space',template_hash='template',photon_settings='photons')])
        records={name:dict(scoring_metadata=dict(numerical_fidelity={},products=['sed','alma'],
            interferometry={},pdi={},alma_observed={'energy':1 if name!='d' else 2})) for name in data.evaluation_id}
        return data,inventory,records

    def two_search_spaces(self):
        data, inventory, records = self.inputs()
        data.loc[data.evaluation_id.eq('b'), 'history'] = 'wider'
        data.loc[data.evaluation_id.eq('b'), 'param__x'] = 2.
        inventory = pd.concat([inventory, inventory.assign(
            history='wider', configspace_hash='wider_space')], ignore_index=True)
        space = dict(hyperparameters=[
            dict(name='x', type='uniform_float', lower=0., upper=1., log=False, default_value=.5),
            dict(name='fixed', type='constant', value=7.),
            dict(name='tied', type='constant', value='x')], conditions=[], forbiddens=[])
        spaces = {'h': space, 'wider': deepcopy(space)}
        spaces['wider']['hyperparameters'][0].update(lower=-1., upper=3., default_value=2.)
        return data, inventory, records, spaces

    def test_explicit_combination_retains_sources_and_unions_bounds(self):
        data, inventory, records, spaces = self.two_search_spaces()
        candidates = eligible_pool_candidates(data, inventory, records)
        original = candidates.copy(deep=True)
        original_spaces = deepcopy(spaces)
        self.assertEqual(candidates.physical_pool.nunique(), 2)
        single, _, _ = select_physical_pools(candidates, inventory, records, spaces)
        self.assertEqual(set(single.history), {'h'})
        selected, definitions, audit = select_physical_pools(
            candidates, inventory, records, spaces, sorted(candidates.physical_pool.unique()))
        self.assertEqual(selected.source_physical_pool_key.nunique(), 2)
        self.assertEqual(selected.physical_pool_key.nunique(), 1)
        self.assertEqual(set(selected.evaluation_id), set(candidates.evaluation_id))
        pd.testing.assert_series_equal(selected.cost, candidates.cost.reset_index(drop=True))
        self.assertEqual((definitions['x']['lower'], definitions['x']['upper']), (-1., 3.))
        self.assertNotIn('default_value', definitions['x'])
        self.assertEqual(set(audit.history), {'h', 'wider'})
        sed = available_score_pools(selected, records, ['SED'])
        self.assertEqual(len(sed), 1)
        self.assertEqual(set(next(iter(sed.values())).evaluation_id), set('abcd'))
        # Combining parameter spaces never removes observable-specific partitions.
        self.assertEqual(len(available_score_pools(selected, records, ['SED', 'ALMA'])), 2)
        pd.testing.assert_frame_equal(candidates, original)
        self.assertEqual(spaces, original_spaces)

    def test_combination_rejects_physical_and_parameter_structure_changes(self):
        for field in ('template_hash', 'photon_settings', 'numerical_fidelity',
                      'constant', 'tie', 'type', 'log', 'names', 'conditions', 'forbiddens'):
            with self.subTest(field=field):
                data, inventory, records, spaces = self.two_search_spaces()
                wider = spaces['wider']
                if field in ('template_hash', 'photon_settings'):
                    inventory.loc[inventory.history.eq('wider'), field] = 'different'
                elif field == 'numerical_fidelity':
                    records['b']['scoring_metadata'][field] = {'image_res': 4}
                elif field in ('constant', 'tie'):
                    wider['hyperparameters'][1 if field == 'constant' else 2]['value'] = 'changed'
                elif field in ('type', 'log'):
                    wider['hyperparameters'][0][field] = 'categorical' if field == 'type' else True
                elif field == 'names':
                    wider['hyperparameters'].pop()
                else:
                    wider[field] = [{'different': True}]
                candidates = eligible_pool_candidates(data, inventory, records)
                with self.assertRaises(ValueError):
                    select_physical_pools(candidates, inventory, records, spaces,
                                          sorted(candidates.physical_pool.unique()))

    def test_combination_requires_valid_explicit_selection(self):
        data, inventory, records, spaces = self.two_search_spaces()
        candidates = eligible_pool_candidates(data, inventory, records)
        for selection in ([], ['missing'], ['Physical pool 01', 'missing']):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                select_physical_pools(candidates, inventory, records, spaces, selection)
        wider_pool = candidates.loc[candidates.history.eq('wider'), 'physical_pool'].iloc[0]
        selected, _, _ = select_physical_pools(candidates, inventory, records, spaces, wider_pool)
        self.assertEqual(set(selected.history), {'wider'})

    def test_native_audit_and_final_budget_exclusions(self):
        data,inventory,records=self.inputs()
        result=eligible_pool_candidates(data,inventory,records)
        self.assertEqual(set(result.evaluation_id),set('abcdg'))
        self.assertEqual(result.physical_pool_key.nunique(),1)

    def test_only_relevant_scoring_metadata_partitions(self):
        data,inventory,records=self.inputs()
        candidates=eligible_pool_candidates(data,inventory,records)
        sed=available_score_pools(candidates,records,['SED'])
        self.assertEqual(len(sed),1)
        self.assertEqual(set(next(iter(sed.values())).evaluation_id),set('abcd'))
        both=available_score_pools(candidates,records,['SED','ALMA'])
        self.assertEqual(len(both),2) # different ALMA definitions must not mix
        self.assertEqual(set(pd.concat(both.values()).evaluation_id),set('bcd'))

    def test_pdi_roundoff_merges_without_changing_scores_or_metadata(self):
        data, inventory, records = self.inputs()
        for band in 'VIH':
            data['score_pdi_' + band] = np.arange(len(data), dtype=float)
        profile = [0.37574345342467325, 0.016747298174485677]
        for record in records.values():
            record['scoring_metadata']['pdi'] = {
                'V': {'corrected': True, 'radius_px': 3.0,
                      'inferred_weights': {'radial': 10000.0},
                      'observed': {'qphi_profile': profile.copy()}}}
        records['b']['scoring_metadata']['pdi']['V']['observed']['qphi_profile'] = [
            0.37574345342467314, 0.01674729817448549]
        candidates = eligible_pool_candidates(data, inventory, records)
        original = candidates.copy(deep=True)
        original_records = deepcopy(records)
        pools = available_score_pools(candidates, records, ['PDI'])
        self.assertEqual(len(pools), 1)
        self.assertEqual(set(next(iter(pools.values())).evaluation_id), set('abcdg'))
        pd.testing.assert_frame_equal(candidates, original)
        self.assertEqual(records, original_records)

        # Real data, correction and weighting changes still require separate pools.
        for field, value in [('corrected', False), ('radius_px', 4.0),
                             ('inferred_weights', {'radial': 10001.0}),
                             ('observed', {'qphi_profile': [0.3757435, profile[1]]})]:
            with self.subTest(field=field):
                changed = deepcopy(records)
                changed['b']['scoring_metadata']['pdi']['V'][field] = value
                self.assertEqual(len(available_score_pools(candidates, changed, ['PDI'])), 2)

    def test_interferometry_modes_and_point_counts_remain_separate(self):
        data, inventory, records = self.inputs()
        for instrument in ['pionier', 'gravity', 'matisse_l', 'matisse_n']:
            data['score_' + instrument] = 1.0
        for record in records.values():
            record['scoring_metadata'].update(
                products=['vis2_1perband'], interferometry={'gravity': 168})
        candidates = eligible_pool_candidates(data, inventory, records)
        for field, value in [('products', ['vis2_chromatic']),
                             ('interferometry', {'gravity': 169})]:
            with self.subTest(field=field):
                changed = deepcopy(records)
                changed['b']['scoring_metadata'][field] = value
                self.assertEqual(len(available_score_pools(candidates, changed, ['INT'])), 2)

    def test_component_pools_require_only_the_selected_instrument(self):
        data, inventory, records = self.inputs()
        # Other interferometric scores are absent; this must not exclude PIONIER.
        data['score_pionier'] = [1., 2., np.nan, 4., 5., 6., 7.]
        for record in records.values():
            record['scoring_metadata'].update(products=['vis2_1perband'],
                interferometry={'pionier': 138, 'gravity': 168})
        records['b']['scoring_metadata']['interferometry']['gravity'] = 999
        candidates = eligible_pool_candidates(data, inventory, records)
        pools = available_score_pools(candidates, records, ['PIONIER'])
        self.assertEqual(len(pools), 1)
        self.assertEqual(set(next(iter(pools.values())).evaluation_id), set('abdg'))
        self.assertEqual(len(available_score_pools(candidates, records, ['INT'])), 0)
        for field, value in [('interferometry', {'pionier': 139, 'gravity': 168}),
                             ('interferometry', {'gravity': 168}),
                             ('products', ['vis2_chromatic'])]:
            with self.subTest(field=field, value=value):
                changed = deepcopy(records)
                changed['b']['scoring_metadata'][field] = value
                self.assertEqual(len(available_score_pools(candidates, changed, ['PIONIER'])), 2)
        tables = analyse_pool_views(candidates, records, {'PIONIER': ['PIONIER']},
            {'x': {'name': 'x', 'type': 'uniform_float', 'lower': 0., 'upper': 1.}},
            {'x': parameter_reference(candidates, 'x', {'lower': 0., 'upper': 1.})},
            {'allowance': [.5]}, min_models=1)
        self.assertEqual(tables['winners'].evaluation_id.tolist(), ['a'])
        self.assertEqual(tables['availability'].n_eligible.tolist(), [4])
        pooled = tables['counts'].query("scope == 'pooled'")
        self.assertEqual(pooled.n_selected.tolist(), [1])
        self.assertEqual(pooled.cutoff.tolist(), [1.5])

    def test_available_winner_differs_from_shared_winner(self):
        data,inventory,records=self.inputs()
        original=data.copy(deep=True)
        candidates=eligible_pool_candidates(data,inventory,records)
        tables=analyse_pool_views(candidates,records,{'SED':['SED'],'SED+ALMA':['SED','ALMA']},
            {'x':{'name':'x','type':'uniform_float','lower':0.,'upper':1.}},
            {'x':parameter_reference(candidates,'x',{'type':'uniform_float','lower':0.,'upper':1.})},
            {'allowance':[1.]},min_models=1)
        winners=tables['winners']
        available=winners[(winners.view=='available_per_objective')&(winners.selected_by=='SED')]
        self.assertEqual(available.evaluation_id.tolist(),['a'])
        shared=winners[(winners.view=='shared_per_comparison')&(winners.selected_by=='SED')]
        self.assertEqual(set(shared.evaluation_id),set('bd'))
        self.assertTrue(tables['effects'].view.eq('shared_per_comparison').all())
        counts=tables['counts'].query("view == 'shared_per_comparison'")
        self.assertTrue(counts.groupby(['score_pool_key','scope']).n_pool.nunique().eq(1).all())
        pd.testing.assert_frame_equal(data,original)

    def test_empty_objective_is_reported_not_filled(self):
        data,inventory,records=self.inputs()
        candidates=eligible_pool_candidates(data,inventory,records)
        tables=analyse_pool_views(candidates,records,{'INT':['INT']},{},{},{'allowance':[.1]})
        self.assertEqual(tables['availability'].n_eligible.tolist(),[0])
        self.assertTrue(tables['winners'].empty)

if __name__=='__main__':unittest.main()
