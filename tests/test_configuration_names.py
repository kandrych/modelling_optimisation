"""Configuration mistakes must fail before observations, workers or simulations."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ConfigSpace import ConfigurationSpace, Categorical, EqualsCondition, Float

import SMAC3


class ConfigurationNameTests(unittest.TestCase):
    def setUp(self):
        self.species = 'zone_1_species_1'
        self.material = self.species + '_component_2_optical_indices_file'
        self.template = dict(imin='0', imax='0', disk_pa='37', zone_1_Rin='10',
                             zone_1_dust_mass='0.001', zone_1_scale_height='1')
        self.template.update({self.material: 'iron.lnk',
                              self.species + '_component_1_volume_fraction': '0.8',
                              self.species + '_component_2_volume_fraction': '0.2'})

    def validate(self, names, **options):
        # The production check accepts ConfigSpace.keys(), not only active values.
        space = ConfigurationSpace()
        space.add([Float(name, (0.1, 1.)) for name in names])
        with patch.object(SMAC3.obm, 'ParaFile',
                          return_value=SimpleNamespace(params=self.template)):
            SMAC3.validate_configuration_names(space, '/run/simulation.para', **options)

    def test_template_parameters_and_inclination_alias_are_allowed(self):
        self.validate(['zone_1_dust_mass', 'disk_pa', 'inclination'])

    def test_all_unknown_names_are_reported(self):
        with self.assertRaises(ValueError) as error:
            self.validate(['zone_1_dust_mas', 'zone_9_Rin', 'min_budget'])
        for name in ('zone_1_dust_mas', 'zone_9_Rin', 'min_budget', '/run/simulation.para'):
            self.assertIn(name, str(error.exception))

    def test_feature_inputs_require_their_flags(self):
        rim = ['puffed_r_offset', 'puffed_h_rim_over_h0', 'puffed_delta_r']
        zones = ['disk_Rmid', 'disk_total_dust_mass']
        with self.assertRaisesRegex(ValueError, '--puffed-up-rim'):
            self.validate(rim)
        with self.assertRaisesRegex(ValueError, '--2ZONE_CONT_LHC'):
            self.validate(zones)
        self.validate(rim + zones, puffed_up_rim=True, two_zone_cont_lhc=True)
        for name in ('puffed_delta_rr', 'puffed_r_rim'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.validate([name], puffed_up_rim=True)

    def test_conditional_fraction_must_have_a_real_mixture_and_selector(self):
        fraction = self.species + '_component_2_volume_fraction_iron'
        self.validate([self.material, fraction])
        for names in ([fraction], [self.material, fraction.replace('zone_1', 'zone_9')],
                      [self.material, fraction.removesuffix('iron')]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.validate(names)
        del self.template[self.species + '_component_1_volume_fraction']
        with self.assertRaises(ValueError):
            self.validate([self.material, fraction])

    def test_startup_rejects_an_inactive_typo_before_scenario_or_data_loading(self):
        space = ConfigurationSpace()
        material = Categorical(self.material, ['iron.lnk', 'silicate.lnk'],
                               default='iron.lnk')
        typo = Float('zone_1_dust_mas', (0.001, 0.01))
        space.add([material, typo])
        space.add(EqualsCondition(typo, material, 'silicate.lnk'))
        self.assertNotIn(typo.name, dict(space.get_default_configuration()))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            space.to_yaml(root / 'configuration.yaml')
            (root / 'fidelity.txt').write_text(
                'fidelity_stages:\n- name: sed\n  products: [sed]\n')
            argv = ['SMAC3.py', '--working-root', str(root), '--data-root', 'demo_ozstar']
            with patch('sys.argv', argv), redirect_stdout(io.StringIO()), \
                    patch.object(SMAC3.obm, 'ParaFile',
                                 return_value=SimpleNamespace(params=self.template)), \
                    patch.object(SMAC3, 'Scenario') as scenario, \
                    patch.object(SMAC3, 'load_data') as load_data, \
                    patch.object(SMAC3, 'MultiFidelityFacade') as facade:
                with self.assertRaisesRegex(ValueError, 'zone_1_dust_mas'):
                    SMAC3.main()
                scenario.assert_not_called()
                load_data.assert_not_called()
                facade.assert_not_called()

    def test_writer_rejects_unknown_names_without_startup_validation(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.object(SMAC3.obm, 'ParaFile',
                             return_value=SimpleNamespace(params=self.template)):
            output = Path(directory) / 'model'
            with self.assertRaisesRegex(ValueError, 'zone_1_dust_mas'):
                SMAC3.obm.write_mcfost_paramfile({'zone_1_dust_mas': .001}, {}, output)
            self.assertFalse((output / 'model.para').exists())


if __name__ == '__main__':
    unittest.main()
