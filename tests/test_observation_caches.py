"""Cached preparation must preserve scores, fluxes and diagnostic profiles."""
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from scipy.interpolate import interp1d

from lib import obriy_alma as alma
from lib import obriy_sed as sed


class ALMACacheTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((32, 40))
        self.radius = np.hypot(x - 18.5, y - 14.5) * 2.
        self.signal = np.exp(-self.radius**2 / 50.)
        self.observed = self.signal + np.where((x + y) % 2, .01, -.01)
        self.observed[14, 18] = np.nan
        self.header = fits.Header(dict(BMAJ=8/3600000, BMIN=6/3600000, BPA=20))
        self.options = dict(center_xy=(18.5, 14.5), aperture_radius_mas=20.)
        self.prepared = alma.prepare_alma_observation(
            self.observed, self.header, 2., **self.options)

    def test_repeated_models_match_uncached_scores_and_original_measurements(self):
        # Observations must survive transfer to another worker process.
        prepared = pickle.loads(pickle.dumps(self.prepared))
        before = pickle.dumps(prepared)
        mask = (self.radius < 20.) & np.isfinite(self.observed)
        pixel_to_beam = 2.**2 / (np.pi * 8. * 6. / (4 * np.log(2)))
        for factor in (.8, 1., 1.2):
            model = factor * self.signal
            expected = alma.compare_alma_images(
                self.observed, model, self.header, 2., **self.options)
            with patch.object(alma, 'prepare_alma_observation', side_effect=AssertionError('Reprepared observation')), \
                    patch.object(alma.Beam, 'from_fits_header', side_effect=AssertionError('Rebuilt beam')):
                actual = alma.compare_alma_images(
                    self.observed, model, self.header, 2.,
                    prepared_observation=prepared, **self.options)
            for key, value in expected.items():
                np.testing.assert_equal(actual[key], value, err_msg=key)
            energy = np.sum(self.observed[mask]**2)
            self.assertEqual(actual['residual_energy_loss'],
                             100 * np.sum((self.observed[mask] - model[mask])**2) / energy)
            self.assertAlmostEqual(actual['observed_flux_jy'], self.observed[mask].sum() * pixel_to_beam)
            self.assertAlmostEqual(actual['model_flux_jy'], model[mask].sum() * pixel_to_beam)
            # Original annulus definition: include the inner edge, exclude the outer.
            for index, (inner, outer) in enumerate(((0., 8.), (8., 16.), (16., 20.))):
                annulus = mask & (self.radius >= inner) & (self.radius < outer)
                self.assertEqual(actual['observed_profile_jybeam'][index], self.observed[annulus].mean())
                self.assertEqual(actual['model_profile_jybeam'][index], model[annulus].mean())
                self.assertEqual(actual['annulus_pixel_counts'][index], annulus.sum())
        self.assertEqual(pickle.dumps(prepared), before)

    def test_quiet_trials_skip_profiles_but_final_plots_keep_them(self):
        prepared = self.prepared.copy()
        prepared['annulus_indices'] = None  # Accessing profile pixels would fail.
        quiet = alma.compare_alma_images(
            self.observed, self.signal, self.header, 2., prepared_observation=prepared,
            calculate_profiles=False, **self.options)
        self.assertNotIn('model_profile_jybeam', quiet)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'alma.png'
            plotted = alma.compare_alma_images(
                self.observed, self.signal, self.header, 2.,
                prepared_observation=self.prepared, calculate_profiles=False,
                save_path=output, **self.options)
            self.assertTrue(output.is_file())
        self.assertIn('model_profile_jybeam', plotted)
        for key, value in quiet.items():
            np.testing.assert_equal(plotted[key], value, err_msg=key)

    def test_changed_geometry_and_invalid_model_are_rejected(self):
        for changes in (dict(center_xy=(19., 14.5)), dict(aperture_radius_mas=18.),
                        dict(radial_bin_width_mas=5.)):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'geometry'):
                alma.compare_alma_images(self.observed, self.signal, self.header, 2.,
                                         prepared_observation=self.prepared,
                                         **(self.options | changes))
        model = self.signal.copy()
        model[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            alma.compare_alma_images(self.observed, model, self.header, 2.,
                                     prepared_observation=self.prepared, **self.options)


class ReddeningCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'law.dat'
        self.path.write_text('# synthetic law\n# Angstrom and A/E\nWAVE A/E\n1000 5\n10000 2\n50000 0.1\n')
        sed.load_reddening_law.cache_clear()
        sed.reddening_coefficients.cache_clear()
        self.addCleanup(sed.load_reddening_law.cache_clear)
        self.addCleanup(sed.reddening_coefficients.cache_clear)

    def uncached_reddening(self, wave, flux, path, ebv):
        if ebv == 0:
            return flux
        table = sed.pd.read_csv(path, header=2, names=['WAVE', 'A/E'], sep=r'\s+', engine='python')
        law = interp1d(np.asarray(table['WAVE']) * 1e-4, table['A/E'],
                      bounds_error=False, fill_value=0)
        return flux * 10**(-law(wave) * ebv / 2.5)

    def test_same_grids_reuse_coefficients_and_different_grids_reuse_table(self):
        wave = np.array([.05, .1, .6, 1., 3., 5., 6.])
        flux = 1e-9 / (1 + wave)
        expected = [self.uncached_reddening(wave, scale*flux, self.path, ebv)
                    for scale, ebv in ((1., .3), (2., .8))]
        with patch.object(sed.pd, 'read_csv', wraps=sed.pd.read_csv) as reader:
            for result, (scale, ebv) in zip(expected, ((1., .3), (2., .8))):
                actual = sed.redden_flux(wave.copy(), scale*flux, self.path, ebv)
                np.testing.assert_array_equal(actual, result)
            self.assertEqual(reader.call_count, 1)
            self.assertEqual(sed.reddening_coefficients.cache_info().misses, 1)
            sed.redden_flux(wave + .01, flux, self.path, .3)
            self.assertEqual(reader.call_count, 1)
            self.assertEqual(sed.reddening_coefficients.cache_info().misses, 2)
        self.assertIs(sed.redden_flux(wave, flux, '/missing/law', 0.), flux)

    def test_replacing_a_law_invalidates_both_caches(self):
        wave = np.array([.1, 1., 5.])
        original = sed.redden_flux(wave, np.ones(3), self.path, .5)
        old_time = self.path.stat().st_mtime_ns
        self.path.write_text(self.path.read_text().replace('1000 5', '1000 9'))
        os.utime(self.path, ns=(old_time + 1000000000, old_time + 1000000000))
        updated = sed.redden_flux(wave, np.ones(3), self.path, .5)
        self.assertLess(updated[0], original[0])
        np.testing.assert_array_equal(updated,
                                      self.uncached_reddening(wave, np.ones(3), self.path, .5))
        self.assertEqual(sed.load_reddening_law.cache_info().misses, 2)

    def test_fit_and_likelihood_match_uncached_calculation(self):
        wave = np.geomspace(.1, 5., 50)
        flux = 1e-9 / (1 + wave)
        data = self.uncached_reddening(wave, flux, self.path, .3)
        error = .1 * flux
        with patch.object(sed, 'redden_flux', side_effect=self.uncached_reddening):
            expected_ebv = sed.fit_sed_reddening(wave, data, error, wave, flux, self.path)
            expected_score = sed.chi2reddened(wave, data, wave, flux, error, self.path, expected_ebv)
        with patch.object(sed.pd, 'read_csv', wraps=sed.pd.read_csv) as reader:
            actual_ebv = sed.fit_sed_reddening(wave, data, error, wave, flux, self.path)
            actual_score = sed.chi2reddened(wave, data, wave, flux, error, self.path, actual_ebv)
            self.assertEqual(reader.call_count, 1)
            self.assertEqual(sed.reddening_coefficients.cache_info().misses, 1)
        self.assertEqual(actual_ebv, expected_ebv)
        np.testing.assert_array_equal(actual_score, expected_score)


if __name__ == '__main__':
    unittest.main()
