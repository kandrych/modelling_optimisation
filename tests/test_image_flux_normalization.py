"""Numerical image-only interferometry with real FITS, FFT and component calculations."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import distroi
import numpy as np
from astropy.io import fits
from distroi.auxiliary import constants
from distroi.data.oi_container import OIContainer

from lib import obriy_interferometry as obi
from lib import obriy_mcfost as mcfost
from lib.obriy_sed import redden_flux


def observations(wavelength, correlated=True):
    data = OIContainer(None)
    data.vis_in_fcorr = correlated
    for field in ("v_wave", "v2_wave", "t3_wave"):
        setattr(data, field, np.full(2, wavelength, dtype=np.float64))
    for field in ("v_uf", "v_vf", "v2_uf", "v2_vf", "t3_uf1", "t3_vf1",
                  "t3_uf2", "t3_vf2", "t3_uf3", "t3_vf3", "v_base", "v2_base", "t3_bmax"):
        setattr(data, field, np.zeros(2))
    for field in ("v", "v2", "v_err", "v2_err", "t3_phierr"):
        setattr(data, field, np.ones(2))
    data.t3_phi = np.zeros(2)
    return data


class ImageFluxNormalizationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fluxes = {1.65: 10., 2.2: 18., 3.5: 25., 10.0: 40.}
        for wavelength, flux in self.fluxes.items():
            self.write_image(wavelength, flux)
        self.normalization = obi.load_image_flux_normalization(self.root, list(self.fluxes), 2.2)

    def write_image(self, wavelength, flux):
        folder = self.root / f"data_{wavelength}"
        folder.mkdir(exist_ok=True)
        yy, xx = np.indices((16, 16))
        profile = np.exp(-((xx - 7.5)**2 + (yy - 7.5)**2) / 8)
        # MCFOST stores lambda F_lambda per pixel in W/m^2. 1 Jy = 1e-26 W/m^2/Hz.
        frequency = constants.SPEED_OF_LIGHT / (wavelength * 1e-6)
        image = flux * 1e-26 * frequency * profile / profile.sum()
        planes = np.zeros((8, 1, 1, 16, 16))
        planes[0, 0, 0] = image
        header = fits.Header({"WAVE": wavelength, "CDELT1": -1 / 3.6e6, "CDELT2": 1 / 3.6e6})
        fits.PrimaryHDU(planes, header).writeto(folder / "RT.fits.gz", overwrite=True)

    def secondary_flux(self, wavelength):
        # Independent Planck F_nu ratio, normalized to 3.9% of the H-band total.
        nu = constants.SPEED_OF_LIGHT / (wavelength * 1e-6)
        nu_h = constants.SPEED_OF_LIGHT / (1.65e-6)
        h_over_kt = 6.62607015e-34 / (1.380649e-23 * 4000.)
        return 10. * .039 / .961 * (nu / nu_h)**3 * np.expm1(h_over_kt * nu_h) / np.expm1(h_over_kt * nu)

    def test_image_flux_units_and_background_interpolation(self):
        self.assertAlmostEqual(self.normalization["reference_flux_jy"], 10.)
        self.assertAlmostEqual(self.normalization["secondary_reference_flux_jy"], 10. * .039 / .961)
        value = obi.load_image_flux_normalization(self.root, list(self.fluxes), (1.65 + 2.2) / 2)
        self.assertAlmostEqual(value["background_reference_flux_jy"], 14.)
        for wavelength in (1., 20., float("nan")):
            with self.subTest(wavelength=wavelength), self.assertRaises(ValueError):
                obi.load_image_flux_normalization(self.root, list(self.fluxes), wavelength)

    def test_secondary_absolute_flux_and_background_are_consistent_across_bands(self):
        for wavelength, flux in self.fluxes.items():
            img = distroi.read_image_mcfost(str(self.root / f"data_{wavelength}/RT.fits.gz"))
            for fraction in (None, 0., .2):
                with self.subTest(wavelength=wavelength, fraction=fraction):
                    result = obi.calc_observables_with_secondary(
                        observations(wavelength), [img], None, fraction,
                        None if fraction is None else 2.2, image_normalization=self.normalization)
                    intrinsic = flux + self.secondary_flux(wavelength)
                    # A fully overresolved background contributes no correlated flux.
                    np.testing.assert_allclose(result.v, intrinsic, rtol=1e-10)
                    background = 0. if fraction is None else (
                        fraction / (1 - fraction) * (18. + self.secondary_flux(2.2)) * (wavelength / 2.2)**2)
                    np.testing.assert_allclose(result.v2, (intrinsic / (intrinsic + background))**2, rtol=1e-10)

    def test_reddening_changes_correlated_flux_only_and_does_not_mutate_images(self):
        image = distroi.read_image_mcfost(str(self.root / "data_10.0/RT.fits.gz"))
        original = image.img.copy()
        data = observations(10.)
        plain = obi.calc_observables_with_secondary(data, [image], None, image_normalization=self.normalization)
        red = obi.calc_observables_with_secondary(data, [image], None, ebminv=.3,
                                                  image_normalization=self.normalization)
        law = str(Path(obi.__file__).resolve().parent.parent / "utils/ISMreddening_law_Cardelli1989.dat")
        np.testing.assert_allclose(red.v, redden_flux(data.v_wave, plain.v, law, .3))
        np.testing.assert_array_equal(red.v2, plain.v2)
        np.testing.assert_array_equal(image.img, original)

    def test_real_wrappers_and_plots_work_without_sed(self):
        data = observations(2.2)
        data.v[:] = 18. + self.secondary_flux(2.2)
        with patch.object(distroi, "read_sed_mcfost", side_effect=AssertionError("SED was read")), \
                patch.object(obi, "oi_container_plot_data_vs_model") as plot:
            score = obi.monochromatic_chi(str(self.root), "data_2.2/", data, vistype="vis",
                                         plot=True, image_normalization=self.normalization)
            self.assertAlmostEqual(score[0], 0., places=18)
            self.assertEqual(plot.call_count, 2)
            score = obi.monochromatic_chi_with_background(
                str(self.root), "data_2.2/", data, wave_for_background=2.2,
                frac_for_background=.2, vistype="vis", plot=True, extra_title="test",
                image_normalization=self.normalization)
            self.assertAlmostEqual(score[0], 0., places=18)
            # Exercise the fitted-background objective as well as a supplied fraction.
            data.v2[:] = .8**2
            fitted = obi.monochromatic_chi_with_background(
                str(self.root), "data_2.2/", data, wave_for_background=2.2,
                image_normalization=self.normalization)
            self.assertAlmostEqual(fitted[-1], .2, places=4)
            chromatic = obi.chromatic_chi(
                str(self.root), ["data_1.65", "data_2.2", "data_3.5"], data,
                vistype="vis", plot=True, image_normalization=self.normalization)
            self.assertAlmostEqual(chromatic[0], 0., places=18)
            chromatic = obi.chromatic_chi(
                str(self.root), ["data_1.65", "data_2.2", "data_3.5"], data,
                wave_for_background=2.2, image_normalization=self.normalization)
            self.assertLess(chromatic[0], 1e-8)
            chromatic = obi.chromatic_chi(
                str(self.root), ["data_1.65", "data_2.2", "data_3.5"], data,
                wave_for_background=2.2, frac_for_background=.2,
                image_normalization=self.normalization)
            self.assertAlmostEqual(chromatic[0], 0., places=18)
        self.assertFalse((self.root / "data_th").exists())

    def test_full_shared_scorer_reads_images_without_a_synthetic_sed(self):
        from types import SimpleNamespace
        instruments = dict(zip(("pionier", "gravity", "matisse_l", "matisse_n"),
                               (observations(w, w == 10.) for w in self.fluxes)))
        args = SimpleNamespace(plot_intermediate=False, ebv=.3,
                               overresolved_flux_fit_for_interferometry=None)
        with patch.object(distroi, "read_sed_mcfost", side_effect=AssertionError("SED was read")), \
                redirect_stdout(io.StringIO()):
            loss, info = mcfost.load_and_score_outputs(
                {"stage": "images", "products": ["vis2_1perband"]}, self.root,
                {"interferometry": {"vis2_1perband": instruments}}, args, {})
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(info["interferometry_normalization"]["source"], "image_integrated_flux")
        self.assertEqual(info["reddening"], {"ebv": .3, "source": "supplied"})
        self.assertNotIn("sed", info)
        # Fidelity selection, not file existence, controls the normalization.
        (self.root / "data_th").mkdir()
        (self.root / "data_th/sed_rt.fits.gz").write_text("must not be read")
        with patch.object(distroi, "read_sed_mcfost", side_effect=AssertionError("SED was read")), \
                redirect_stdout(io.StringIO()):
            repeated = mcfost.load_and_score_outputs(
                {"stage": "images", "products": ["vis2_1perband"]}, self.root,
                {"interferometry": {"vis2_1perband": instruments}}, args, {})
        self.assertEqual(repeated, (loss, info))

    def test_missing_or_invalid_reference_image_has_clear_failure(self):
        path = self.root / "data_1.65/RT.fits.gz"
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            obi.load_image_flux_normalization(self.root, list(self.fluxes))
        for flux in (0., -1., float("nan")):
            self.write_image(1.65, flux)
            with self.subTest(flux=flux), self.assertRaisesRegex(ValueError, "finite and positive"):
                obi.load_image_flux_normalization(self.root, list(self.fluxes))


if __name__ == "__main__":
    unittest.main()
