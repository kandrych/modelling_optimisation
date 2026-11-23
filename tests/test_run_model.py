"""Exercise the standalone driver without launching expensive MCFOST models."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from lib import obriy_mcfost as mcfost
import run_model


class RunModelTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.para = self.root / "chosen.para"
        self.para.write_bytes(b"supplied physical parameters\n")
        (self.root / "fidelity.txt").write_text(
            "eta: 3\nfidelity_stages:\n"
            "- name: sed_only\n  products: [sed]\n"
            "- name: joint\n  products: [sed, alma]\n")
        self.parameters = {"disk_pa": "17.5", "zone_1_Rc": "40", "zone_1_Rin": "3",
                           "nbr_photons_eq_th": "1e7"}
        self.run_mcfost = mcfost.run_mcfost
        self.pipeline = SimpleNamespace(
            ParaFile=Mock(return_value=SimpleNamespace(params=self.parameters)),
            run_mcfost=Mock(),
            load_and_score_outputs=Mock(side_effect=AssertionError("Scoring must not run")),
        )
        self.alma_spec = {"npix": 64, "wavelength_um": 870, "fov_mas": 100}
        self.loader = Mock(return_value=self.alma_spec)
        for name, replacement in vars(self.pipeline).items():
            patcher = patch.object(mcfost, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.real_alma_loader = run_model.load_alma_spec
        loader_patch = patch.object(run_model, "load_alma_spec", self.loader)
        loader_patch.start()
        self.addCleanup(loader_patch.stop)
        self.addCleanup(self.pipeline.load_and_score_outputs.assert_not_called)
        self.executable_patch = patch.object(run_model.shutil, "which", return_value="/fake/mcfost")
        self.executable_patch.start()
        self.addCleanup(self.executable_patch.stop)

    def args(self, *extra):
        return run_model.parse_args(["--working-root", str(self.root), *extra])

    def test_selected_model_is_simulated_without_scores(self):
        original = self.para.read_bytes()
        report = run_model.evaluate(self.args())
        output = self.root / "model_results"
        self.assertEqual(self.para.read_bytes(), original)
        self.assertEqual((output / "model.para").read_bytes(), original)
        self.loader.assert_called_once_with("demo_ozstar")
        call = self.pipeline.run_mcfost.call_args
        self.assertEqual(call.args[1], output / "model.para")
        self.assertIs(call.args[3], False)
        self.assertIsNone(call.args[4])
        self.assertEqual(call.args[5], self.parameters)
        self.assertEqual(call.kwargs["alma_spec"], self.alma_spec)
        saved = json.loads((output / "evaluation.json").read_text())
        self.assertEqual(saved["status"], "SUCCESS")
        self.assertNotIn("cost", report)
        self.assertNotIn("additional_info", saved)
        self.assertGreaterEqual(saved["elapsed_seconds"], 0)
        self.assertFalse((output / "data_figures").exists())

    def test_earlier_stage_needs_no_observations_and_copies_local_input(self):
        (self.root / "inputs").mkdir()
        (self.root / "inputs/waves.dat").write_text("1.0\n2.0\n")
        self.parameters["wavelength_file"] = "inputs/waves.dat"
        run_model.evaluate(self.args("--stage", "sed_only", "--puffed-up-rim", "0.1", "5", "2"))
        output = self.root / "model_results"
        self.loader.assert_not_called()
        self.assertEqual((output / "inputs/waves.dat").read_text(), "1.0\n2.0\n")
        call = self.pipeline.run_mcfost.call_args
        self.assertIs(call.args[3], True)
        self.assertEqual(call.args[5]["puffed_r_rim"], 5)
        self.assertEqual(call.args[5]["puffed_h_rim_over_h0"], 0.1)
        self.assertEqual(call.args[5]["puffed_delta_r"], 2)
        self.assertIsNone(call.kwargs["alma_spec"])

    def test_existing_output_is_not_reused(self):
        output = self.root / "model_results"
        output.mkdir()
        sentinel = output / "valuable_result"
        sentinel.write_text("keep me")
        with self.assertRaisesRegex(ValueError, "already exists"):
            run_model.evaluate(self.args())
        self.assertEqual(sentinel.read_text(), "keep me")
        self.pipeline.run_mcfost.assert_not_called()

    def test_pdi_and_interferometry_need_no_observations(self):
        (self.root / 'fidelity.txt').write_text(
            'fidelity_stages:\n- name: images\n  products: [pdi_V, vis2_chromatic]\n')
        run_model.evaluate(self.args('--data-root', 'ar_pup_ozstar'))
        self.loader.assert_not_called()
        call = self.pipeline.run_mcfost.call_args
        self.assertEqual(call.args[0]['products'], ['pdi_V', 'vis2_chromatic'])
        self.assertIsNone(call.kwargs['alma_spec'])

    def test_ambiguous_para_and_unknown_stage_fail_before_execution(self):
        (self.root / "another.para").write_text("different model")
        with self.assertRaisesRegex(ValueError, "--para-file"):
            run_model.evaluate(self.args())
        with self.assertRaisesRegex(ValueError, "Unknown stage"):
            run_model.evaluate(self.args("--para-file", "chosen.para", "--stage", "missing"))
        self.pipeline.run_mcfost.assert_not_called()

    def test_mcfost_failure_is_recorded_and_raised(self):
        self.pipeline.run_mcfost.side_effect = RuntimeError("MCFOST failed")
        with self.assertRaisesRegex(RuntimeError, "MCFOST failed"):
            run_model.evaluate(self.args())
        saved = json.loads((self.root / "model_results/evaluation.json").read_text())
        self.assertEqual(saved["status"], "FAILED")
        self.assertEqual(saved["error"]["message"], "MCFOST failed")
        self.assertNotIn("cost", saved)

    def test_scoring_options_are_removed(self):
        for option in ("--plot-intermediate",
                       "--correct-unresolved-polarimetry", "--unresolved-correction-radius-px=3",
                       "--pdi-radial-bin-mas=30", "--overresolved_flux_fit_for_interferometry=2"):
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args(option)

    def test_phantom_snapshot_reaches_every_mcfost_command_without_optimisation(self):
        snapshot = self.root / "snapshot_00042"
        snapshot.write_bytes(b"phantom snapshot")
        (self.root / "fidelity.txt").write_text(
            "fidelity_stages:\n- name: images\n  products: [sed, vis2_1perband, pdi_H]\n")
        self.parameters.update(grid_nx='1000', grid_ny='1000', grid_size='800.', distance_pc='1220.')
        self.pipeline.run_mcfost.side_effect = self.run_mcfost
        with patch.object(mcfost, "run_mcfost_safe") as execute:
            run_model.evaluate(self.args("--phantom", snapshot.name))
        self.assertGreaterEqual(execute.call_count, 6)
        for call in execute.call_args_list:
            options = call.kwargs["options"]
            self.assertEqual(options[options.index("-phantom") + 1], str(snapshot))
        saved = json.loads((self.root / "model_results/evaluation.json").read_text())
        self.assertEqual(saved["arguments"]["phantom"], str(snapshot))

    def test_extra_arguments_are_parsed_and_invalid_quotes_fail_early(self):
        self.assertEqual(self.args().mcfost_args, [])
        self.assertEqual(self.args("--mcfost-args=-fix_star").mcfost_args, ["-fix_star"])
        self.assertEqual(self.args('--mcfost-args=-option "path with spaces" -number -2').mcfost_args,
                         ["-option", "path with spaces", "-number", "-2"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args('--mcfost-args=-option "unclosed')
        self.assertFalse((self.root / "model_results").exists())

    def test_extra_arguments_reach_every_command_and_are_recorded(self):
        (self.root / "fidelity.txt").write_text(
            "fidelity_stages:\n- name: images\n  products: [sed, vis2_1perband, pdi_H]\n")
        self.parameters.update(grid_nx='1000', grid_ny='1000', grid_size='800.', distance_pc='1220.')
        self.pipeline.run_mcfost.side_effect = self.run_mcfost
        with patch.object(mcfost, "run_mcfost_safe") as execute:
            run_model.evaluate(self.args("--mcfost-args=-fix_star"))
        self.assertEqual(execute.call_count, 7)
        for call in execute.call_args_list:
            self.assertEqual(call.kwargs["options"][-1], "-fix_star")
        saved = json.loads((self.root / "model_results/evaluation.json").read_text())
        self.assertEqual(saved["arguments"]["mcfost_args"], ["-fix_star"])

    def test_missing_phantom_fails_before_creating_output(self):
        with self.assertRaisesRegex(ValueError, "Phantom snapshot does not exist"):
            run_model.evaluate(self.args("--phantom", "missing_snapshot"))
        self.assertFalse((self.root / "model_results").exists())
        self.pipeline.run_mcfost.assert_not_called()

    def test_phantom_and_puffed_rim_are_separate_geometry_modes(self):
        with self.assertRaises(SystemExit):
            self.args("--phantom", "snapshot", "--puffed-up-rim", "0.1", "5", "2")

    def test_alma_geometry_uses_only_the_header_and_shared_grid_rules(self):
        from astropy.io import fits
        from lib.obriy_alma import alma_image_spec

        header = {"NAXIS": 3, "NAXIS1": 64, "NAXIS2": 64, "NAXIS3": 1,
                  "CTYPE3": "FREQ", "CRVAL3": 345e9, "CRPIX3": 1, "CDELT3": 1e9,
                  "CUNIT3": "Hz", "CDELT1": -2 / 3600000, "CDELT2": 2 / 3600000,
                  "CUNIT1": "deg", "CUNIT2": "deg", "CRPIX1": 32.5, "CRPIX2": 32.5,
                  "BMAJ": 40 / 3600000, "BMIN": 30 / 3600000, "BPA": 20}
        # The evaluator uses a mock metadata loader; test the real loader separately.
        with patch.object(fits, "getheader", return_value=header) as read_header, \
             patch.object(fits, "getdata", side_effect=AssertionError("No observation pixels needed")):
            spec = self.real_alma_loader("demo_ozstar")
        self.assertEqual(spec, alma_image_spec(header))
        self.assertEqual(read_header.call_count, 1)
        with self.assertRaisesRegex(ValueError, "No ALMA image header"):
            self.real_alma_loader("ar_pup_ozstar")


if __name__ == "__main__":
    unittest.main()
