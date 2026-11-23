"""Check scoring an existing model without running or replacing the simulation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import score_model
import SMAC3


class ScoreModelTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model_dir = self.root / "smac_results"
        self.model_dir.mkdir()
        (self.model_dir / "model.para").write_text("existing model parameters\n")
        (self.model_dir / "evaluation.json").write_text("original evaluation\n")
        self.fidelity_path = self.root / "fidelity.txt"
        self.fidelity_path.write_text(
            "fidelity_stages:\n"
            "- name: sed_only\n  products: [sed]\n"
            "- name: joint\n  products: [sed, alma]\n")
        self.parameters = {"disk_pa": "37", "zone_1_Rc": "40"}
        self.pipeline = SimpleNamespace(
            ParaFile=Mock(return_value=SimpleNamespace(params=self.parameters)),
            run_mcfost=Mock(),
            load_and_score_outputs=Mock(return_value=(12.5, {"sed": 10, "alma": 2.5})),
        )
        self.loader = Mock(return_value={"observations": "loaded by the shared loader"})
        # Exercise the real load_pipeline return contract; mock only I/O and scoring.
        for pipeline_patch in (patch.object(SMAC3, "load_data", self.loader),
                               patch.object(SMAC3, "obm", self.pipeline)):
            pipeline_patch.start()
            self.addCleanup(pipeline_patch.stop)
        self.arguments = ["--model-dir", str(self.model_dir),
                          "--fidelity-config", str(self.fidelity_path)]

    def test_scores_existing_outputs_and_preserves_original_run(self):
        report = score_model.main(self.arguments)
        self.pipeline.run_mcfost.assert_not_called()
        self.pipeline.ParaFile.assert_called_once_with(str(self.model_dir / "model.para"))
        self.loader.assert_called_once_with("demo_ozstar", str(self.model_dir), ["sed", "alma"])
        call = self.pipeline.load_and_score_outputs.call_args
        self.assertEqual(call.args[1], self.model_dir)
        self.assertIs(call.args[2], self.loader.return_value)
        self.assertTrue(call.args[3].plot_intermediate)
        self.assertEqual(call.args[4], {"disk_pa": 37., "zone_1_Rc": 40.})
        saved = json.loads((self.model_dir / "scoring.json").read_text())
        self.assertEqual(saved["cost"], report["cost"])
        self.assertEqual(saved["additional_info"], {"sed": 10, "alma": 2.5})
        self.assertEqual(saved["status"], "SUCCESS")
        self.assertEqual((self.model_dir / "model.para").read_text(), "existing model parameters\n")
        self.assertEqual((self.model_dir / "evaluation.json").read_text(), "original evaluation\n")

    def test_selected_stage_and_scoring_options_are_forwarded(self):
        score_model.main(self.arguments + [
            "--stage", "sed_only", "--no-plot-intermediate",
            "--overresolved_flux_fit_for_interferometry", "2.2"])
        self.loader.assert_called_once_with("demo_ozstar", str(self.model_dir), ["sed"])
        args = self.pipeline.load_and_score_outputs.call_args.args[3]
        self.assertFalse(args.plot_intermediate)
        self.assertEqual(args.overresolved_flux_fit_for_interferometry, 2.2)

    def test_pdi_observation_profiles_use_the_existing_model_grid(self):
        self.fidelity_path.write_text("fidelity_stages:\n- name: pdi\n  products: [pdi_V]\n")
        self.parameters.update(grid_nx="1000", grid_ny="1000", grid_size="800", distance_pc="1220")
        score_model.main(self.arguments + [
            "--pdi-radial-bin-mas", "30", "--correct-unresolved-polarimetry",
            "--unresolved-correction-radius-px", "3"])
        self.loader.assert_called_once_with(
            "demo_ozstar", str(self.model_dir), ["pdi_V"],
            pdi_grid=self.parameters, pdi_radial_bin_mas=30.)
        args = self.pipeline.load_and_score_outputs.call_args.args[3]
        self.assertTrue(args.correct_unresolved_polarimetry)
        self.assertEqual(args.unresolved_correction_radius_px, 3.)

    def test_reddening_for_selected_stage_without_sed(self):
        # Other stages may contain sed; only the selected stage controls scoring.
        self.fidelity_path.write_text(
            "fidelity_stages:\n- name: sed_only\n  products: [sed]\n"
            "- name: narrow\n  products: [vis2_1perband]\n")
        original_fidelity = self.fidelity_path.read_text()
        for ebv in (None, 0., 0.3):
            with self.subTest(ebv=ebv):
                self.loader.reset_mock()
                options = [] if ebv is None else ["--ebv", str(ebv)]
                score_model.main(self.arguments + options)
                self.loader.assert_called_once_with(
                    "demo_ozstar", str(self.model_dir), ["vis2_1perband"])
                call = self.pipeline.load_and_score_outputs.call_args
                self.assertEqual(call.args[0]["products"], ["vis2_1perband"])
                self.assertEqual(call.args[3].ebv, ebv)
                saved = json.loads((self.model_dir / "scoring.json").read_text())
                self.assertEqual(saved["fidelity"]["products"], ["vis2_1perband"])
                self.assertEqual(saved["arguments"]["ebv"], ebv)
                self.assertEqual(self.fidelity_path.read_text(), original_fidelity)

    def test_fixed_reddening_rejected_when_selected_products_include_sed(self):
        for ebv in ("0", "0.3"):
            with self.subTest(ebv=ebv), self.assertRaises(SystemExit):
                score_model.main(self.arguments + ["--ebv", ebv])
        self.pipeline.ParaFile.assert_not_called()
        self.loader.assert_not_called()

    def test_invalid_reddening_and_product_override_rejected(self):
        self.fidelity_path.write_text("fidelity_stages:\n- name: narrow\n  products: [vis2_1perband]\n")
        for options in (["--skip-sed"], *(["--ebv=" + value]
                       for value in ("-0.1", "nan", "inf", "-inf", "invalid"))):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                score_model.main(self.arguments + options)
        self.pipeline.ParaFile.assert_not_called()
        self.loader.assert_not_called()

    def test_failures_do_not_leave_a_successful_score(self):
        for loss, info in [(1e99, {"failure": "missing_sed_output"}), (float("nan"), {})]:
            with self.subTest(loss=loss):
                # A previous successful scoring report must not survive a failed attempt.
                (self.model_dir / "scoring.json").write_text('{"status": "SUCCESS", "cost": 0}')
                self.pipeline.load_and_score_outputs.return_value = (loss, info)
                with self.assertRaises(RuntimeError):
                    score_model.main(self.arguments)
                saved = json.loads((self.model_dir / "scoring.json").read_text())
                self.assertEqual(saved["status"], "FAILED")
                self.assertNotIn("cost", saved)

    def test_invalid_inputs_fail_before_loading_observations(self):
        with self.assertRaisesRegex(ValueError, "Unknown stage"):
            score_model.main(self.arguments + ["--stage", "missing"])
        with self.assertRaises(SystemExit):
            score_model.main(self.arguments + ["--correct-unresolved-polarimetry"])
        (self.model_dir / "model.para").unlink()
        with self.assertRaisesRegex(ValueError, "Input file does not exist"):
            score_model.main(self.arguments)
        self.loader.assert_not_called()
        self.pipeline.load_and_score_outputs.assert_not_called()
        self.pipeline.run_mcfost.assert_not_called()


if __name__ == "__main__":
    unittest.main()
