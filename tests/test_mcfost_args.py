"""Exercise argument parsing and command propagation without running MCFOST."""
import __future__
import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
import io
import math
import os
from pathlib import Path
import shlex
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
DRIVERS = ('SMAC3.py', 'SMAC3_initial_design_256.py')


def extract(filename, name, namespace):
    tree = ast.parse((ROOT / filename).read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[function], type_ignores=[]), filename, 'exec',
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]


def parse_args(driver, arguments):
    tree = ast.parse((ROOT / driver).read_text())
    main = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == 'main')
    # Execute the real parser setup, stopping before any run setup or writes.
    start = next(i for i, node in enumerate(main.body)
                 if isinstance(node, ast.Assign) and node.targets[0].id == 'p')
    end = next(i for i, node in enumerate(main.body)
               if isinstance(node, ast.Assign) and node.targets[0].id == 'args')
    namespace = dict(argparse=argparse, shlex=shlex, positive_seconds=float, timeout_cost=float)
    with patch('sys.argv', [driver, '--data-root', 'demo', '--working-root', '/unused', *arguments]):
        exec(compile(ast.Module(body=main.body[start:end + 1], type_ignores=[]), driver, 'exec'), namespace)
    return namespace['args']


class McfostArgumentsTests(unittest.TestCase):
    def test_cli_defaults_single_flag_and_quoted_values(self):
        for driver in DRIVERS:
            with self.subTest(driver=driver):
                self.assertEqual(parse_args(driver, []).mcfost_args, [])
                self.assertEqual(parse_args(driver, ['--mcfost-args=-flag']).mcfost_args, ['-flag'])
                args = parse_args(driver, ['--mcfost-args=-option "path with spaces" -number -2'])
                self.assertEqual(args.mcfost_args, ['-option', 'path with spaces', '-number', '-2'])
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(driver, ['--mcfost-args=-option "unclosed'])

    def test_extra_options_reach_every_product_and_geometry_mode(self):
        for geometry in ({}, {'phantom': '/snapshot file'}, {'puffed_up_rim': True}):
            with self.subTest(geometry=geometry), tempfile.TemporaryDirectory() as directory:
                command = Mock()
                parameters = SimpleNamespace(params={'distance_pc': 100}, set_param=Mock(), save=Mock())
                run = extract('lib/obriy_mcfost.py', 'run_mcfost', {
                    'os': os, 'Path': Path, 'np': SimpleNamespace(isfinite=math.isfinite),
                    'ParaFile': Mock(return_value=parameters), 'run_mcfost_safe': command})
                fidelity = {'products': ['sed', 'vis2_1perband', 'vis2_chromatic',
                                         'pdi_V', 'pdi_I', 'pdi_H', 'alma']}
                kwargs = dict(geometry, alma_spec={'fov_mas': 500, 'npix': 32, 'wavelength_um': 870})
                with redirect_stdout(io.StringIO()):
                    run(fidelity, Path(directory) / 'model.para', Path(directory), **kwargs)
                original = command.call_args_list[:]
                command.reset_mock()
                extra = ['-option', 'path with spaces', '-flag']
                with redirect_stdout(io.StringIO()):
                    run(fidelity, Path(directory) / 'model.para', Path(directory), extra_args=extra, **kwargs)
                self.assertEqual(len(original), len(command.call_args_list))
                self.assertGreater(len(original), 40)
                for before, after in zip(original, command.call_args_list):
                    self.assertEqual(before.args, after.args)
                    self.assertEqual(before.kwargs['logfile'], after.kwargs['logfile'])
                    self.assertEqual(after.kwargs['options'], before.kwargs.get('options', []) + extra)
                self.assertEqual(extra, ['-option', 'path with spaces', '-flag'])

    def test_trial_and_final_model_forward_the_same_arguments(self):
        class Config(dict):
            config_id = 1

        for driver in DRIVERS:
            for extra in (None, ['-option', 'path with spaces']):
                with self.subTest(driver=driver, extra=extra):
                    args = SimpleNamespace(puffed_up_rim=False, tapered_edge_p1_eq_p2=False,
                                           fidelity_settings={})
                    if extra is not None:
                        args.mcfost_args = extra
                    fidelity = {'stage': 'sed', 'products': ['sed']}
                    runner = Mock()
                    obm = SimpleNamespace(run_mcfost=runner,
                                          write_mcfost_paramfile=Mock(return_value=Path('/unused/model.para')),
                                          load_and_score_outputs=Mock(return_value=(1., {})))
                    namespace = dict(obm=obm, Path=Path,
                                     prepare_model_config=lambda cfg, enabled: dict(cfg),
                                     map_budget_to_fidelity=lambda *a: fidelity,
                                     make_unique_config_trial_dir=lambda *a: Path('/unused/trial'))
                    objective = extract(driver, 'objective', namespace)
                    final = extract(driver, 'final_model', namespace)
                    with redirect_stdout(io.StringIO()):
                        objective(Config(), 1, 1, {}, '/unused', args)
                        final({}, 1, 1, fidelity_result=fidelity, par_path=Path('/unused/model.para'),
                              results_dir=Path('/unused/results'), data_arg={}, args=args, incumbent={})
                    self.assertEqual(runner.call_count, 2)
                    for call in runner.call_args_list:
                        self.assertEqual(call.kwargs['extra_args'], extra)


if __name__ == '__main__':
    unittest.main()
