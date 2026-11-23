"""Combined panels must preserve each objective/pool's original ranges."""
import json
from pathlib import Path
import sys
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/post-processing'))
from model_analysis_utils import plot_observable_ranges


class ObservableRangeTests(unittest.TestCase):
    def metrics(self):
        rows = []
        for objective, key, median in [('SED', 'shared', 2.), ('PDI', 'shared', 4.),
                                       ('INT', 'band', 6.), ('INT', 'chromatic', 8.)]:
            for parameter, kind in [('radius', 'linear'), ('mass', 'log10'),
                                    ('category', 'categorical')]:
                rows.append(dict(view='available_per_objective', scope='pooled',
                    mode='allowance', level=.5, objective=objective, score_pool_key=key,
                    parameter=parameter, kind=kind, supported=key != 'chromatic',
                    median=median, median_in_parameter_units=median,
                    q10_in_parameter_units=median-1, q25_in_parameter_units=median-.5,
                    q75_in_parameter_units=median+.5, q90_in_parameter_units=median+1,
                    category_fractions=json.dumps({'a': .25, 'b': .75})))
        # These rows must not become extra plotted ranges.
        rows += [dict(rows[0], scope='history1'),
                 dict(rows[0], view='shared_per_comparison'),
                 dict(rows[0], level=.1)]
        return pd.DataFrame(rows)

    def test_all_objectives_share_axes_without_merging_pools(self):
        metrics = self.metrics()
        original = metrics.copy(deep=True)
        figures, shown = plot_observable_ranges(metrics, ['radius', 'mass', 'category'],
            ['PDI', 'SED', 'INT'], panels_per_page=2)
        self.assertEqual(len(figures), 2)
        self.assertEqual(len(shown), 12)
        expected = ['PDI', 'SED', 'INT / pool 1', 'INT / pool 2']
        self.assertEqual(shown.subset.drop_duplicates().tolist(), expected)
        numeric = shown.query("parameter == 'radius'")
        self.assertEqual(numeric.median_in_parameter_units.tolist(), [4., 2., 6., 8.])
        self.assertEqual(numeric.score_pool_key.tolist(), ['shared', 'shared', 'band', 'chromatic'])
        for fig in figures:
            fig.canvas.draw()
            for ax in fig.axes:
                if ax.get_visible():
                    self.assertEqual([t.get_text() for t in ax.get_xticklabels()], expected)
            plt.close(fig)
        segments = figures[0].axes[0].collections[0].get_segments()
        np.testing.assert_allclose([segment[:, 1] for segment in segments],
                                   [[3, 5], [1, 3], [5, 7], [7, 9]])
        self.assertEqual(figures[0].axes[1].get_yscale(), 'log')
        pd.testing.assert_frame_equal(metrics, original)

    def test_best_stars_use_saved_values_for_each_objective_and_pool(self):
        metrics = self.metrics()
        metrics['best_parameter_values'] = metrics.apply(
            lambda row: json.dumps(['b'] if row['kind'] == 'categorical'
                                   else [row['median'] - 1.5, row['median'] + 1.5]), axis=1)
        original = metrics.copy(deep=True)
        figures, _ = plot_observable_ranges(metrics, ['radius', 'mass', 'category'],
            ['PDI', 'SED', 'INT'], panels_per_page=4)
        figure = figures[0]
        try:
            figure.canvas.draw()
            for ax in figure.axes[:2]:
                stars = next(c for c in ax.collections if c.get_label() == 'Best score (all ties)')
                np.testing.assert_allclose(stars.get_offsets(),
                    [[0, 2.5], [0, 5.5], [1, .5], [1, 3.5],
                     [2, 4.5], [2, 7.5], [3, 6.5], [3, 9.5]])
                self.assertIn('Best score (all ties)', ax.get_legend_handles_labels()[1])
            self.assertEqual(figure.axes[1].get_yscale(), 'log')
            category = figure.axes[2]
            stars = next(c for c in category.collections if c.get_label() == 'Best score (all ties)')
            np.testing.assert_allclose(stars.get_offsets(), [[0, .75], [1, .75], [2, .75], [3, .75]])
            self.assertEqual([text.get_text() for text in category.texts], ['b'] * 4)
            pd.testing.assert_frame_equal(metrics, original)
        finally:
            plt.close(figure)

    def test_empty_display_and_duplicate_rows(self):
        figures, rows = plot_observable_ranges(self.metrics(), ['radius'], [])
        self.assertEqual(figures, [])
        self.assertTrue(rows.empty)
        metrics = self.metrics()
        with self.assertRaisesRegex(ValueError, 'one range'):
            plot_observable_ranges(pd.concat([metrics, metrics.iloc[:1]]), ['radius'], ['SED'])


if __name__ == '__main__':
    unittest.main()
