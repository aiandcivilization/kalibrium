# Visualization

> Editorial matplotlib style engine, static study charts, imbalance/overfitting/probabilistic diagnostic plots, cascade charts, and galleries.

- **Namespace:** `kalibrium.viz`
- **Modules:** `12` · **Classes:** `0` · **Functions:** `85` · **Lines:** `6,960`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `kalibrium.plot_style` | 1406 | 0 | 50 | One editorial style engine for every kalibrium chart. |
| `kalibrium.viz_plots.common` | 240 | 0 | 1 | Shared imports, style re-exports, and headline chart for ``kalibrium.plots``. |
| `kalibrium.viz_plots.confusion` | 297 | 0 | 2 | Confusion matrix panels and side-by-side comparison charts. |
| `kalibrium.viz_plots.classification` | 632 | 0 | 3 | Period metric trends, per-class bars, and class distributions. |
| `kalibrium.viz_plots.calibration` | 437 | 0 | 3 | Reliability diagrams, conformal coverage curves, and set-size histograms. |
| `kalibrium.viz_plots.comparison` | 819 | 0 | 5 | Learning curves, leaderboards, stacked shares, dataset diffs, and benchmarks. |
| `kalibrium.viz_ml.imbalance` | 554 | 0 | 3 | Imbalance diagnostics, confusion triples, and class-weight charts. |
| `kalibrium.viz_ml.overfitting` | 431 | 0 | 3 | Overfitting curves, CV fold stability, and adversarial validation plots. |
| `kalibrium.viz_ml.probabilistic` | 686 | 0 | 7 | Predicted-vs-actual, residual, interval coverage, PIT, and pinball plots. |
| `kalibrium.plots_pipeline` | 831 | 0 | 5 | Charts for a multi-stage cascade benchmark. |
| `kalibrium.plots_gallery` | 291 | 0 | 2 | End-to-end gallery of every chart in :mod:`kalibrium.plots`. |
| `kalibrium.plots_ml_gallery` | 336 | 0 | 1 | End-to-end gallery of every chart in :mod:`kalibrium.plots_ml`. |

## `kalibrium.plot_style`

One editorial style engine for every kalibrium chart.

*Source:* `src/kalibrium/plot_style.py` (1406 lines)

### Functions

- **`register_fonts()`**: Register the bundled Inter TTFs once and resolve the best family.
- **`font_report()`**: Resolved font state: family, file, bundled?, tabular available?
- **`active_font()`**: Family actually used by rcParams (``Inter`` when the bundle loaded).
- **`tabular_family()`**: Family for numeric labels, tabular when the bundled variant exists.
- **`numeric_properties(size, weight)`**: ``fontproperties`` kwargs for a numeric label (tabular when available).
- **`set_preset(name)`**: Select ``report`` (default) or ``slide`` and reinstall the rcParams.
- **`get_preset()`**
- **`preset_size(tier)`**: Size of one text tier: ``title``, ``body``, ``note`` or ``display``.
- **`size(tier)`**
- **`figsize(width, height)`**: Scale a base canvas for the active preset.
- **`apply_style(preset)`**: Install the charter into matplotlib's global rcParams.
- **`ensure_style()`**
- **`save_figure(fig, path, dpi)`**: Write ``fig`` to ``path`` (PNG unless another suffix is given).
- **`canvas(figsize_in, *, rows, cols, top, bottom, left, right, wspace, hspace, height_ratios)`**: Create a preset-scaled figure with a fixed grid of axes.
- **`setup(ax, figsize_in, **margins)`**: Return ``(figure, axis, own_figure)`` for a single-panel chart.
- **`axes_style(ax, grid_axis)`**: Recessive frame: no spines, one grid axis, no tick marks.
- **`baseline_zero(ax, axis)`**: Light zero baseline for bars anchored at zero.
- **`hide_frame(ax)`**
- **`tabularize_ticks(fig)`**: Switch numeric tick labels to the tabular Inter variant.
- **`frame(fig, title, subtitle, note, *, title_color, subtitle_color, note_color, x)`**: Draw the editorial header and footer around the axes of ``fig``.
- **`finish(fig, ax, own, title, subtitle, footnote)`**: Title block on the figure when we own it, on the axis when borrowed.
- **`numeric_text(ax, x, y, text, *, tier, color, ha, va, weight, **kwargs)`**: One numeric label in the tabular variant, sized from a text tier.
- **`panel_title(ax, text)`**: Small grey panel heading, left aligned, in the body tier.
- **`format_periods(periods)`**: Short period labels: ``Jan`` / ``Jan 25`` / ``2025-01`` / ``12``.
- **`rotate_labels_if_needed(ax, labels, *, fontsize, threshold)`**: Rotate x tick labels 30 degrees only when they would collide.
- **`get_active_family()`**
- **`is_rate(values, name, ylabel)`**: True when an axis carries a proportion that must read in percent.
- **`percent(value, decimals)`**: ``0.754`` -> ``75.4%``; non-finite -> ``n/a``.
- **`points(value, decimals)`**: Signed percentage-point difference: ``+2.3 pts``.
- **`fmt_number(value, decimals)`**
- **`fmt_int(value)`**
- **`fmt_value(value, decimals)`**
- **`rate_label(text)`**: Add ``(%)`` to a rate axis label unless the unit is already stated.
- **`percent_axis(ax, axis, *, values, decimals)`**: Format one axis as percent; pick 0 or 1 decimal from the spread.
- **`rate_axis(ax, axis, values, *, name, ylabel)`**: Apply the percent formatter when the values are a rate.
- **`format_rate(value, decimals)`**: Rate label with one decimal: ``75.4%``.
- **`pretty(name)`**: Readable label: ``macro_f1`` -> ``Macro F1``, ``catboost`` -> ``CatBoost``.
- **`luminance(color)`**: WCAG relative luminance of a hex colour.
- **`contrast_ratio(a, b)`**
- **`readable_on(color)`**: Best text colour on a filled cell: white or near-black, WCAG-aware.
- **`accent_colors(count, focus, *, context, accent)`**: One accent on the focus item(s), context grey everywhere else.
- **`series_colors(count, *, focus, categorical, context)`**: Accent mode by default; the categorical order on explicit request.
- **`categorical_colors(count)`**: Fixed categorical order, no cycling past eight hues.
- **`direct_labels(ax, points, labels, *, colors, x_offset, min_gap)`**: Label the end of each line at the right, pushed apart to avoid overlap.
- **`annotate(ax, text, xy, xytext, *, color, arrow, ha, va, fontsize)`**: One short annotation with a thin leader line, text in text colours.
- **`apply_annotations(ax, annotations)`**: Apply caller annotations: dicts with ``text``, ``x``, ``y``, ``xytext``.
- **`line_label(ax, xy, text, *, color, dx, dy)`**: Direct label for a reference line or a series already at its end.
- **`simulate_cvd(image, kind)`**: Apply one Machado 2009 matrix to an sRGB image array in ``[0, 1]``.
- **`cvd_check(png_path, out_path, *, dpi)`**: Write a side-by-side original / deuteranopia / protanopia PNG.
- **`cvd_report(paths, out_dir)`**: Run :func:`cvd_check` over every PNG in ``paths``.

## `kalibrium.viz_plots.common`

Shared imports, style re-exports, and headline chart for ``kalibrium.plots``.

*Source:* `src/kalibrium/viz_plots/common.py` (240 lines)

### Functions

- **`plot_headline(value, label, sublabel, ax, *, title, note)`**: Big-number stat tile: the number is the only saturated mark.

## `kalibrium.viz_plots.confusion`

Confusion matrix panels and side-by-side comparison charts.

*Source:* `src/kalibrium/viz_plots/confusion.py` (297 lines)

### Functions

- **`plot_confusion_matrix(cm, labels, normalize, title, ax, *, subtitle, footnote, xlabel, ylabel, annotations)`**: Confusion matrix in counts (count + row share) or row/column share.
- **`plot_confusion_pair(cm_counts, labels, title, *, subtitle, footnote, xlabel, ylabel, annotations, panel_titles)`**: Recall and precision matrices, side by side on one percentage ramp.

## `kalibrium.viz_plots.classification`

Period metric trends, per-class bars, and class distributions.

*Source:* `src/kalibrium/viz_plots/classification.py` (632 lines)

### Functions

- **`plot_metric_by_period(df, period_col, value_col, lo_col, hi_col, n_col, series_col, title, ylabel, reference,...)`**: Rate over time: accent line, CI band, n under the axis, labelled reference.
- **`plot_per_class_bars(df, label_col, metric_cols, title, ax, subtitle, footnote, *, highlight, ci_cols, annot...)`**: Sorted horizontal bars, one panel per metric, accent on the weakest class.
- **`plot_class_distribution(true_counts, pred_counts, title, ax, subtitle, footnote, *, highlight, annotations, xlabel)`**: Model bias per class: predicted minus true rows, one accent on the gap.

## `kalibrium.viz_plots.calibration`

Reliability diagrams, conformal coverage curves, and set-size histograms.

*Source:* `src/kalibrium/viz_plots/calibration.py` (437 lines)

### Functions

- **`plot_reliability_diagram(curve_df, ece, title, subtitle, footnote, *, annotations, xlabel, ylabel, show_histogram)`**: Observed frequency against predicted probability, with the perfect line.
- **`plot_coverage_curve(df, title, subtitle, footnote, *, annotations, xlabel, ylabel, show_set_size)`**: Empirical coverage against nominal level, with the perfect line.
- **`plot_set_size_hist(sizes, title, ax, *, subtitle, footnote, annotations, xlabel, ylabel)`**: Histogram of prediction-set sizes with the median bar in accent.

## `kalibrium.viz_plots.comparison`

Learning curves, leaderboards, stacked shares, dataset diffs, and benchmarks.

*Source:* `src/kalibrium/viz_plots/comparison.py` (819 lines)

### Functions

- **`plot_learning_curve(history, best_step, title, ylabel, ax, *, subtitle, footnote, highlight, annotations, x...)`**: Training curves: train in grey, validation in accent, best step marked.
- **`plot_leaderboard(df, name_col, value_col, highlight, title, ax, *, subtitle, footnote, lower_is_better, ...)`**: Sorted horizontal bars of runs, one accent on the run the title names.
- **`plot_stacked_share(df, category_col, part_col, value_col, title, ax, *, subtitle, footnote, palette, highl...)`**: 100 % stacked horizontal bars: part shares inside each category.
- **`plot_dataset_diff(summary, *, title, subtitle, footnote, annotations)`**: Row deltas, per-column changes and the target shift of a dataset diff.
- **`plot_checkpoint_benchmark(df, label_col, metric_cols, title, highlight, lower_is_better, subtitle, *, footnote, a...)`**: Small multiples: one bar panel per metric, best checkpoint highlighted.

## `kalibrium.viz_ml.imbalance`

Imbalance diagnostics, confusion triples, and class-weight charts.

*Source:* `src/kalibrium/viz_ml/imbalance.py` (554 lines)

### Functions

- **`plot_confusion_triple(cm_counts, labels, title, *, subtitle, footnote, annotations, xlabel, ylabel, include_c...)`**: Recall and precision matrices on one percentage ramp.
- **`plot_imbalance(report, *, title, subtitle, footnote, annotations, highlight, xlabel)`**: Class shares sorted by size, minority classes in the accent colour.
- **`plot_class_weights(weights_by_method, *, title, subtitle, footnote, palette, highlight, annotations, ylabel)`**: Grouped bars of per-class weights, one colour per weighting method.

## `kalibrium.viz_ml.overfitting`

Overfitting curves, CV fold stability, and adversarial validation plots.

*Source:* `src/kalibrium/viz_ml/overfitting.py` (431 lines)

### Functions

- **`plot_overfitting(train_curve, valid_curve, best_iteration, metric_mode, *, title, subtitle, footnote, an...)`**: Train in grey, validation in accent, generalisation gap when it widens.
- **`plot_cv_folds(df, *, title, subtitle, footnote, annotations, ylabel)`**: Per-fold scores as dots on a focused rate axis, with the mean and ±1 std.
- **`plot_adversarial(df, *, title, subtitle, footnote, highlight, annotations, xlabel)`**: Ranked features that separate train from test, top drifting feature in accent.

## `kalibrium.viz_ml.probabilistic`

Predicted-vs-actual, residual, interval coverage, PIT, and pinball plots.

*Source:* `src/kalibrium/viz_ml/probabilistic.py` (686 lines)

### Functions

- **`plot_predicted_vs_actual(y_true, y_pred, title, ax, *, subtitle, footnote, annotations, xlabel, ylabel)`**: Scatter of predictions against observations with the identity line.
- **`plot_residuals(y_true, y_pred, title, *, subtitle, footnote, annotations, xlabel, ylabel)`**: Residuals against predictions and their histogram, two panels.
- **`plot_interval_coverage(y, lo, hi, x, n_samples, nominal, *, title, subtitle, footnote, annotations, xlabel, yl...)`**: Prediction band over a window with missed points marked in status red.
- **`plot_quantile_reliability(df, *, title, subtitle, footnote, annotations, xlabel, ylabel)`**: Nominal quantile level against empirical coverage, diagonal + tolerance.
- **`plot_pit_histogram(pit, *, title, subtitle, footnote, annotations, xlabel, ylabel)`**: PIT histogram; the tail bins carry the accent when they carry the defect.
- **`plot_coverage_by_group(df, group_col, *, title, subtitle, footnote, annotations, xlabel, ylabel, highlight)`**: Empirical interval coverage per group, sorted, worst group in accent.
- **`plot_pinball_by_quantile(df, *, title, subtitle, footnote, annotations, xlabel, ylabel, highlight)`**: Pinball loss per quantile level, the worst level in accent.

## `kalibrium.plots_pipeline`

Charts for a multi-stage cascade benchmark.

*Source:* `src/kalibrium/plots_pipeline.py` (831 lines)

### Functions

- **`plot_stage_breakdown(report, title, subtitle, footnote, *, annotations, highlight, xlabel, panel_titles)`**: Share of rows per deciding stage and the accuracy of each stage.
- **`plot_error_attribution(report, title, subtitle, footnote, *, annotations, highlight, xlabel)`**: Errors per stage, sorted, with each stage's share of the pipeline errors.
- **`plot_accuracy_by_group_and_stage(report, group_col, title, subtitle, footnote, *, annotations, highlight, xlabel, ylabel...)`**: Accuracy over groups with a CI band, and the stage mix underneath.
- **`plot_stage_confusions(report, title, subtitle, footnote, *, annotations, highlight)`**: Small multiples: one confusion matrix per deciding stage.
- **`plot_counterfactual(report, title, subtitle, footnote, *, annotations, highlight, xlabel)`**: Current accuracy against the oracle-per-stage accuracy (removal as whisker).

## `kalibrium.plots_gallery`

End-to-end gallery of every chart in :mod:`kalibrium.plots`.

*Source:* `src/kalibrium/plots_gallery.py` (291 lines)

### Functions

- **`render(out_dir)`**
- **`main(argv)`**

## `kalibrium.plots_ml_gallery`

End-to-end gallery of every chart in :mod:`kalibrium.plots_ml`.

*Source:* `src/kalibrium/plots_ml_gallery.py` (336 lines)

### Functions

- **`main(out_dir)`**: Render every chart and return the written PNG paths.

