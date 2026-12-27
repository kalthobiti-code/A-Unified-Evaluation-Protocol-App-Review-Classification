"""Regenerate the UEP figures at their publication width from the supplied CSVs."""

import csv
from decimal import Decimal
from math import hypot
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FixedLocator, NullLocator


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
FIGURES = ROOT / 'figures'
WIDTH_MM = 178
WIDTH = WIDTH_MM / 25.4 * 72
DATASETS = ('F-Droid', 'CLAP', 'Pan')
LLAMA = 'Meta-Llama-3-8B-Instruct'
GPT = 'GPT-4o'
CONFIGURATIONS = (
    'Few-Shot', 'Persona+ZS', 'Persona+FS', 'CoT+ZS', 'CoT+FS',
    'Persona+CoT+ZS', 'Persona+CoT+FS',
)

INK = '#202124'
EDGE = '#626970'
GRID = '#D9DEE2'
GRAY = '#595959'
BLUE = '#0072B2'
ORANGE = '#D55E00'
PURPLE = '#8064A2'
PALE_GRAY = '#F5F6F7'
PALE_BLUE = '#EAF4FA'
PALE_ORANGE = '#FDF0E6'
PALE_PURPLE = '#F6F0FA'
FONT = 'Liberation Sans'

plt.rcParams.update({
    'font.family': FONT,
    'font.size': 9,
    'svg.fonttype': 'none',
    'svg.hashsalt': 'uep-publication-figures',
    'pdf.fonttype': 42,
    'text.color': INK,
    'axes.labelcolor': INK,
    'xtick.color': INK,
    'ytick.color': INK,
    'axes.titlesize': 10,
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'hatch.linewidth': 0.55,
})


def read_csv(filename):
    with (DATA / filename).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(filename, rows):
    with (FIGURES / filename).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def derive_plot_data():
    zero = read_csv('zero_shot.csv')
    prompts = read_csv('prompting.csv')
    peft = read_csv('peft.csv')
    baselines = {(r['model'], r['dataset']): r['macro_f1'] for r in zero}
    bars = []
    heat = []
    scatter = []
    for dataset in DATASETS:
        local_prompt_scores = [r for r in prompts if r['dataset'] == dataset and r['model'] == LLAMA]
        selected, = [r for r in local_prompt_scores if r['configuration'] == 'Few-Shot']
        best_prompt = max(local_prompt_scores, key=lambda r: Decimal(r['macro_f1']))
        local_peft_scores = [r for r in peft if r['dataset'] == dataset]
        best_peft = max(local_peft_scores, key=lambda r: Decimal(r['fold_mean_macro_f1']))
        choices = (
            ('Instruction-only Zero-Shot', 'Instruction-only', baselines[LLAMA, dataset], 'Full dataset'),
            ('Selected Few-Shot prompting', selected['configuration'], selected['macro_f1'], 'Full dataset'),
            ('Best observed prompting', best_prompt['configuration'], best_prompt['macro_f1'], 'Full dataset'),
            ('Best observed PEFT', f"{best_peft['method']} + Sparse {best_peft['sparse_attention']}",
             best_peft['fold_mean_macro_f1'], 'Mean of ten folds'),
        )
        for series, config, score, aggregation in choices:
            bars.append(dict(dataset=dataset, model=LLAMA, series=series, configuration=config,
                             macro_f1=score, score_aggregation=aggregation))
    for row in prompts:
        baseline = baselines[row['model'], row['dataset']]
        heat.append(dict(
            model=row['model'], configuration=row['configuration'], dataset=row['dataset'],
            prompting_macro_f1=row['macro_f1'], instruction_only_macro_f1=baseline,
            delta_macro_f1=Decimal(row['macro_f1']) - Decimal(baseline),
        ))
    for row in zero:
        if row['local_latency_s']:
            scatter.append(dict(
                dataset=row['dataset'], paradigm='Zero-Shot', family=row['family'],
                model=row['model'], configuration='Instruction-only' if row['model'] == LLAMA else row['model'],
                macro_f1=row['macro_f1'], score_aggregation='Full dataset',
                latency_ms=Decimal(row['local_latency_s']) * 1000,
            ))
    for row in prompts:
        if row['local_latency_s']:
            scatter.append(dict(
                dataset=row['dataset'], paradigm='Prompting', family='LLM',
                model=row['model'], configuration=row['configuration'],
                macro_f1=row['macro_f1'], score_aggregation='Full dataset',
                latency_ms=Decimal(row['local_latency_s']) * 1000,
            ))
    for row in peft:
        scatter.append(dict(
            dataset=row['dataset'], paradigm='PEFT', family='LLM', model=row['model'],
            configuration=f"{row['method']} + Sparse {row['sparse_attention']}",
            macro_f1=row['fold_mean_macro_f1'], score_aggregation='Mean of ten folds',
            latency_ms=Decimal(row['latency_ms']),
        ))
    write_csv('figure3_bars.csv', bars)
    write_csv('figure3_heatmaps.csv', heat)
    write_csv('figure4_scatter.csv', scatter)
    return bars, heat, scatter


def canvas(height):
    return plt.figure(figsize=(WIDTH / 72, height / 72), facecolor='white')


def axes_at(fig, x, y, w, h):
    height = fig.get_figheight() * 72
    return fig.add_axes([x / WIDTH, 1 - (y + h) / height, w / WIDTH, h / height])


class Diagram:
    """A coordinate plane in typographic points, with y increasing downward."""

    def __init__(self, fig):
        self.height = fig.get_figheight() * 72
        self.ax = axes_at(fig, 0, 0, WIDTH, self.height)
        self.ax.set_xlim(0, WIDTH)
        self.ax.set_ylim(self.height, 0)
        self.ax.axis('off')

    def rect(self, x, y, w, h, *, fill='white', edge=EDGE, lw=0.8, dash='solid', z=2):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge,
                                    linewidth=lw, linestyle=dash, zorder=z))

    def text(self, x, y, label, *, size=9, bold=False, align='center', color=INK):
        self.ax.text(x, y, label, fontsize=size, fontweight='bold' if bold else 'normal',
                     ha=align, va='center', color=color, zorder=6, linespacing=1.04)

    def path(self, points, *, color=EDGE, width=0.83, dash='solid'):
        x, y = zip(*points)
        self.ax.plot(x, y, color=color, linewidth=width, linestyle=dash,
                     solid_capstyle='butt', dash_capstyle='butt', zorder=3)

    def arrow(self, *points, color=EDGE, dash='solid'):
        self.path(points, color=color, dash=dash)
        (x0, y0), (x, y) = points[-2:]
        length = hypot(x - x0, y - y0)
        dx, dy = (x - x0) / length, (y - y0) / length
        bx, by = x - 4.6 * dx, y - 4.6 * dy
        self.ax.add_patch(Polygon(
            [(x, y), (bx - 2.08 * dy, by + 2.08 * dx), (bx + 2.08 * dy, by - 2.08 * dx)],
            facecolor=color, edgecolor='none', zorder=4,
        ))

    def node(self, x, y, w, h, title, details=(), *, fill='white', edge=EDGE,
             title_size=9.5, detail_size=8.4, title_y=11.5, gap=10.5):
        self.rect(x, y, w, h, fill=fill, edge=edge)
        if not details:
            self.text(x + w / 2, y + h / 2, title, size=title_size, bold=True)
            return
        self.text(x + w / 2, y + title_y, title, size=title_size, bold=True)
        for index, line in enumerate(details, start=1):
            self.text(x + w / 2, y + title_y + gap * index, line, size=detail_size)


def architecture():
    fig = canvas(428)
    d = Diagram(fig)
    dash = (0, (4, 2.6))
    d.node(111, 4, 283, 34, 'Common Benchmarks', ('F-Droid · CLAP · Pan',),
           fill=PALE_GRAY, title_size=10.5, title_y=11.5, gap=11)
    d.path([(252.5, 38), (252.5, 44)])
    d.path([(87.5, 44), (417.5, 44)])
    for x in (87.5, 252.5, 417.5):
        d.arrow((x, 44), (x, 51))

    for x, title, lines in (
        (5, 'Standardized', ('Benchmark instances, label taxonomies',
                             'and evaluation metrics', 'Shared checkpoint in LLaMA comparison')),
        (170, 'Controlled', ('Random seeds and hardware/software',
                             'conditions where applicable')),
        (335, 'Paradigm-specific', ('Prompt construction, training,',
                                    'cross-validation and training-only', 'oversampling')),
    ):
        d.node(x, 51, 165, 59, title, lines, fill=PALE_GRAY, detail_size=8.35, gap=11)

    for x in (87.5, 252.5, 417.5):
        d.path([(x, 110), (x, 116)])
    d.path([(87.5, 116), (417.5, 116)])
    d.path([(252.5, 116), (252.5, 124)])
    d.path([(184.5, 124), (442.5, 124)])
    d.arrow((184.5, 124), (184.5, 132))
    d.arrow((442.5, 124), (442.5, 132), color=PURPLE, dash=dash)

    d.rect(5, 132, 359, 177, edge=INK, lw=1)
    d.text(184.5, 146, 'Main Cross-Paradigm Comparison', bold=True, size=11)
    d.text(184.5, 159, 'Shared base checkpoint: Meta-Llama-3-8B-Instruct', size=8.9)
    d.path([(184.5, 166), (184.5, 171)])
    d.path([(67.5, 171), (301.5, 171)])
    for x in (67.5, 184.5, 301.5):
        d.arrow((x, 171), (x, 178))

    d.node(13, 178, 109, 67, 'Zero-Shot Inference', ('Instruction-only', 'Single-pass predictions'),
           fill=PALE_GRAY, edge=GRAY, title_y=12, gap=12, title_size=9.3)
    d.node(130, 178, 109, 67, 'Prompting', ('Seven configurations', 'Single-pass predictions'),
           fill=PALE_BLUE, edge=BLUE, title_y=12, gap=12)
    d.node(247, 178, 109, 67, 'PEFT',
           ('LoRA / DoRA × Compound', 'Sparse Attention ON / OFF',
            'Ten-fold cross-validation', 'Out-of-fold predictions'),
           fill=PALE_ORANGE, edge=ORANGE, title_y=12, gap=10.2, detail_size=8.25)
    for x in (67.5, 184.5, 301.5):
        d.path([(x, 245), (x, 253)])
    d.path([(67.5, 253), (301.5, 253)])
    d.arrow((184.5, 253), (184.5, 263))
    d.node(47, 263, 275, 38, 'Instance-Level Prediction Alignment',
           ('Common evaluation instances and labels', 'One prediction per instance per configuration'),
           fill=PALE_GRAY, title_y=10.2, gap=10.4)

    d.rect(386, 132, 113, 83, fill=PALE_PURPLE, edge=PURPLE, lw=0.95, dash=dash)
    d.text(442.5, 149, 'Complementary\nEvaluations', bold=True, size=9.7)
    d.text(442.5, 174, 'Embedding-based and\nNLI-based models', size=8.45)
    d.text(442.5, 199, 'Additional LLMs,\nincluding GPT-4o', size=8.45)

    d.path([(184.5, 309), (184.5, 318)])
    d.path([(64.5, 318), (377, 318)])
    d.arrow((377, 318), (377, 330))
    d.arrow((442.5, 215), (442.5, 330), (377, 330), color=PURPLE, dash=dash)
    d.path([(377, 330), (377, 336)])
    d.path([(314.5, 336), (439.5, 336)])
    for x, y in ((64.5, 318), (189.5, 318), (314.5, 336), (439.5, 336)):
        d.arrow((x, y), (x, 343))
    for x, label in ((5, 'Statistical\nanalysis'), (130, 'Qualitative\nerror analysis'),
                     (255, 'Classification\nperformance'), (380, 'Computational\nefficiency')):
        d.node(x, 343, 119, 34, label, title_size=9.3)
    for x in (64.5, 189.5, 314.5, 439.5):
        d.path([(x, 377), (x, 386)])
    d.path([(64.5, 386), (439.5, 386)])
    d.arrow((252.5, 386), (252.5, 396))
    d.node(72, 396, 361, 26, 'Comparative Conclusions Within Explicit Validity Boundaries',
           fill=PALE_GRAY, title_size=9.55)
    return fig


def alignment():
    fig = canvas(475)
    d = Diagram(fig)
    d.node(129, 4, 247, 32, 'Common Evaluation Instances', ('F-Droid · CLAP · Pan',),
           fill=PALE_GRAY, title_size=10.4, title_y=10.6)
    d.path([(252.5, 36), (252.5, 47)])
    d.path([(80.5, 47), (334, 47)])
    d.arrow((80.5, 47), (80.5, 60))
    d.arrow((334, 47), (334, 60))

    d.rect(5, 60, 151, 287, fill=PALE_GRAY, edge=GRAY)
    d.text(80.5, 76, 'Zero-Shot / Prompting', bold=True, size=10.2)
    d.node(17, 123, 127, 42, 'Single-pass inference', ('Over the full dataset',),
           title_y=15.7, title_size=9.35, detail_size=8.7, gap=12)
    d.arrow((80.5, 165), (80.5, 217))
    d.node(17, 217, 127, 50, 'One prediction per', ('instance per configuration',),
           title_y=18.4, title_size=9.35, detail_size=8.7, gap=12)
    d.arrow((80.5, 267), (80.5, 361))

    d.rect(169, 60, 330, 287, fill='#FFFAF7', edge=ORANGE)
    d.text(334, 76, 'PEFT: Ten-fold stratified cross-validation', bold=True, size=10.25)
    for i in range(10):
        x = 188 + 28.8 * i
        held_out = i == 9
        d.rect(x, 85, 28.8, 21, fill='#F1CDB1' if held_out else 'white',
               edge=ORANGE if held_out else EDGE, lw=1.0 if held_out else 0.6)
        d.text(x + 14.4, 95.5, str(i + 1), size=8.6, bold=held_out)
    d.path([(188, 108), (188, 113), (444.8, 113), (444.8, 108)])
    d.arrow((289, 113), (289, 122))
    d.arrow((461.6, 106), (461.6, 114), (445.5, 114), (445.5, 122), color=ORANGE)

    d.node(184, 122, 210, 38, 'Remaining nine folds', ('Internal training/validation split',),
           title_y=12.5, detail_size=8.7, gap=12)
    d.node(406, 122, 79, 38, 'Held-out outer\ntest fold', edge=ORANGE, fill=PALE_ORANGE,
           title_size=8.85)
    d.path([(289, 160), (289, 168)])
    d.path([(233.5, 168), (343, 168)])
    d.arrow((233.5, 168), (233.5, 175))
    d.arrow((343, 168), (343, 175))
    d.node(184, 175, 99, 34, 'Training subset', ('Oversample after split',),
           title_y=11, title_size=8.95, detail_size=8.15)
    d.node(291, 175, 104, 34, 'Internal validation', ('Original subset',),
           title_y=11, title_size=8.95, detail_size=8.15)
    d.path([(233.5, 209), (233.5, 215)])
    d.path([(343, 209), (343, 215)])
    d.path([(233.5, 215), (343, 215)])
    d.arrow((289, 215), (289, 221))
    d.node(184, 221, 210, 40, 'Fit model and select checkpoint',
           ('Fit on training data', 'Select by internal validation Macro-F1'),
           title_y=10.4, gap=10.65)

    d.path([(289, 261), (289, 268)])
    d.path([(445.5, 160), (445.5, 268), (289, 268)], color=ORANGE)
    d.arrow((343, 268), (343, 275), color=ORANGE)
    d.node(212, 275, 262, 23, 'Predict on the held-out test fold', edge=ORANGE, title_size=9.25)
    d.arrow((343, 298), (343, 308))
    d.node(203, 308, 280, 32, 'Repeat across all ten outer folds',
           ('Pool one out-of-fold prediction per instance',), title_y=10.7, gap=10.6,
           title_size=9.2, edge=ORANGE)
    d.arrow((343, 340), (343, 361))

    d.rect(5, 361, 494, 67, edge=INK)
    d.text(252, 372, 'Instance-Level Prediction Alignment', size=10.2, bold=True)
    d.rect(5, 381, 494, 25, fill=PALE_GRAY, edge='none')
    d.path([(5, 381), (499, 381)])
    d.path([(5, 406), (499, 406)])
    x = 5
    for w, header, value in (
        (87, 'Instance\nidentifier', 'i'),
        (68, 'True label', 'y(i)'),
        (103, 'Zero-Shot\nprediction', 'ZS(i)'),
        (104, 'Prompting\nprediction', 'Prompt(i)'),
        (132, 'PEFT out-of-fold\nprediction', 'OOF(i)'),
    ):
        if x > 5:
            d.path([(x, 381), (x, 428)], width=0.56)
        d.text(x + w / 2, 393.4, header, size=8.3, bold=True)
        d.text(x + w / 2, 416.6, value, size=8.55)
        x += w
    d.arrow((252.5, 428), (252.5, 443))
    d.node(132, 443, 241, 25, 'Paired Statistical Comparisons', fill=PALE_GRAY, title_size=10.1)
    return fig


BAR_STYLES = {
    'Instruction-only Zero-Shot': ('#C5C5C5', GRAY, None),
    'Selected Few-Shot prompting': (PALE_BLUE, BLUE, '///'),
    'Best observed prompting': (BLUE, BLUE, None),
    'Best observed PEFT': ('#F9DEC9', ORANGE, '---'),
}


def simple_axes(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(EDGE)
    ax.spines[['left', 'bottom']].set_linewidth(0.65)
    ax.tick_params(color=EDGE, width=0.65, length=2.6, pad=3)
    ax.set_axisbelow(True)


def signed(value):
    return f'{value:+.4f}'.replace('-', '−')


def cell_text_color(fill):
    channels = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in fill[:3]]
    luminance = sum(v * w for v, w in zip(channels, (0.2126, 0.7152, 0.0722), strict=True))
    return INK if luminance > 0.192 else 'white'


def performance_and_sensitivity(bars, heat):
    fig = canvas(431)
    d = Diagram(fig)
    d.text(6, 10, '(a) Cross-paradigm performance', bold=True, size=10.4, align='left')
    for (label, (fill, edge, hatch)), (x, y) in zip(
        BAR_STYLES.items(), ((58, 24), (273, 24), (58, 38), (273, 38)), strict=True,
    ):
        d.ax.add_patch(Rectangle((x, y - 4), 15, 8, facecolor=fill, edgecolor=edge,
                                 hatch=hatch, linewidth=0.7))
        d.text(x + 20.5, y, label, size=8.9, align='left')

    chart = axes_at(fig, 46, 53, 449, 140)
    simple_axes(chart)
    chart.yaxis.grid(True, linewidth=0.52, color=GRID)
    chart.set_ylim(0, 1)
    chart.set_xlim(-0.53, 2.53)
    chart.set_yticks(np.linspace(0, 1, 6), labels=['0', '0.2', '0.4', '0.6', '0.8', '1.0'])
    chart.set_xticks(range(3), labels=DATASETS)
    chart.tick_params(axis='x', length=0, labelsize=9, pad=5)
    chart.set_ylabel('Macro-F1', labelpad=7)
    lookup = {(r['dataset'], r['series']): float(r['macro_f1']) for r in bars}
    for (label, (fill, edge, hatch)), offset in zip(
        BAR_STYLES.items(), (-0.318, -0.106, 0.106, 0.318), strict=True,
    ):
        values = [lookup[dataset, label] for dataset in DATASETS]
        patches = chart.bar(np.arange(3) + offset, values, width=0.179,
                            color=fill, edgecolor=edge, hatch=hatch, linewidth=0.65)
        chart.bar_label(patches, labels=[f'{v:.4f}' for v in values], fontsize=8, padding=3)

    colormap = colors.LinearSegmentedColormap.from_list('prompt_delta', [ORANGE, 'white', BLUE], N=257)
    norm = colors.TwoSlopeNorm(vmin=-0.3, vcenter=0, vmax=0.3)
    grid_x = (131, 321)
    values = {(r['model'], r['configuration'], r['dataset']): r['delta_macro_f1'] for r in heat}
    cell_w, cell_h, grid_y = 57, 19, 253
    d.text(grid_x[0], 229, f'(b) {LLAMA}', size=10.4, bold=True, align='left')
    d.text(grid_x[1], 229, f'(c) {GPT}', size=10.4, bold=True, align='left')
    d.text(7, 244, 'Prompt configuration', size=8.8, bold=True, align='left')
    for i, config in enumerate(CONFIGURATIONS):
        d.text(7, grid_y + cell_h * (i + 0.5), config, size=8.8, align='left')
    for start, model in zip(grid_x, (LLAMA, GPT), strict=True):
        for j, dataset in enumerate(DATASETS):
            d.text(start + cell_w * (j + 0.5), 244, dataset, bold=True, size=8.8)
            for i, config in enumerate(CONFIGURATIONS):
                value = values[model, config, dataset]
                fill = colormap(norm(float(value)))
                d.rect(start + j * cell_w, grid_y + i * cell_h, cell_w, cell_h,
                       fill=fill, edge=GRID, lw=0.5)
                d.text(start + cell_w * (j + 0.5), grid_y + cell_h * (i + 0.5),
                       signed(value), size=8.8, color=cell_text_color(fill))

    scale_x, scale_y, scale_w, scale_h = 158, 398, 225, 7
    for i in range(120):
        w = scale_w / 120
        fill = colormap((i + 0.5) / 120)
        d.ax.add_patch(Rectangle((scale_x + i * w, scale_y), w + 0.04, scale_h,
                                 facecolor=fill, edgecolor='none', antialiased=False, zorder=2))
    d.rect(scale_x, scale_y, scale_w, scale_h, fill='none', edge=EDGE, lw=0.55)
    for x, label in ((scale_x, '−0.30'), (scale_x + scale_w / 2, '0'), (scale_x + scale_w, '+0.30')):
        d.path([(x, scale_y + scale_h), (x, scale_y + scale_h + 2.3)], width=0.65)
        d.text(x, 413.5, label, size=8)
    d.text(scale_x + scale_w / 2, 425, 'Δ Macro-F1 vs. instruction-only Zero-Shot', size=8.9)
    return fig


def forest():
    fig = canvas(299)
    d = Diagram(fig)
    chart = axes_at(fig, 161, 5, 336, 264)
    simple_axes(chart)
    chart.spines['left'].set_visible(False)
    chart.set_xlim(-0.22, 0.55)
    chart.set_ylim(264, 0)
    chart.set_yticks([])
    chart.set_xticks(np.arange(-0.2, 0.51, 0.1),
                     labels=['−0.2', '−0.1', '0', '0.1', '0.2', '0.3', '0.4', '0.5'])
    chart.xaxis.grid(True, linewidth=0.5, color=GRID)
    chart.axvline(0, color=GRAY, lw=0.9, linestyle=(0, (4, 3)), zorder=2)
    chart.set_xlabel('Macro-F1 difference (first minus second)', labelpad=6)
    data = read_csv('paired_bootstrap.csv')
    styles = (('o', BLUE), ('s', ORANGE), ('D', ORANGE))
    for group, dataset in enumerate(DATASETS):
        d.text(6, 17 + 87 * group, dataset, size=10.2, bold=True, align='left')
        if group:
            separator = 87 * group
            d.path([(5, separator), (156, separator)], color=GRID, width=0.65)
            chart.axhline(separator - 5, color=GRID, lw=0.65, zorder=1)
        rows = [r for r in data if r['dataset'] == dataset]
        for i, (row, (marker, hue)) in enumerate(zip(rows, styles, strict=True)):
            y = 36 + 19.5 * i + 87 * group
            d.text(17, y, row['comparison'], size=9.4, align='left')
            estimate, lower, upper = (float(row[name]) for name in
                                      ('macro_f1_difference', 'ci_lower', 'ci_upper'))
            chart.errorbar(estimate, y - 5, xerr=[[estimate - lower], [upper - estimate]],
                           fmt=marker, markersize=5, markerfacecolor=hue, markeredgecolor=hue,
                           ecolor=hue, capsize=3, capthick=0.82, elinewidth=1.08, zorder=4)
    return fig


# Shapes and fill distinguish the configurations in grayscale.
ZERO_MARKS = {
    'Embedding': ('v', GRAY, True, 4.0, 'Embedding models'),
    'NLI': ('x', GRAY, False, 4.8, 'NLI models'),
    'LLM': ('P', GRAY, True, 6.8, 'LLaMA instruction-only'),
}
PROMPT_MARKS = {
    'Few-Shot': ('s', BLUE, True, 5.1, 'Few-Shot'),
    'Persona+ZS': ('^', BLUE, False, 5.5, 'Persona+ZS'),
    'Persona+FS': ('^', BLUE, True, 5.1, 'Persona+FS'),
    'CoT+ZS': ('o', BLUE, False, 5.3, 'CoT+ZS'),
    'CoT+FS': ('o', BLUE, True, 5.0, 'CoT+FS'),
    'Persona+CoT+ZS': ('D', BLUE, False, 5.3, 'Persona+CoT+ZS'),
    'Persona+CoT+FS': ('D', BLUE, True, 5.0, 'Persona+CoT+FS'),
}
PEFT_MARKS = {
    'LoRA + Sparse ON': ('o', ORANGE, True, 4.0, 'LoRA + Sparse ON'),
    'LoRA + Sparse OFF': ('o', ORANGE, False, 7.5, 'LoRA + Sparse OFF'),
    'DoRA + Sparse ON': ('D', ORANGE, True, 4.0, 'DoRA + Sparse ON'),
    'DoRA + Sparse OFF': ('D', ORANGE, False, 8.0, 'DoRA + Sparse OFF'),
}


def point_style(row):
    if row['paradigm'] == 'Zero-Shot':
        return ZERO_MARKS[row['family']]
    marks = PROMPT_MARKS if row['paradigm'] == 'Prompting' else PEFT_MARKS
    return marks[row['configuration']]


def point(ax, x, y, spec, *, scale=1):
    marker, hue, filled, size, _ = spec
    ax.plot(x, y, linestyle='none', marker=marker, markersize=size * scale,
            markerfacecolor=hue if filled else 'none', markeredgecolor=hue,
            markeredgewidth=0.9 if not filled else 0.62, zorder=4 if not filled else 5)


def legend_item(d, x, y, spec):
    point(d.ax, x, y, spec, scale=1.1)
    d.text(x + 10.5, y, spec[-1], size=9.3, align='left')


def efficiency(rows):
    fig = canvas(383)
    d = Diagram(fig)
    for panel, (x, dataset) in enumerate(zip((36, 193, 350), DATASETS, strict=True)):
        d.text(x + 71.5, 11, f'({chr(97 + panel)}) {dataset}', bold=True, size=10.7)
        chart = axes_at(fig, x, 24, 143, 228)
        simple_axes(chart)
        chart.set_xscale('log')
        chart.xaxis.set_minor_locator(NullLocator())
        chart.xaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000]))
        chart.set_xticklabels(['10', '100', '1,000', '10,000'])
        chart.set_xlim(4.0, 18000)
        chart.set_ylim(0, 1)
        chart.set_yticks(np.linspace(0, 1, 6), labels=['0', '0.2', '0.4', '0.6', '0.8', '1.0'])
        chart.tick_params(labelsize=8.5)
        chart.grid(True, linewidth=0.5, color=GRID)
        if panel != 0:
            chart.tick_params(axis='y', labelleft=False, length=0)
        else:
            chart.set_ylabel('Macro-F1', labelpad=4)
        for row in rows:
            if row['dataset'] == dataset:
                point(chart, float(row['latency_ms']), float(row['macro_f1']), point_style(row))

    d.text(264.5, 278, 'Inference latency (ms/sample, log scale)', size=10.0)
    # Magnify the Pan LLaMA inference cluster without offsetting the plotted data.
    detail = axes_at(fig, 407, 181, 84, 56)
    detail.set_zorder(8)
    detail.set_xlim(203, 235)
    detail.set_ylim(0.515, 0.672)
    detail.set_xticks([210, 220, 230])
    detail.set_yticks([0.55, 0.60, 0.65])
    detail.tick_params(labelsize=8.0, color=EDGE, length=2, width=0.55, pad=1.8)
    detail.grid(True, linewidth=0.45, color=GRID, zorder=0)
    for spine in detail.spines.values():
        spine.set_color(EDGE)
        spine.set_linewidth(0.57)
    detail.set_title('LLaMA detail', fontsize=8.6, color=INK, pad=3)
    for row in rows:
        if row['dataset'] == 'Pan' and row['model'] == LLAMA and row['paradigm'] != 'PEFT':
            scale = 0.72 if row['paradigm'] == 'Zero-Shot' else 0.85
            point(detail, float(row['latency_ms']), float(row['macro_f1']), point_style(row), scale=scale)

    d.text(7, 302, 'Zero-Shot', bold=True, size=10.4, align='left')
    d.text(141, 302, 'Prompting', bold=True, size=10.4, align='left')
    d.text(375, 302, 'PEFT', bold=True, size=10.4, align='left')
    first_row, row_spacing = 321, 16.7
    for i, spec in enumerate(ZERO_MARKS.values()):
        legend_item(d, 12, first_row + i * row_spacing, spec)
    prompt_rows = (
        ('Few-Shot',),
        ('Persona+ZS', 'Persona+FS'),
        ('CoT+ZS', 'CoT+FS'),
        ('Persona+CoT+ZS', 'Persona+CoT+FS'),
    )
    for i, configs in enumerate(prompt_rows):
        for x, config in zip((146, 255), configs):
            legend_item(d, x, first_row + i * row_spacing, PROMPT_MARKS[config])
    for i, spec in enumerate(PEFT_MARKS.values()):
        legend_item(d, 380, first_row + i * row_spacing, spec)
    return fig


def export(fig, stem, title):
    # A full white, fixed-size artboard keeps the three exports geometrically identical.
    svg = FIGURES / f'{stem}.svg'
    fig.savefig(svg, metadata={'Title': title, 'Date': None})
    svg.write_text(svg.read_text(encoding='utf-8').replace(
        "font-family: 'Liberation Sans'", "font-family: 'Liberation Sans', Arial, sans-serif"
    ), encoding='utf-8')
    fig.savefig(FIGURES / f'{stem}.pdf', metadata={'Title': title, 'CreationDate': None})
    fig.savefig(FIGURES / f'{stem}.png', dpi=600, metadata={'Title': title})
    plt.close(fig)


def main():
    import argparse
    global FIGURES
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    FIGURES=args.output.expanduser().resolve()
    FIGURES.mkdir(parents=True, exist_ok=False)
    bars, heat, scatter = derive_plot_data()
    export(architecture(), 'Figure_1_Protocol_Architecture', 'Architecture of the Proposed Unified Evaluation Protocol')
    export(alignment(), 'Figure_2_Prediction_Alignment', 'Cross-Validation and Instance-Level Prediction Alignment')
    export(performance_and_sensitivity(bars, heat), 'Figure_3_Performance_and_Prompt_Sensitivity',
           'Cross-Paradigm Performance and Prompt Configuration Sensitivity')
    export(forest(), 'Figure_5_Paired_Bootstrap_Intervals',
           'Paired Macro-F1 Differences with 95% Bootstrap Confidence Intervals')
    export(efficiency(scatter), 'Figure_4_Performance_and_Inference_Efficiency',
           'Classification Performance and Inference Efficiency')


if __name__ == '__main__':
    main()
