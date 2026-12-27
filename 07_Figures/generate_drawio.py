"""Build the native diagrams.net sources for UEP Figures 1 and 2."""

from html import escape
from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement, indent


FIGURES = Path(__file__).resolve().parent / 'figures'
INK = '#202124'
EDGE = '#626970'
GRAY = '#595959'
BLUE = '#0072B2'
ORANGE = '#D55E00'
PURPLE = '#8064A2'
WHITE = '#FFFFFF'
PALE_GRAY = '#F5F6F7'
PALE_BLUE = '#EAF4FA'
PALE_ORANGE = '#FDF0E6'
PALE_PURPLE = '#F6F0FA'
FONT = 'Arial, sans-serif'


def label(title, details, title_size, detail_size, bold):
    lines = []
    for text in title.splitlines():
        lines.append(
            f'<div style="font-size:{title_size}px;line-height:{title_size + 1.8}px;'
            f'font-weight:{700 if bold else 400}">{escape(text)}</div>'
        )
    for text in details:
        lines.append(
            f'<div style="font-size:{detail_size}px;line-height:{detail_size + 2.1}px">'
            f'{escape(text)}</div>'
        )
    return ''.join(lines)


class DrawioFigure:
    def __init__(self, diagram_id, title, height):
        self.file = Element('mxfile', {'host': 'app.diagrams.net', 'type': 'device'})
        diagram = SubElement(self.file, 'diagram', {'id': diagram_id, 'name': title})
        model = SubElement(diagram, 'mxGraphModel', {
            'grid': '0', 'gridSize': '10', 'guides': '1', 'tooltips': '1',
            'connect': '1', 'arrows': '1', 'fold': '1', 'page': '1', 'pageScale': '1',
            'pageWidth': '505', 'pageHeight': str(height), 'math': '0',
            'shadow': '0', 'background': WHITE,
        })
        self.root = SubElement(model, 'root')
        SubElement(self.root, 'mxCell', {'id': '0'})
        SubElement(self.root, 'mxCell', {'id': '1', 'parent': '0'})
        self.parents = {}
        self.origins = {'1': (0, 0)}
        self.junctions = set()
        self.edge_count = 0

    def vertex(self, name, box, value, style, parent):
        x, y, w, h = box
        parent_x, parent_y = self.origins[parent]
        cell = SubElement(self.root, 'mxCell', {
            'id': name, 'value': value, 'style': style, 'parent': parent, 'vertex': '1',
        })
        SubElement(cell, 'mxGeometry', {
            'x': str(x - parent_x), 'y': str(y - parent_y), 'width': str(w),
            'height': str(h), 'as': 'geometry',
        })
        self.parents[name] = parent
        self.origins[name] = (x, y)

    def box(self, name, region, title, details=(), *, parent='1', fill=WHITE, stroke=EDGE,
            title_size=9.5, detail_size=8.4, bold=True, container=False, top=None, dashed=False):
        style = (
            'rounded=0;whiteSpace=wrap;html=1;align=center;spacing=2;'
            f'fontFamily={FONT};fontColor={INK};fontSize={title_size};'
            f'fillColor={fill};strokeColor={stroke};strokeWidth=0.8;'
        )
        if container:
            style += 'container=1;recursiveResize=0;collapsible=0;'
        if top is None:
            style += 'verticalAlign=middle;'
        else:
            style += f'verticalAlign=top;spacingTop={top};'
        if dashed:
            style += 'dashed=1;dashPattern=4 3;'
        self.vertex(name, region, label(title, details, title_size, detail_size, bold), style, parent)

    def junction(self, name, x, y, *, parent='1'):
        self.vertex(name, (x - 0.4, y - 0.4, 0.8, 0.8), '',
                    'shape=ellipse;strokeColor=none;fillColor=none;opacity=0;', parent)
        self.junctions.add(name)

    def edge(self, source, target, *, start=(0.5, 1), end=(0.5, 0), bends=(),
             arrow=True, color=EDGE, dashed=False):
        self.edge_count += 1
        parent = self.parents[source] if self.parents[source] == self.parents[target] else '1'
        if source in self.junctions:
            start = (0.5, 0.5)
        if target in self.junctions:
            end = (0.5, 0.5)
        style = (
            f'noEdgeStyle=1;rounded=0;html=1;strokeColor={color};strokeWidth=0.85;'
            f'exitX={start[0]};exitY={start[1]};exitPerimeter=0;'
            f'entryX={end[0]};entryY={end[1]};entryPerimeter=0;'
            f"endArrow={'block' if arrow else 'none'};endFill=1;endSize=4;"
        )
        if dashed:
            style += 'dashed=1;dashPattern=4 3;'
        cell = SubElement(self.root, 'mxCell', {
            'id': f'edge-{self.edge_count}', 'edge': '1', 'style': style,
            'source': source, 'target': target, 'parent': parent,
        })
        geometry = SubElement(cell, 'mxGeometry', {'relative': '1', 'as': 'geometry'})
        if bends:
            points = SubElement(geometry, 'Array', {'as': 'points'})
            parent_x, parent_y = self.origins[parent]
            for x, y in bends:
                SubElement(points, 'mxPoint', {'x': str(x - parent_x), 'y': str(y - parent_y)})

    def write(self, filename):
        indent(self.file, space='  ')
        ElementTree(self.file).write(FIGURES / filename, encoding='utf-8', xml_declaration=True)


def architecture():
    d = DrawioFigure('uep-protocol-architecture', 'Protocol Architecture', 428)
    d.box('benchmarks', (111, 4, 283, 34), 'Common Benchmarks',
          ('F-Droid · CLAP · Pan',), fill=PALE_GRAY, title_size=10.5)
    categories = (
        ('standardized', 5, 'Standardized', ('Benchmark instances, label taxonomies',
                                             'and evaluation metrics',
                                             'Shared checkpoint in LLaMA comparison')),
        ('controlled', 170, 'Controlled', ('Random seeds and hardware/software',
                                           'conditions where applicable')),
        ('paradigm', 335, 'Paradigm-specific', ('Prompt construction, training,',
                                               'cross-validation and training-only',
                                               'oversampling')),
    )
    for key, x, title, lines in categories:
        d.box(key, (x, 51, 165, 59), title, lines, fill=PALE_GRAY, top=4.5)
        d.junction(f'{key}-input', x + 82.5, 44)
        d.junction(f'{key}-output', x + 82.5, 116)
        d.edge(f'{key}-input', key)
        d.edge(key, f'{key}-output', arrow=False)
    d.edge('benchmarks', 'controlled-input', arrow=False)
    for key in ('standardized', 'paradigm'):
        d.edge('controlled-input', f'{key}-input', arrow=False)
        d.edge(f'{key}-output', 'controlled-output', arrow=False)

    d.box('main', (5, 132, 359, 177), 'Main Cross-Paradigm Comparison',
          ('Shared base checkpoint: Meta-Llama-3-8B-Instruct',), stroke=INK,
          title_size=11, detail_size=8.9, container=True, top=3.8)
    d.box('complementary', (386, 132, 113, 83), 'Complementary\nEvaluations',
          ('Embedding-based and', 'NLI-based models', 'Additional LLMs,', 'including GPT-4o'),
          fill=PALE_PURPLE, stroke=PURPLE, dashed=True, title_size=9.7)
    d.junction('branch-split', 252.5, 124)
    d.edge('controlled-output', 'branch-split', arrow=False)
    d.edge('branch-split', 'main', bends=((184.5, 124),))
    d.edge('branch-split', 'complementary', bends=((442.5, 124),), color=PURPLE, dashed=True)

    cards = (
        ('zero-shot', 13, 'Zero-Shot Inference', ('Instruction-only', 'Single-pass predictions'),
         PALE_GRAY, GRAY),
        ('prompting', 130, 'Prompting', ('Seven configurations', 'Single-pass predictions'),
         PALE_BLUE, BLUE),
        ('peft', 247, 'PEFT', ('LoRA / DoRA × Compound', 'Sparse Attention ON / OFF',
                              'Ten-fold cross-validation', 'Out-of-fold predictions'),
         PALE_ORANGE, ORANGE),
    )
    for key, x, title, lines, fill, stroke in cards:
        d.box(key, (x, 178, 109, 67), title, lines, parent='main', top=4.2,
              fill=fill, stroke=stroke, title_size=9.35, detail_size=8.25)
        d.junction(f'{key}-input', x + 54.5, 171, parent='main')
        d.junction(f'{key}-output', x + 54.5, 253, parent='main')
        d.edge(f'{key}-input', key)
        d.edge(key, f'{key}-output', arrow=False)
    d.junction('checkpoint', 184.5, 166, parent='main')
    d.edge('checkpoint', 'prompting-input', arrow=False)
    for key in ('zero-shot', 'peft'):
        d.edge('prompting-input', f'{key}-input', arrow=False)
        d.edge(f'{key}-output', 'prompting-output', arrow=False)
    d.box('alignment', (47, 263, 275, 38), 'Instance-Level Prediction Alignment',
          ('Common evaluation instances and labels', 'One prediction per instance per configuration'),
          parent='main', fill=PALE_GRAY)
    d.edge('prompting-output', 'alignment')

    results = (
        ('statistics', 5, 'Statistical\nanalysis', 318),
        ('qualitative', 130, 'Qualitative\nerror analysis', 318),
        ('performance', 255, 'Classification\nperformance', 336),
        ('efficiency', 380, 'Computational\nefficiency', 336),
    )
    for key, x, title, bus_y in results:
        d.box(key, (x, 343, 119, 34), title, title_size=9.3)
        d.junction(f'{key}-input', x + 59.5, bus_y)
        d.junction(f'{key}-output', x + 59.5, 386)
        d.edge(f'{key}-input', key)
        d.edge(key, f'{key}-output', arrow=False)
    d.junction('main-output', 184.5, 318)
    d.edge('main', 'main-output', arrow=False)
    d.edge('main-output', 'statistics-input', arrow=False)
    d.edge('main-output', 'qualitative-input', arrow=False)
    d.junction('shared-evaluation-input', 377, 330)
    d.junction('shared-evaluation-split', 377, 336)
    d.edge('qualitative-input', 'shared-evaluation-input', bends=((377, 318),))
    d.edge('complementary', 'shared-evaluation-input', bends=((442.5, 330),),
           color=PURPLE, dashed=True)
    d.edge('shared-evaluation-input', 'shared-evaluation-split', arrow=False)
    for key in ('performance', 'efficiency'):
        d.edge('shared-evaluation-split', f'{key}-input', arrow=False)
    d.junction('conclusion-input', 252.5, 386)
    d.edge('statistics-output', 'qualitative-output', arrow=False)
    d.edge('qualitative-output', 'conclusion-input', arrow=False)
    d.edge('efficiency-output', 'performance-output', arrow=False)
    d.edge('performance-output', 'conclusion-input', arrow=False)
    d.box('conclusion', (72, 396, 361, 26),
          'Comparative Conclusions Within Explicit Validity Boundaries',
          fill=PALE_GRAY, title_size=9.55)
    d.edge('conclusion-input', 'conclusion')
    d.write('Figure_1_Protocol_Architecture.drawio')


def alignment():
    d = DrawioFigure('uep-prediction-alignment', 'Prediction Alignment', 475)
    d.box('evaluation', (129, 4, 247, 32), 'Common Evaluation Instances',
          ('F-Droid · CLAP · Pan',), fill=PALE_GRAY, title_size=10.4)
    d.junction('method-split', 252.5, 47)
    d.edge('evaluation', 'method-split', arrow=False)
    d.box('inference-lane', (5, 60, 151, 287), 'Zero-Shot / Prompting',
          fill=PALE_GRAY, stroke=GRAY, title_size=10.2, container=True, top=7)
    d.box('peft-lane', (169, 60, 330, 287), 'PEFT: Ten-fold stratified cross-validation',
          fill='#FFFAF7', stroke=ORANGE, title_size=10.25, container=True, top=7)
    d.edge('method-split', 'inference-lane', bends=((80.5, 47),))
    d.edge('method-split', 'peft-lane', bends=((334, 47),))
    d.box('single-pass', (17, 123, 127, 42), 'Single-pass inference',
          ('Over the full dataset',), parent='inference-lane')
    d.box('inference-output', (17, 217, 127, 50), 'One prediction per',
          ('instance per configuration',), parent='inference-lane')
    d.edge('single-pass', 'inference-output')

    for fold in range(1, 11):
        held_out = fold == 10
        d.box(f'fold-{fold}', (188 + 28.8 * (fold - 1), 85, 28.8, 21), str(fold),
              parent='peft-lane', fill='#F1CDB1' if held_out else WHITE,
              stroke=ORANGE if held_out else EDGE, title_size=8.6, bold=held_out)
    d.junction('training-folds', 289, 113, parent='peft-lane')
    d.edge('fold-1', 'training-folds', start=(0, 1), bends=((188, 113),), arrow=False)
    d.edge('fold-9', 'training-folds', start=(1, 1), bends=((447.2, 113),), arrow=False)
    d.box('remaining', (184, 122, 210, 38), 'Remaining nine folds',
          ('Internal training/validation split',), parent='peft-lane')
    d.edge('training-folds', 'remaining')
    d.box('test', (406, 122, 79, 38), 'Held-out outer\ntest fold', parent='peft-lane',
          fill=PALE_ORANGE, stroke=ORANGE, title_size=8.85)
    d.edge('fold-10', 'test', bends=((461.6, 116), (445.5, 116)), color=ORANGE)

    d.junction('inner-split', 289, 168, parent='peft-lane')
    d.edge('remaining', 'inner-split', arrow=False)
    d.box('training', (184, 175, 99, 34), 'Training subset',
          ('Oversample after split',), parent='peft-lane', title_size=8.95, detail_size=8.15)
    d.box('validation', (291, 175, 104, 34), 'Internal validation',
          ('Original subset',), parent='peft-lane', title_size=8.95, detail_size=8.15)
    d.edge('inner-split', 'training', bends=((233.5, 168),))
    d.edge('inner-split', 'validation', bends=((343, 168),))
    d.junction('inputs-to-fit', 289, 215, parent='peft-lane')
    d.edge('training', 'inputs-to-fit', bends=((233.5, 215),), arrow=False)
    d.edge('validation', 'inputs-to-fit', bends=((343, 215),), arrow=False)
    d.box('fit', (184, 221, 210, 40), 'Fit model and select checkpoint',
          ('Fit on training data', 'Select by internal validation Macro-F1'), parent='peft-lane')
    d.edge('inputs-to-fit', 'fit')

    d.junction('inputs-to-test', 343, 268, parent='peft-lane')
    d.edge('fit', 'inputs-to-test', bends=((289, 268),), arrow=False)
    d.edge('test', 'inputs-to-test', bends=((445.5, 268),), arrow=False, color=ORANGE)
    d.box('predict', (212, 275, 262, 23), 'Predict on the held-out test fold',
          parent='peft-lane', stroke=ORANGE, title_size=9.25)
    d.edge('inputs-to-test', 'predict', color=ORANGE)
    d.box('pool', (203, 308, 280, 32), 'Repeat across all ten outer folds',
          ('Pool one out-of-fold prediction per instance',), parent='peft-lane',
          stroke=ORANGE, title_size=9.2)
    d.edge('predict', 'pool')

    d.box('table', (5, 361, 494, 67), 'Instance-Level Prediction Alignment',
          container=True, top=1.5, title_size=10.2, stroke=INK)
    d.edge('inference-output', 'table', end=(75.5 / 494, 0))
    d.edge('pool', 'table', end=(338 / 494, 0))
    x = 5
    for i, (width, header, notation) in enumerate((
        (87, 'Instance\nidentifier', 'i'),
        (68, 'True label', 'y(i)'),
        (103, 'Zero-Shot\nprediction', 'ZS(i)'),
        (104, 'Prompting\nprediction', 'Prompt(i)'),
        (132, 'PEFT out-of-fold\nprediction', 'OOF(i)'),
    ), start=1):
        d.box(f'header-{i}', (x, 381, width, 25), header, parent='table', fill=PALE_GRAY,
              title_size=8.3)
        d.box(f'notation-{i}', (x, 406, width, 22), notation, parent='table',
              title_size=8.55, bold=False)
        x += width
    d.box('paired-tests', (132, 443, 241, 25), 'Paired Statistical Comparisons',
          fill=PALE_GRAY, title_size=10.1)
    d.edge('table', 'paired-tests')
    d.write('Figure_2_Prediction_Alignment.drawio')


if __name__ == '__main__':
    FIGURES.mkdir(exist_ok=True)
    architecture()
    alignment()
