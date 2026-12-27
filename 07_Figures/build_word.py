"""Place the five generated figures and their native captions in a Word file."""

import argparse
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.opc.part import Part
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor
from lxml import etree

from generate_figures import FIGURES, WIDTH_MM


EXHIBITS = (('Figure_1_Protocol_Architecture', 'Architecture of the Proposed Unified Evaluation Protocol', 'A workflow from shared benchmarks through standardized, controlled, and paradigm-specific settings to three parallel LLaMA branches, with complementary evaluations feeding performance and efficiency.', 'The protocol categorizes experimental elements and aligns predictions from zero-shot inference, prompting, and parameter-efficient fine-tuning (PEFT) on common benchmark instances. Complementary models inform performance and efficiency. Statistical and qualitative analyses use the configurations specified for each analysis. Conclusions apply within the evaluated models, configurations, datasets, and execution conditions.'), ('Figure_2_Prediction_Alignment', 'Cross-Validation and Instance-Level Prediction Alignment', 'Two paths align full-dataset single-pass predictions and pooled PEFT out-of-fold predictions on the same records by instance identifier and true label before paired comparisons.', 'Single-pass predictions and pooled PEFT predictions are matched on the same records using text, true labels, and source-row identifiers. Oversampling follows the internal split and is confined to the training subset. Dependencies from overlapping training sets persist after pooling. The main stratified cross-validation operates at the record level, so identical texts can span partitions. The manuscript reports the grouped sensitivity evaluation separately.'), ('Figure_3_Performance_and_Prompt_Sensitivity', 'Cross-Paradigm Performance and Prompt Configuration Sensitivity', 'Grouped bars show four LLaMA performance series. Two signed heatmaps show the difference from each model’s instruction-only baseline for all seven prompts.', '(a) The LLaMA comparison shows full-dataset inference scores and mean ten-fold PEFT scores. Few-Shot is the prompting configuration selected for the main paired analysis. The best observed bars show descriptive maxima for Prompting and PEFT on each dataset. (b)–(c) Each cell shows a descriptive Macro-F1 difference from the instruction-only Zero-Shot baseline for that model and dataset. ZS denotes zero-shot, FS few-shot, and CoT chain-of-thought-style instructions.'), ('Figure_4_Performance_and_Inference_Efficiency', 'Classification Performance and Inference Efficiency', 'Three scatter panels show local inference latency on a shared log scale and Macro-F1. Markers identify model families and prompting or PEFT configurations.', 'Each point pairs a configuration’s latency and Macro-F1 on the local NVIDIA A100 (40 GB) setup. Inference scores cover the full dataset, and PEFT scores are ten-fold means. Latencies reflect the documented execution settings and batch sizes. The manuscript reports GPT-4o API timings and PEFT training costs separately.'), ('Figure_5_Paired_Bootstrap_Intervals', 'Paired Macro-F1 Differences with 95% Bootstrap Confidence Intervals', 'Nine point estimates and horizontal intervals are grouped by dataset. Prompting minus Zero-Shot is negative across the three datasets. Both PEFT contrasts are positive.', 'The selected LLaMA configurations are instruction-only Zero-Shot, Few-Shot prompting, and DoRA with Compound Sparse Attention enabled. The configurations were selected after the results were available and before statistical testing. PEFT scores use pooled out-of-fold predictions. The individual, unadjusted 95% percentile intervals use 2,000 paired resamples of matched instances with replacement (seed 42). They quantify uncertainty conditional on the fitted models and generated predictions and exclude retraining variability. Bonferroni correction applies to the McNemar tests.'))


def add_vector_picture(document, paragraph, stem, alt_text):
    inline = paragraph.add_run().add_picture(str(FIGURES / f'{stem}.png'), width=Mm(WIDTH_MM))
    for distance in ('distT', 'distB', 'distL', 'distR'):
        inline._inline.set(distance, '0')
    inline._inline.docPr.set('descr', alt_text)
    blip = inline._inline.xpath('.//a:blip')[0]
    extensions = OxmlElement('a:extLst')
    extension = OxmlElement('a:ext')
    extension.set('uri', '{96DAC541-7B7A-43D3-8B79-37D633B846F1}')
    svg_namespace = 'http://schemas.microsoft.com/office/drawing/2016/SVG/main'
    svg_ref = etree.SubElement(extension, f'{{{svg_namespace}}}svgBlip', nsmap={'asvg': svg_namespace})
    package = document.part.package
    part = Part(package.next_partname('/word/media/figureVector%d.svg'), 'image/svg+xml',
                (FIGURES / f'{stem}.svg').read_bytes(), package)
    svg_ref.set(qn('r:embed'), document.part.relate_to(part, RELATIONSHIP_TYPE.IMAGE))
    extensions.append(extension)
    blip.append(extensions)


def add_caption(document, index, title, explanation):
    paragraph = document.add_paragraph(style='Caption')
    paragraph.add_run('Fig. ').bold = True
    sequence = OxmlElement('w:fldSimple')
    sequence.set(qn('w:instr'), 'SEQ Figure \\* ARABIC')
    run = OxmlElement('w:r')
    properties = OxmlElement('w:rPr')
    properties.append(OxmlElement('w:b'))
    run.append(properties)
    value = OxmlElement('w:t')
    value.text = str(index)
    run.append(value)
    sequence.append(run)
    paragraph._p.append(sequence)
    paragraph.add_run(f'. {title}. ').bold = True
    paragraph.add_run(explanation)


def build(destination):
    document = Document()
    section = document.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.left_margin = Mm(16)
    section.right_margin = Mm(16)
    section.top_margin = Mm(18)
    section.bottom_margin = Mm(18)

    for style_name in ('Normal', 'Caption'):
        style = document.styles[style_name]
        style.font.name = 'Arial'
        style.font.size = Pt(10.5)
        style.font.color.rgb = RGBColor.from_string('202124')
        style.font.italic = False
        style.font.bold = False
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(0)
        style.paragraph_format.line_spacing = 1.15
    caption_style = document.styles['Caption'].paragraph_format
    caption_style.space_before = Pt(9)
    caption_style.keep_together = True
    caption_style.keep_with_next = False

    document.core_properties.title = 'Publication Figures for the Unified Evaluation Protocol'
    document.core_properties.subject = 'Cross-Paradigm Mobile App Review Classification'
    document.core_properties.author = ''
    document.core_properties.last_modified_by = ''
    document.core_properties.comments = ''
    document.settings.element.append(OxmlElement('w:doNotAutoCompressPictures'))
    for i, (stem, title, alt, description) in enumerate(EXHIBITS, start=1):
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.keep_with_next = True
        paragraph.paragraph_format.page_break_before = i > 1
        paragraph.paragraph_format.line_spacing = 1
        add_vector_picture(document, paragraph, stem, alt)
        add_caption(document, i, title, description)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document.save(destination)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=Path('UEP_Publication_Figures.docx'))
    build(cli.parse_args().output)
