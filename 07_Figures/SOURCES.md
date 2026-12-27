# UEP publication figures

The source manuscript is **A Unified Evaluation Protocol for Cross-Paradigm Mobile App Review Classification(20261226-110038).docx**. Table titles below identify the sources in that revision. The figures are formatted at 178 mm wide.

## Figure sources

| Figure | Source in the manuscript | What is displayed |
| --- | --- | --- |
| 1. Architecture of the Proposed Unified Evaluation Protocol | **Classification of Experimental Elements as Standardized, Controlled, or Paradigm-Specific**, **Operationalisation and Reusability of the Proposed Protocol**, **Learning Paradigms and Models Used in This Study**, and the **Cross-Paradigm Comparison** subsection of **Experiments** | The shared checkpoint is standardized within the LLaMA comparison. The dashed branch connects complementary models to classification performance and efficiency. The manuscript specifies configurations separately for statistical and qualitative analyses. |
| 2. Cross-Validation and Instance-Level Prediction Alignment | **Experimental Setup Summary Across Zero-Shot, Prompting, and Fine-Tuning Paradigms**, **Training Strategy**, **Statistical Analysis**, and **Grouped Evaluation for Overlap Sensitivity** | The fold strip illustrates one rotation of the main record-level, stratified protocol. The five-column alignment row contains symbolic notation. The split precedes oversampling, and checkpoint selection uses validation Macro-F1. |
| 3(a). Cross-paradigm performance | **Zero-Shot Classification Results Across Model Families and Datasets**, **Prompting Strategy Results for Meta-Llama-3-8B-Instruct and GPT-4o Across Datasets**, **Meta-Llama-3-8B-Instruct PEFT Results Across Datasets (LoRA vs DoRA)**, and **Meta-Llama-3-8B-Instruct Performance Across Learning Paradigms (best configuration per dataset)** | The best prompting and PEFT values are the observed maxima for each dataset on LLaMA. PEFT uses fold means. The bars also show instruction-only Zero-Shot and the Few-Shot configuration selected for the main paired analysis. |
| 3(b)–(c). Prompt sensitivity | **Zero-Shot Classification Results Across Model Families and Datasets** and **Prompting Strategy Results for Meta-Llama-3-8B-Instruct and GPT-4o Across Datasets** | Each descriptive difference subtracts the matching instruction-only score from the prompt score at the four-decimal precision reported in the manuscript. Both models use the same signed colour scale. |
| 5. Paired Macro-F1 Differences with 95% Bootstrap Confidence Intervals | **Paired Bootstrap Confidence Intervals for Macro-F1 Differences** and **Statistical Analysis** | The nine point estimates and bounds are transcribed as reported. The selected PEFT configuration uses pooled held-out predictions. |
| 4. Classification Performance and Inference Efficiency | **Zero-Shot Classification Results Across Model Families and Datasets**, **Prompting Strategy Results for Meta-Llama-3-8B-Instruct and GPT-4o Across Datasets**, **Meta-Llama-3-8B-Instruct PEFT Results Across Datasets (LoRA vs DoRA)**, **Inference Latency and Throughput per Sample Across Zero-Shot Models (Exp 1)**, **Inference Latency per Sample Across Prompting Configurations (Exp 2)**, **PEFT Computational Efficiency Across Configurations (Exp 3)**, and **Efficiency Metrics** | The 69 points pair the scores and local timings by model, configuration, and dataset. Zero-shot markers group the embedding and NLI models by family, and the CSV identifies the individual models. The three panels share a logarithmic latency scale and a linear Macro-F1 scale. The Pan inset magnifies the local LLaMA cluster at its recorded coordinates. |

## Data files

| CSV | Source and use |
| --- | --- |
| `data/zero_shot.csv` | Macro-F1 from **Zero-Shot Classification Results Across Model Families and Datasets** and seconds per sample from **Inference Latency and Throughput per Sample Across Zero-Shot Models (Exp 1)**. Blank local timing fields identify GPT-4o API runs. |
| `data/prompting.csv` | Macro-F1 from **Prompting Strategy Results for Meta-Llama-3-8B-Instruct and GPT-4o Across Datasets** and seconds per sample from **Inference Latency per Sample Across Prompting Configurations (Exp 2)**. Blank local timing fields identify GPT-4o API runs. |
| `data/peft.csv` | Fold-mean Macro-F1 from **Meta-Llama-3-8B-Instruct PEFT Results Across Datasets (LoRA vs DoRA)**, confirmed against **Fold-Level Dispersion of Macro-F1 Across PEFT Configurations (Exp 3)**. Latency in milliseconds per sample from **PEFT Computational Efficiency Across Configurations (Exp 3)**. |
| `data/paired_bootstrap.csv` | The nine estimates and interval endpoints from **Paired Bootstrap Confidence Intervals for Macro-F1 Differences**. |
| `data/figure3_bars.csv` | Derived from the zero-shot, prompting, and PEFT CSVs. Includes the actual configuration behind each descriptive maximum. |
| `data/figure3_heatmaps.csv` | Derived from the zero-shot and prompting CSVs. Includes both inputs and the signed difference. |
| `data/figure4_scatter.csv` | Derived from the three performance and efficiency CSVs. Seconds per sample are multiplied by 1,000 for local zero-shot and prompting. PEFT latencies are already in milliseconds per sample. |

The LLaMA Few-Shot heatmap cell for Pan is −0.1592 when calculated from the printed scores 0.3676 and 0.5268. Figure 5 reproduces the paired bootstrap table’s estimate of −0.1591 for the same comparison.

## Editable diagrams

Open `figures/Figure_1_Protocol_Architecture.drawio` and `figures/Figure_2_Prediction_Alignment.drawio` directly in draw.io. Each file contains native boxes, labels and connected arrows. Run `python generate_drawio.py` to regenerate the two files.

## Regenerate the figures

Run `python generate_figures.py --output ../regenerated_figures` with Python 3.10 or later, Matplotlib, NumPy, and Liberation Sans installed. The script reads the four source CSVs and regenerates the three plot CSVs and all five SVG, PDF, and 600 dpi PNG files in the new output folder. The SVG exports retain editable text.

Run `python build_word.py` with python-docx installed to regenerate the Word document with native captions and embedded SVGs with PNG previews.

Final manuscript numbering follows first appearance: Figure 4 is efficiency; Figure 5 is the paired-bootstrap forest plot. Source manuscript data are unchanged.
