# NLP Recipe Ingredient Parser

**Structured Recipe Ingredient Extraction: A Comparison of Rule-Based Parsing and Sequence Labeling**

Natural Language Processing course project.

Developed by **Kerem Kuzgun** and **Furkan Akteke**

## Overview

NLP Ingredient Parser converts unstructured English recipe
ingredient lines into structured information.

The project compares two different NLP approaches:

- Rule-based extraction using regular expressions.
- Named Entity Recognition using a trained spaCy model.

Both approaches extract three primary fields:

| Field | Description |
|---|---|
| MIKTAR | Ingredient quantity |
| BIRIM | Measurement unit |
| MALZEME | Ingredient name |

For example:

```text
3 tablespoons melted unsalted butter
```

Expected enriched output:

```json
{
  "quantity": 3,
  "unit": "tablespoon",
  "ingredient": "unsalted butter",
  "preparation": ["melted"]
}
```

## Application Screenshots

### Main Interface

![Main Interface](docs/screenshots/main.png)

### Ingredient Analysis

![Ingredient Analysis](docs/screenshots/analysis.png)

### Model Performance

![Model Performance](docs/screenshots/performance.png)

### Error Analysis

![Error Analysis](docs/screenshots/error_analysis.png)

## Features

- Regex-based ingredient parsing
- Custom-trained spaCy NER model
- Quantity and fraction normalization
- Measurement unit normalization
- Package and compound measurement handling
- Ingredient qualifier recovery
- Preparation information extraction
- Complex ingredient structure detection
- Input validation and safety checks
- CSV and JSON export
- Interactive Streamlit application
- Model performance comparison
- Error analysis
- Ablation study
- Execution-time benchmarking
- Automated regression tests

## System Architecture

```mermaid
flowchart TD
    A[Ingredient Text] --> B[Input Validation]
    B --> C[Normalization]
    C --> D[Regex Parser]
    C --> E[spaCy NER]
    D --> F[Post-processing]
    E --> F
    F --> G[Structured Information]
    G --> H[Streamlit Interface]
    G --> I[CSV and JSON Export]
```

## Parser Versions

| Version | Description |
|---|---|
| V1 | Baseline Regex and spaCy NER |
| V2 | Additional normalization and post-processing |
| Plus | Enriched ingredient analysis and safety checks |

The spaCy-based versions use the same trained model.
V2 and Plus introduce additional processing layers rather
than separately trained neural networks.

## Dataset

The project uses the New York Times Ingredient Phrase Tagger
dataset.

| Dataset stage | Records |
|---|---:|
| Original dataset | 179,207 |
| Cleaned dataset | 79,348 |
| Training set | 63,478 |
| Validation set | 7,935 |
| Test set | 7,935 |

The dataset contains English recipe ingredient phrases
and associated structured annotations.

**Original dataset:**

https://github.com/nytimes/ingredient-phrase-tagger

The original NYT repository specifies the Apache 2.0 license.
Credit belongs to The New York Times Company and the
original dataset contributors.

Raw and generated NYT datasets are not redistributed in
this repository. They can be obtained and prepared
using the original source and the provided scripts.

## Model

The custom spaCy pipeline uses:

- Tok2Vec
- Named Entity Recognition (NER)
- Three entity labels: MIKTAR, BIRIM and MALZEME

The best trained model is included in:

```text
models/model-best/
```

## Results

### NYT Test Set

Evaluation on 7,935 test records.

| Method | Micro F1 | Exact Match |
|---|---:|---:|
| Regex V1 | 76.40% | 46.82% |
| spaCy V1 | 85.38% | 63.26% |
| Regex V2 | 76.91% | 47.84% |
| spaCy V2 | 85.40% | 63.28% |

### Baseline Field-Level F1

| Field | Regex | spaCy |
|---|---:|---:|
| Quantity | 93.86% | 93.86% |
| Unit | 90.42% | 91.03% |
| Ingredient | 50.99% | 73.45% |

The spaCy-based approach performs particularly well
on ingredient name extraction.

![F1 Comparison](results/f1_comparison.png)

### Additional Synthetic Evaluation

A separate set of 60 synthetic ingredient examples was
used to examine normalization and enrichment behavior.

| Method | Micro F1 |
|---|---:|
| Regex V1 | 81.41% |
| Regex V2 | 94.15% |
| Regex Plus | 97.86% |
| spaCy V1 | 88.25% |
| spaCy V2 | 94.19% |
| spaCy Plus | 96.02% |

These results describe performance on the synthetic
examples and should not be interpreted as general
real-world accuracy.

Independent human verification of the reference labels
was not established.

### Error Analysis

The project examines:

- Quantity and fraction errors
- Measurement unit errors
- Ingredient boundary errors
- Missing ingredient qualifiers
- Complex expressions
- Preparation extraction errors

![Category Comparison](results/category_comparison.png)

### Ablation Study and Benchmark

Additional experiments investigate the contribution of
normalization layers and execution-time characteristics.

Results are available in:

```text
results/ablation/
results/benchmark/
```

## Installation

Tested with Python 3.12.10.

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements-lock.txt
```

## Run the Application

From the project root:

```powershell
python -m streamlit run app_plus.py
```

The application provides:

- Ingredient analysis
- Model performance comparison
- Error analysis
- Improvements and experiments
- Project information

## Dataset Preparation

To reproduce dataset-dependent experiments, download
the NYT dataset from its original source.

```powershell
New-Item -ItemType Directory -Force data | Out-Null

Invoke-WebRequest `
  -Uri "https://raw.githubusercontent.com/nytimes/ingredient-phrase-tagger/master/nyt-ingredients-snapshot-2015.csv" `
  -OutFile "data/nyt-ingredients.csv"
```

Prepare the data:

```powershell
python prepare_data.py
python prepare_spacy_data.py
```

Model training and evaluation scripts are also provided.

A complete reproduction of all experimental results
may require running the corresponding evaluation scripts.

## Project Structure

```text
NLP-Recipe-Ingredient-Parser/
|
|-- app.py
|-- app_plus.py
|-- analysis_service.py
|-- regex_parser.py
|-- inference_v2.py
|-- quantity_normalization.py
|-- unit_normalization.py
|-- package_normalization.py
|-- compound_unit_normalization.py
|-- ingredient_normalization.py
|-- ingredient_details.py
|-- preparation_extraction.py
|-- complex_ingredient.py
|-- input_validation.py
|-- safe_input.py
|-- prepare_data.py
|-- prepare_spacy_data.py
|-- train_spacy.py
|-- evaluate.py
|-- evaluate_v2.py
|-- evaluate_independent.py
|-- error_analysis.py
|-- ablation_study.py
|-- benchmark.py
|-- run_all_tests.py
|-- models/
|-- results/
|-- tests/
|-- data/
|-- config.cfg
|-- requirements.txt
|-- requirements-lock.txt
|-- README.md
```

## Testing

Run the regression test suite:

```powershell
python run_all_tests.py
```

The final development regression run recorded:

- 31/31 Python syntax checks passed
- 12/12 regression test groups passed
- 46 academic CSV files preserved without modification

Some experiments and full regression checks may require
the locally prepared data and result files.

## Limitations

- The current system targets English ingredient phrases.
- Unusual quantity ranges may cause NER errors.
- Complex alternatives cannot always be fully extracted.
- V2 improvements were investigated using the original
  test-set errors. Its NYT results are therefore not
  an untouched independent evaluation.
- The additional 60-example evaluation uses synthetic
  examples with unverified independent human annotation.
- No completed external real-world evaluation is claimed.

Method agreement does not guarantee prediction accuracy.

## Technologies

- Python
- spaCy
- Regular Expressions
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit

## Author

**Kerem Kuzgun** and **Furkan Akteke**

Computer Engineering

Natural Language Processing Course Project
