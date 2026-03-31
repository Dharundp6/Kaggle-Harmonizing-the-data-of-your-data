# Claude Multi-Agent SDRF Extraction Pipeline

**Kaggle Competition:** Harmonizing the Data of Your Data

**Author:** Dharun Prasanth S

## Method

Multi-agent LLM extraction pipeline using Claude Opus 4.6 for proteomics SDRF metadata extraction from 15 scientific papers.

### Architecture

```
Paper Text (JSON) --> Claude Opus Agents (5 parallel) --> Raw Extractions
                                                              |
PRIDE API ----------> Cross-validation ---------------------->|
                                                              v
                                                     Ontology Normalization
                                                       (UNIMOD, PSI-MS)
                                                              |
                                                              v
                                                     Per-file Metadata
                                                    (filename parsing)
                                                              |
                                                              v
                                                    Conservative Pruning
                                                              |
                                                              v
                                                       submission.csv
```

### Key Techniques

1. **5 Parallel Claude Agents**: Each PXD gets a dedicated Claude Opus 4.6 subagent that analyzes the full paper text (title, abstract, methods) to extract global and per-file SDRF metadata fields.

2. **PRIDE API Cross-validation**: Authoritative paper-level fields (instrument, organism, modifications) are validated against the PRIDE proteomics repository API to correct LLM hallucinations.

3. **Ontology Normalization**: Extracted values are normalized to standard ontology formats:
   - UNIMOD for protein modifications (e.g., "Carbamidomethyl" -> "NT=Carbamidomethyl;AC=UNIMOD:4")
   - PSI-MS controlled vocabulary for instruments, fragmentation methods, labels
   - Training data used to build lookup tables mapping human-readable terms to full ontology-coded values

4. **Filename-based Per-file Metadata**: Raw filenames are parsed with PXD-specific regex patterns to extract per-sample metadata (biological replicates, fraction identifiers, conditions, treatments).

5. **Conservative Column Pruning**: Over-extracted columns (those unlikely to appear in ground truth) are pruned to avoid false positives in set-based F1 scoring. Only columns with high confidence are retained.

### Scoring Mechanics

The competition uses set-based F1 scoring:
- Group by (PXD, column) to get unique non-null values
- Values with `NT=` prefix are stripped to just the NT portion for comparison
- String similarity clustering at threshold >= 0.80
- Macro-averaged precision/recall per (PXD, column) pair
- Only columns present in BOTH solution AND submission are scored

## Results

- **Best Kaggle score:** 0.36 (leaderboard)
- **Submission:** 1659 rows, 81 columns (exact match to SampleSubmission.csv format)

## Files

- `submission.csv` - Final submission (1659 rows x 81 columns)
- `pipeline.py` - Minimal working example of the extraction pipeline
- `requirements.txt` - Python dependencies
- `README.md` - This file

## Usage

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python pipeline.py
```

Note: Running the full pipeline requires an Anthropic API key and takes approximately 30 minutes due to LLM extraction calls. The pre-generated `submission.csv` is included for convenience.
