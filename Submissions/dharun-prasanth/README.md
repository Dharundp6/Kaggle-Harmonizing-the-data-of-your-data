# Multi-Agent LLM SDRF Extraction Pipeline

**Author:** Dharun Prasanth S
**Kaggle Score:** 0.36 (Best)

## Method

This pipeline extracts SDRF proteomics metadata from 15 scientific papers using a multi-agent LLM extraction architecture with several post-processing layers.

### Architecture

```
Paper Text (JSON) --> LLM Extraction (5 parallel agents)
                          |
                          v
                    Raw Extractions (JSON cache)
                          |
                          v
                    PRIDE API Cross-Validation
                          |
                          v
                    Ontology Normalization (UNIMOD, PSI-MS)
                          |
                          v
                    Per-File Metadata Assignment (filename parsing)
                          |
                          v
                    Column Pruning (training frequency analysis)
                          |
                          v
                    Final Submission CSV (1659 rows, 81 columns)
```

### Key Techniques

1. **Multi-Agent Extraction:** 5 specialized LLM agents process PXD clusters in parallel:
   - Agent 1: PXD061195 (1376 rows, 83% of data) - TMTpro label assignment
   - Agent 2: Clinical PXDs (Alzheimer's, Prion, Prostate, Mitochondrial)
   - Agent 3: Cell Biology PXDs (Melanoma, HCMV, E. coli, Single-cell)
   - Agent 4: Specialty PXDs (Glioblastoma, Osteoarthritis, HUVEC, Mouse brain)
   - Agent 5: Remaining PXDs + Final Assembly

2. **PRIDE API Cross-Validation:** Instrument names, organism, and dataset metadata verified against PRIDE repository API.

3. **Ontology Normalization:** Modifications normalized to UNIMOD format, instruments to PSI-MS controlled vocabulary.

4. **Per-File Metadata from Filenames:** Regex-based parsing of raw filenames to extract fraction identifiers, biological replicates, experimental conditions, and TMTpro channel assignments.

5. **Conservative Column Pruning:** Columns appearing in 0% of 102 training PXDs pruned to "Not Applicable" to avoid F1=0 penalties from over-extraction.

### Key Findings

- Training GT averages 17.4 scored columns per PXD; naive LLM extraction produces ~38 columns/PXD (2.2x over-extraction)
- Over-extracted columns that don't exist in GT score F1=0, dragging down the mean
- PXD061195 (83% of rows) dominates the score - TMTpro 16-plex label assignment is critical
- The scorer strips NT= prefixes, so only the value name matters for matching
- Conservative fixes (organism case, wrong disease, contradictory modifications) are safer than aggressive pruning

## Results

| Metric | Value |
|--------|-------|
| Kaggle Score | 0.36 |
| Rows | 1659 |
| Columns | 81 |
| Scored Pairs | ~555 |

## Installation & Usage

```bash
pip install -r requirements.txt
python pipeline.py
```

## References

- SDRF-Proteomics specification: https://github.com/bigbio/proteomics-sample-metadata
- PRIDE Archive API: https://www.ebi.ac.uk/pride/ws/archive/v2
- UNIMOD: http://www.unimod.org/
- PSI-MS Controlled Vocabulary: https://www.ebi.ac.uk/ols/ontologies/ms
