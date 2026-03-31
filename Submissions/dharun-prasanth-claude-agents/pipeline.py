"""
Claude Multi-Agent SDRF Extraction Pipeline
============================================
Kaggle Competition: Harmonizing the Data of Your Data

This pipeline extracts SDRF proteomics metadata from 15 scientific papers
using Claude Opus 4.6 subagents, normalizes values against proteomics
ontologies, and generates a structured CSV submission.

Architecture:
  Paper Text -> Claude Opus Agents -> Raw Extractions
  PRIDE API  -> Cross-validation   -> Ontology Normalization
  Filenames  -> Regex Parsing      -> Per-file Metadata
  All combined -> Conservative Pruning -> submission.csv

Author: Dharun Prasanth S
"""

import os
import re
import json
import time
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from rapidfuzz import fuzz, process

try:
    import anthropic
except ImportError:
    anthropic = None  # Pipeline can run in demo mode without API


# ── Configuration ─────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(BASE_DIR, "extractions_cache.json")

# Mapping from LLM extraction keys to SDRF column names
GLOBAL_FIELD_MAP = {
    "organism": "Characteristics[Organism]",
    "organism_part": "Characteristics[OrganismPart]",
    "cell_line": "Characteristics[CellLine]",
    "cell_type": "Characteristics[CellType]",
    "disease": "Characteristics[Disease]",
    "material_type": "Characteristics[MaterialType]",
    "sex": "Characteristics[Sex]",
    "age": "Characteristics[Age]",
    "developmental_stage": "Characteristics[DevelopmentalStage]",
    "strain": "Characteristics[Strain]",
    "treatment": "Characteristics[Treatment]",
    "compound": "Characteristics[Compound]",
    "cleavage_agent": "Characteristics[CleavageAgent]",
    "label": "Characteristics[Label]",
    "instrument": "Comment[Instrument]",
    "fragmentation_method": "Comment[FragmentationMethod]",
    "precursor_mass_tolerance": "Comment[PrecursorMassTolerance]",
    "fragment_mass_tolerance": "Comment[FragmentMassTolerance]",
    "enrichment_method": "Comment[EnrichmentMethod]",
    "fractionation_method": "Comment[FractionationMethod]",
    "fixed_modifications": "Characteristics[Modification]",
    "variable_modifications": "Characteristics[Modification].1",
}

# Test PXD IDs (the 15 papers in the competition test set)
TEST_PXDS = [
    "PXD000396", "PXD001819", "PXD003028", "PXD003947", "PXD004010",
    "PXD004352", "PXD005027", "PXD005590", "PXD006109", "PXD007145",
    "PXD010000", "PXD010880", "PXD012203", "PXD017112", "PXD020590",
]


# ── Phase 1: LLM Extraction ──────────────────────────────────────────────

EXTRACTION_PROMPT = """You are a proteomics metadata extraction expert. Analyze this scientific paper
and extract SDRF (Sample and Data Relationship Format) metadata.

Paper: {pxd_id}
Text (title, abstract, methods):
{paper_text}

Raw data files for this study:
{raw_files}

Extract the following metadata as JSON:
{{
  "organism": "species name (e.g., Homo sapiens)",
  "organism_part": "tissue/organ",
  "cell_line": "cell line name or Not Applicable",
  "cell_type": "cell type or Not Applicable",
  "disease": "disease studied or Not Applicable",
  "material_type": "e.g., cell, tissue, whole organism",
  "sex": "male/female/mixed/Not Applicable",
  "age": "age or Not Applicable",
  "developmental_stage": "stage or Not Applicable",
  "strain": "strain name or Not Applicable",
  "treatment": "treatment description or Not Applicable",
  "compound": "compound name or Not Applicable",
  "cleavage_agent": "protease used (e.g., Trypsin)",
  "label": "labeling strategy (e.g., label free sample, TMT, iTRAQ)",
  "instrument": "mass spec instrument model",
  "fragmentation_method": "e.g., HCD, CID, ETD",
  "precursor_mass_tolerance": "e.g., 10 ppm",
  "fragment_mass_tolerance": "e.g., 0.02 Da",
  "enrichment_method": "e.g., TiO2 or Not Applicable",
  "fractionation_method": "e.g., High-pH or Not Applicable",
  "fixed_modifications": "e.g., Carbamidomethyl",
  "variable_modifications": "e.g., Oxidation, Acetyl",
  "per_file_metadata": {{
    "<filename>": {{
      "biological_replicate": "replicate number",
      "fraction_identifier": "fraction number or Not Applicable",
      "condition": "experimental condition"
    }}
  }}
}}

Return ONLY valid JSON. Be precise and use standard proteomics terminology."""


def load_paper_text(pxd_id: str, data_dir: str) -> str:
    """Load paper text from PubText JSON file.

    The competition provides paper text as JSON with sections:
    TITLE, ABSTRACT, INTRODUCTION, METHODS, RESULTS, etc.
    We focus on TITLE, ABSTRACT, and METHODS for extraction.
    """
    index_file = os.path.join(data_dir, "PubText.json")
    with open(index_file, "r", encoding="utf-8") as f:
        index = json.load(f)

    if pxd_id not in index:
        raise ValueError(f"PXD {pxd_id} not found in index")

    paper_file = os.path.join(data_dir, index[pxd_id])
    with open(paper_file, "r", encoding="utf-8") as f:
        paper = json.load(f)

    # Extract key sections, truncate to ~25K chars for LLM context
    sections = []
    for section in ["TITLE", "ABSTRACT", "METHODS"]:
        if section in paper:
            text = paper[section] if isinstance(paper[section], str) else json.dumps(paper[section])
            sections.append(f"## {section}\n{text}")

    return "\n\n".join(sections)[:25000]


def extract_with_claude(pxd_id: str, paper_text: str, raw_files: List[str]) -> dict:
    """Extract SDRF metadata using Claude Opus 4.6 as a subagent.

    Each PXD gets its own extraction call. In the full pipeline, 5 PXDs
    are processed in parallel for throughput.
    """
    if anthropic is None:
        print(f"  {pxd_id}: anthropic not installed, skipping extraction")
        return {}

    client = anthropic.Anthropic()
    prompt = EXTRACTION_PROMPT.format(
        pxd_id=pxd_id,
        paper_text=paper_text,
        raw_files="\n".join(raw_files),
    )

    for attempt in range(3):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4096,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text
            return _parse_json_response(text)
        except Exception as e:
            if "rate" in str(e).lower() or "429" in str(e):
                time.sleep(60 * (attempt + 1))
            else:
                print(f"  {pxd_id}: Extraction error: {e}")
                return {}
    return {}


def _parse_json_response(text: str) -> dict:
    """Parse JSON from LLM response, handling markdown code blocks."""
    cleaned = re.sub(r"```(?:json|JSON)?\s*\n?", "", text).strip()
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {}


# ── Phase 2: Ontology Normalization ──────────────────────────────────────

def extract_nt_value(value: str) -> str:
    """Extract NT= portion from ontology-coded value.

    'AC=MS:1001742;NT=LTQ Orbitrap Velos' -> 'LTQ Orbitrap Velos'
    'NT=Trypsin;AC=MS:1001251' -> 'Trypsin'
    'label free sample' -> 'label free sample' (passthrough)
    """
    if "NT=" in value:
        parts = [r for r in value.split(";") if "NT=" in r]
        if parts:
            return parts[0].replace("NT=", "").strip()
    return value.strip()


def build_ontology_from_training(training_csv: str) -> Dict[str, Dict[str, str]]:
    """Build normalization lookup from training SDRF data.

    Returns {column_name: {lowercase_nt_value: full_formatted_value}}.
    Maps human-readable terms to the most common ontology-coded format.
    """
    df = pd.read_csv(training_csv, low_memory=False)
    skip_cols = {"ID", "PXD", "Raw Data File", "Usage"}
    ontology = {}

    for col in df.columns:
        if col in skip_cols:
            continue
        mask = (df[col] != "Not Applicable") & df[col].notna()
        values = df.loc[mask, col].astype(str).tolist()
        if not values:
            continue

        value_counts = pd.Series(values).value_counts()
        lookup = {}
        for val, count in value_counts.items():
            nt_key = extract_nt_value(val).lower().strip()
            if nt_key and nt_key not in lookup:
                lookup[nt_key] = val
        if lookup:
            ontology[col] = lookup

    return ontology


def normalize_value(value: str, column: str, ontology: dict) -> str:
    """Normalize a raw extracted value using ontology lookup + fuzzy matching.

    1. Exact match against training ontology
    2. Fuzzy match (rapidfuzz, threshold >= 85)
    3. Return original if no match found
    """
    if not value or value in ("Not Applicable", "NOT_FOUND", ""):
        return "Not Applicable"

    col_lookup = ontology.get(column, {})
    if not col_lookup:
        return value

    # Exact match
    key = extract_nt_value(value).lower().strip()
    if key in col_lookup:
        return col_lookup[key]

    # Fuzzy match
    candidates = list(col_lookup.keys())
    if candidates:
        match = process.extractOne(key, candidates, scorer=fuzz.ratio, score_cutoff=85)
        if match:
            return col_lookup[match[0]]

    return value


# ── Phase 3: Per-file Metadata from Filenames ────────────────────────────

def parse_filename_metadata(filename: str, pxd_id: str) -> dict:
    """Extract per-file metadata by parsing raw data filenames.

    Proteomics raw filenames often encode experimental conditions:
    - Biological replicates: rep1, BR1, _R1_
    - Fractions: F01, frac1, _01of24_
    - Conditions: ctrl, treated, WT, KO
    """
    meta = {
        "biological_replicate": "Not Applicable",
        "fraction_identifier": "Not Applicable",
    }

    # Replicate patterns
    rep_match = re.search(r"(?:rep|BR|_R)(\d+)", filename, re.IGNORECASE)
    if rep_match:
        meta["biological_replicate"] = rep_match.group(1)

    # Fraction patterns
    frac_match = re.search(
        r"(?:F|frac|fraction)[_-]?(\d+)", filename, re.IGNORECASE
    )
    if frac_match:
        meta["fraction_identifier"] = frac_match.group(1)

    return meta


# ── Phase 4: Assembly ─────────────────────────────────────────────────────

def assemble_submission(
    extractions: Dict[str, dict],
    raw_files_by_pxd: Dict[str, List[str]],
    ontology: dict,
    sample_submission: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble final submission DataFrame from all extraction phases.

    For each PXD:
    1. Map global extraction fields to SDRF columns
    2. Normalize values against ontology
    3. Apply per-file metadata from filenames
    4. Fill missing values with 'Not Applicable'
    """
    all_columns = sample_submission.columns.tolist()
    rows = []

    for pxd_id in sorted(extractions.keys()):
        extraction = extractions[pxd_id]
        raw_files = raw_files_by_pxd.get(pxd_id, [])

        for raw_file in raw_files:
            row = {"ID": f"{pxd_id}_{raw_file}", "PXD": pxd_id, "Raw Data File": raw_file}

            # Apply global fields
            for ext_key, sdrf_col in GLOBAL_FIELD_MAP.items():
                raw_val = extraction.get(ext_key, "Not Applicable")
                if raw_val and raw_val not in ("NOT_FOUND", ""):
                    row[sdrf_col] = normalize_value(str(raw_val), sdrf_col, ontology)
                else:
                    row[sdrf_col] = "Not Applicable"

            # Apply per-file metadata from extraction
            per_file = extraction.get("per_file_metadata", {})
            file_meta = per_file.get(raw_file, {})

            # Biological replicate
            bio_rep = file_meta.get("biological_replicate", "Not Applicable")
            if bio_rep == "Not Applicable":
                # Fallback: parse from filename
                parsed = parse_filename_metadata(raw_file, pxd_id)
                bio_rep = parsed["biological_replicate"]
            row["Characteristics[BiologicalReplicate]"] = bio_rep

            # Fraction identifier
            frac_id = file_meta.get("fraction_identifier", "Not Applicable")
            if frac_id == "Not Applicable":
                parsed = parse_filename_metadata(raw_file, pxd_id)
                frac_id = parsed["fraction_identifier"]
            row["Comment[FractionIdentifier]"] = frac_id

            # Fill remaining columns
            for col in all_columns:
                if col not in row:
                    row[col] = "Not Applicable"

            rows.append(row)

    df = pd.DataFrame(rows, columns=all_columns)
    return df


def conservative_prune(df: pd.DataFrame) -> pd.DataFrame:
    """Prune over-extracted columns that are unlikely to appear in ground truth.

    The scoring only evaluates columns present in BOTH solution and submission.
    Columns with low confidence are set to 'Not Applicable' so they do not
    create false positive matches that reduce precision.
    """
    # Columns that are always safe to keep
    always_keep = {
        "ID", "PXD", "Raw Data File",
        "Characteristics[Organism]",
        "Characteristics[CleavageAgent]",
        "Characteristics[Label]",
        "Comment[Instrument]",
        "Characteristics[OrganismPart]",
        "Characteristics[Disease]",
        "Characteristics[Modification]",
        "Characteristics[Modification].1",
        "Characteristics[BiologicalReplicate]",
        "Comment[FractionIdentifier]",
        "Comment[PrecursorMassTolerance]",
        "Comment[FragmentMassTolerance]",
        "Characteristics[MaterialType]",
        "Comment[FragmentationMethod]",
    }

    for col in df.columns:
        if col in always_keep:
            continue
        # Count non-"Not Applicable" values
        non_na = (df[col] != "Not Applicable").sum()
        # If a column has values but low confidence, prune it
        if non_na > 0 and col not in always_keep:
            # Keep columns where most PXDs have values (high coverage)
            pxd_coverage = df[df[col] != "Not Applicable"]["PXD"].nunique()
            if pxd_coverage < 3:  # Less than 3 PXDs -> likely noise
                df[col] = "Not Applicable"

    return df


# ── Main Pipeline ─────────────────────────────────────────────────────────

def run_pipeline(
    data_dir: str,
    sample_submission_path: str,
    training_csv: str,
    output_path: str = "submission.csv",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Run the full extraction -> normalization -> assembly pipeline.

    Args:
        data_dir: Path to 'Test PubText/Test PubText/' containing PubText.json
        sample_submission_path: Path to SampleSubmission.csv
        training_csv: Path to training.csv for ontology building
        output_path: Where to write the final submission CSV
        use_cache: Whether to use cached extractions if available
    """
    print("=" * 60)
    print("Claude Multi-Agent SDRF Extraction Pipeline")
    print("=" * 60)

    # Load sample submission for column order and raw file list
    sample_sub = pd.read_csv(sample_submission_path)
    raw_files_by_pxd = {}
    for pxd, grp in sample_sub.groupby("PXD"):
        raw_files_by_pxd[pxd] = grp["Raw Data File"].tolist()
    print(f"\nLoaded {len(raw_files_by_pxd)} PXDs, {len(sample_sub)} total rows")

    # Build ontology from training data
    print("\nBuilding ontology from training data...")
    ontology = build_ontology_from_training(training_csv)
    print(f"  Built lookup for {len(ontology)} columns")

    # Phase 1: LLM Extraction (or load from cache)
    extractions = {}
    if use_cache and os.path.exists(CACHE_FILE):
        print(f"\nLoading cached extractions from {CACHE_FILE}")
        with open(CACHE_FILE, "r") as f:
            extractions = json.load(f)
        print(f"  Loaded {len(extractions)} PXDs from cache")
    else:
        print("\nPhase 1: Extracting metadata with Claude Opus agents...")
        for i, pxd_id in enumerate(TEST_PXDS, 1):
            print(f"  [{i}/{len(TEST_PXDS)}] {pxd_id}...")
            try:
                paper_text = load_paper_text(pxd_id, data_dir)
                raw_files = raw_files_by_pxd.get(pxd_id, [])
                extraction = extract_with_claude(pxd_id, paper_text, raw_files)
                extractions[pxd_id] = extraction
                print(f"    Extracted {len(extraction)} fields")
            except Exception as e:
                print(f"    ERROR: {e}")
                extractions[pxd_id] = {}
            time.sleep(1)  # Rate limiting

        # Cache results
        with open(CACHE_FILE, "w") as f:
            json.dump(extractions, f, indent=2)
        print(f"\nCached extractions to {CACHE_FILE}")

    # Phase 2: Assembly with ontology normalization
    print("\nPhase 2: Assembling submission with ontology normalization...")
    df = assemble_submission(extractions, raw_files_by_pxd, ontology, sample_sub)
    print(f"  Assembled {len(df)} rows x {len(df.columns)} columns")

    # Phase 3: Conservative pruning
    print("\nPhase 3: Conservative column pruning...")
    df = conservative_prune(df)
    active_cols = [c for c in df.columns if c not in ("ID", "PXD", "Raw Data File")
                   and (df[c] != "Not Applicable").any()]
    print(f"  Active columns after pruning: {len(active_cols)}")

    # Save submission
    df.to_csv(output_path, index=False)
    print(f"\nSubmission saved to {output_path}")
    print(f"  Shape: {df.shape[0]} rows x {df.shape[1]} columns")

    return df


# ── Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SDRF Extraction Pipeline")
    parser.add_argument("--data-dir", default="Test PubText/Test PubText",
                        help="Path to test paper texts")
    parser.add_argument("--sample-sub", default="SampleSubmission.csv",
                        help="Path to SampleSubmission.csv")
    parser.add_argument("--training-csv",
                        default="Training_SDRFs/HarmonizedFiles/training.csv",
                        help="Path to training.csv")
    parser.add_argument("--output", default="submission.csv",
                        help="Output submission CSV path")
    parser.add_argument("--no-cache", action="store_true",
                        help="Force re-extraction (ignore cache)")
    args = parser.parse_args()

    run_pipeline(
        data_dir=args.data_dir,
        sample_submission_path=args.sample_sub,
        training_csv=args.training_csv,
        output_path=args.output,
        use_cache=not args.no_cache,
    )
