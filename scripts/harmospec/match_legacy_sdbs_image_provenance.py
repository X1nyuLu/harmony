#!/usr/bin/env python3
"""Recover legacy SDBS metadata through the scraper's exact image URLs.

The old Vib2Mol LMDB stores only an SDBS number. The scraper's download
scripts record the specific NIDA/RM image selected for that number, while the
HarmoSpec source JSON records the condition and image hash for each image.
This audit joins those two provenance records without changing either dataset.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import re
import sys
from urllib.parse import parse_qs, urlsplit

import lmdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.harmospec.preprocess_raw import _canonical_metadata


MODALITIES = ("ir", "raman")
METADATA_FIELDS = (
    "sample_phase", "preparation", "matrix_high", "matrix_low",
    "matrix_boundary_cm1",
)
DOWNLOAD_LINE = re.compile(r'^urls\["([^"]+)"\]="([^"]+)"')


def read_lmdb(path):
    environment = lmdb.open(
        str(path), readonly=True, lock=False, subdir=False, readahead=False,
    )
    try:
        with environment.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            for index in range(length):
                yield pickle.loads(transaction.get(str(index).encode()))
    finally:
        environment.close()


def download_urls(path):
    mapping = {}
    for line in path.open():
        match = DOWNLOAD_LINE.match(line.strip())
        if match is None:
            continue
        identifier, url = match.groups()
        if identifier in mapping and mapping[identifier] != url:
            raise ValueError(f"Conflicting download URLs for SDBS {identifier}")
        mapping[identifier] = url
    return mapping


def image_code(url, required=True):
    values = parse_qs(urlsplit(url).query).get("FileName", [])
    if len(values) != 1:
        if required:
            raise ValueError(f"Expected one FileName in image URL: {url}")
        return None
    return values[0].upper()


def source_records(path, wanted):
    mapping = {}
    invalid_lines = 0
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid_lines += 1
                continue
            identifier = str(record.get("SDBSNo", ""))
            if identifier in wanted:
                mapping.setdefault(identifier, []).append(record)
    return mapping, invalid_lines


def image_match(records, modality, code):
    found = []
    for record in records:
        for key, entries in record.get("images", {}).items():
            if not key.lower().startswith(modality):
                continue
            for image in entries:
                if image_code(image["src"], required=False) == code:
                    found.append((key, image))
    deduplicated = {}
    for key, image in found:
        image_hash = image["img_hash"]
        if image_hash in deduplicated and deduplicated[image_hash][0] != key:
            raise ValueError(
                f"Conflicting source conditions for image {image_hash}"
            )
        deduplicated[image_hash] = (key, image)
    found = list(deduplicated.values())
    if len(found) != 1:
        raise ValueError(
            f"Expected one {modality} image for {code}; found {len(found)}"
        )
    return found[0]


def metadata_for_condition(modality, condition):
    parsed = _canonical_metadata("sdbs", modality, condition=condition)
    values = {}
    for field in METADATA_FIELDS:
        value = parsed[field]
        values[field] = None if isinstance(value, float) and not np.isfinite(value) else value
    semantic_fields = METADATA_FIELDS + ("laser_wavelength_nm",)
    values["metadata_available"] = {
        field: bool(parsed["metadata_availability"].get(field, False))
        for field in semantic_fields
    }
    values["metadata_inferred"] = {
        field: bool(parsed["metadata_inferred"].get(field, False))
        for field in semantic_fields
    }
    return values


def pearson(first, second):
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    if first.shape != (1024,) or second.shape != first.shape:
        raise ValueError("Legacy and scraper spectra must share the 1024-point grid")
    if np.std(first) == 0 or np.std(second) == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scraper-root", type=Path,
        default=Path("../sdbs-scraper"),
    )
    parser.add_argument(
        "--legacy-root", type=Path,
        default=Path("datasets/legacy-sdbs-vib2mol-v1"),
    )
    parser.add_argument(
        "--raw-json", type=Path,
        default=Path("datasets/expspec/raw_sources/sdbs/en-database-sdbs.jsonl"),
    )
    parser.add_argument(
        "--cosine-audit", type=Path,
        default=Path("results/vib2mol_legacy_sdbs/metadata_match_cos095_gap005"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/vib2mol_legacy_sdbs/image_provenance_v1"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output_dir}")
    old = {
        split: list(read_lmdb(args.legacy_root / f"sdbs_{split}.lmdb"))
        for split in ("train", "eval", "test")
    }
    wanted = {
        str(record["filename"])
        for records in old.values() for record in records
    }
    urls = {
        modality: download_urls(
            args.scraper_root / "raw" / f"{modality}_img" / "download_img.sh"
        )
        for modality in MODALITIES
    }
    sources, invalid_lines = source_records(args.raw_json, wanted)
    previous = {}
    if args.cosine_audit.is_dir():
        previous = {
            split: [json.loads(line) for line in
                    (args.cosine_audit / f"{split}.jsonl").read_text().splitlines()]
            for split in old
        }
    scraper_path = args.scraper_root / "output/en_sdbs_mix.lmdb"
    scraper = {
        str(record["filename"]): record
        for record in read_lmdb(scraper_path)
        if str(record["filename"]) in wanted
    }

    output = {}
    summary = {
        "method": "SDBS number -> scraper download URL FileName -> raw source image",
        "sources": {
            "download_scripts": str(args.scraper_root / "raw"),
            "raw_json": str(args.raw_json),
            "scraper_lmdb": str(scraper_path),
        },
        "invalid_raw_json_lines_skipped": invalid_lines,
        "warning": (
            "Image identity is recovered from scraper provenance; Pearson "
            "against its digitized spectrum is an independent consistency "
            "check, not a selection criterion. Inspect low-correlation rows."
        ),
        "splits": {},
    }
    for split, records in old.items():
        lines = []
        counts = Counter()
        correlations = {modality: [] for modality in MODALITIES}
        if previous and len(previous[split]) != len(records):
            raise ValueError(f"Previous cosine audit misaligned for {split}")
        for index, record in enumerate(records):
            identifier = str(record["filename"])
            if identifier not in sources or identifier not in scraper:
                raise ValueError(f"Missing raw/scraper record for SDBS {identifier}")
            row = {"split": split, "index": index, "filename": identifier}
            for modality in MODALITIES:
                url = urls[modality].get(identifier)
                if url is None:
                    raise ValueError(f"Missing {modality} download URL for {identifier}")
                code = image_code(url)
                key, image = image_match(sources[identifier], modality, code)
                condition = key.split("_", 1)[0].split(":", 1)[-1].strip()
                experimental_id = (
                    f"sdbs:{identifier}:{modality}:{image['img_hash']}"
                )
                correlation = pearson(record[modality], scraper[identifier][modality])
                if correlation is not None:
                    correlations[modality].append(correlation)
                    if correlation < 0.8:
                        counts[f"{modality}_pearson_below_0.8"] += 1
                values = {
                    "match_status": "image_provenance_unique",
                    "image_code": code,
                    "image_hash": image["img_hash"],
                    "experimental_id": experimental_id,
                    "source_condition": condition,
                    "selected_metadata": metadata_for_condition(modality, condition),
                    "old_vs_scraper_pearson": correlation,
                }
                if previous:
                    earlier = previous[split][index]
                    if earlier["index"] != index or earlier["filename"] != identifier:
                        raise ValueError(f"Previous cosine audit shifted at {split}:{index}")
                    prior = earlier[modality]
                    values["prior_cosine_status"] = prior["match_status"]
                    values["prior_cosine_agrees"] = (
                        prior["selected_experimental_id"] == experimental_id
                        if prior["selected_experimental_id"] is not None else None
                    )
                    if prior["match_status"] == "spectrum_inferred":
                        counts[f"{modality}_cosine_inferred_total"] += 1
                        if values["prior_cosine_agrees"]:
                            counts[f"{modality}_cosine_inferred_agrees"] += 1
                row[modality] = values
                counts[f"{modality}_image_provenance_unique"] += 1
            lines.append(json.dumps(row, allow_nan=False))
        output[split] = "\n".join(lines) + "\n"
        summary["splits"][split] = {
            "records": len(records),
            **counts,
            **{
                f"{modality}_pearson_median": float(np.median(correlations[modality]))
                for modality in MODALITIES
            },
        }
    args.output_dir.mkdir(parents=True)
    for split, contents in output.items():
        (args.output_dir / f"{split}.jsonl").write_text(contents)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
