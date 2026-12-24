"""HarmoSpec metadata-v2/v3 collation and train-only numerical encoding."""

import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data


# Stable model-facing tensor order.  HarmoSpec-v3 stores only meaningful
# semantic fields in each LMDB record, while this superset preserves v2
# checkpoint compatibility by filling absent fields with the unknown slot.
MODEL_CATEGORICAL_FIELDS = (
    "metadata_source", "sample_phase", "preparation", "matrix_high",
    "matrix_low", "measurement_mode", "instrument_architecture",
    "coupled_technique", "apodization_type", "signal_origin", "collection",
    "concentration_unit",
)
MODEL_CONTINUOUS_FIELDS = (
    "matrix_boundary_cm1", "resolution_cm1",
    "sampling_interval_high_cm1", "sampling_interval_low_cm1",
    "sampling_boundary_cm1", "laser_wavelength_nm", "concentration_value",
    "temperature_k", "pressure_mmhg", "flow_rate_l_min",
)


class MetadataCollater:
    """Collate PyG samples and attach the frozen metadata tensors."""

    def __init__(self, dataset_dir):
        dataset_dir = Path(dataset_dir)
        self.schema = json.loads(
            (dataset_dir / "metadata_schema.json").read_text())
        self.vocab = json.loads(
            (dataset_dir / "metadata_vocab.json").read_text())
        self.stats = json.loads(
            (dataset_dir / "metadata_train_stats.json").read_text())
        if self.schema.get("version") not in {
                "harmospec-metadata-v2", "harmospec-metadata-v3"}:
            raise ValueError(
                f"Unsupported metadata schema: {self.schema.get('version')}")
        self.schema_categorical_fields = self.schema["categorical_fields"]
        self.schema_continuous_fields = self.schema["continuous_fields"]
        self.categorical_fields = list(MODEL_CATEGORICAL_FIELDS)
        self.continuous_fields = list(MODEL_CONTINUOUS_FIELDS)
        self.processing_flags = self.schema.get("processing_flags", [])

    @staticmethod
    def _payload(sample):
        payload = getattr(sample, "metadata_record", None)
        if not isinstance(payload, dict):
            raise KeyError("HarmoSpec sample has no metadata_record")
        return payload

    def __call__(self, samples):
        payloads = [self._payload(sample) for sample in samples]
        # Metadata is encoded below from semantic payloads.  Letting PyG
        # recursively collate the raw dictionaries fails when optional fields
        # differ across sources (for example, NIST versus SDBS), and can
        # attempt to tensorize mixtures of floats and None.
        graph_samples = [
            Data(**{
                key: sample[key] for key in sample.keys()
                if key != "metadata_record"
            })
            for sample in samples
        ]
        batch = Batch.from_data_list(graph_samples)

        categorical = []
        for payload in payloads:
            categorical.append([
                self.vocab.get(field, {"unknown": 0}).get(
                    str(payload.get(field, "unknown") or "unknown").lower(), 0)
                for field in self.categorical_fields
            ])
        batch.metadata_categorical = torch.tensor(
            categorical, dtype=torch.long)

        continuous, continuous_mask = [], []
        for payload in payloads:
            values, masks = [], []
            for field in self.continuous_fields:
                try:
                    value = float(payload.get(field, np.nan))
                except (TypeError, ValueError):
                    value = np.nan
                available = bool(np.isfinite(value))
                stat = self.stats.get(field, {"mean": 0.0, "std": 1.0})
                normalized = ((value - stat["mean"]) / stat["std"]
                              if available else 0.0)
                values.append(normalized)
                masks.append(available)
            continuous.append(values)
            continuous_mask.append(masks)
        batch.metadata_continuous = torch.tensor(
            continuous, dtype=torch.float32)
        batch.metadata_continuous_mask = torch.tensor(
            continuous_mask, dtype=torch.bool)

        flags = []
        available_rows, inferred_rows = [], []
        semantic_fields = self.categorical_fields + self.continuous_fields
        for payload in payloads:
            processing = payload.get("processing_flags") or {}
            availability = (payload.get("metadata_available")
                            or payload.get("metadata_availability") or {})
            inferred = payload.get("metadata_inferred") or {}
            flags.append([
                float(bool(processing.get(name, False)))
                for name in self.processing_flags])
            available_rows.append([
                bool(availability.get(field, (
                    payload.get(field) not in (None, "", "unknown"))))
                for field in semantic_fields])
            inferred_rows.append([
                bool(inferred.get(field, False)) for field in semantic_fields])
        batch.metadata_processing_flags = torch.tensor(
            flags, dtype=torch.float32)
        batch.metadata_processing_available = torch.tensor([
            bool((payload.get("metadata_available")
                  or payload.get("metadata_availability") or {}).get(
                "processing_flags", False)) for payload in payloads
        ], dtype=torch.bool)
        batch.metadata_processing_inferred = torch.tensor([
            bool((payload.get("metadata_inferred") or {}).get(
                "processing_flags", False)) for payload in payloads
        ], dtype=torch.bool)
        batch.metadata_available_mask = torch.tensor(
            available_rows, dtype=torch.bool)
        batch.metadata_inferred_mask = torch.tensor(
            inferred_rows, dtype=torch.bool)
        return batch


def metadata_collater_for_lmdb(lmdb_path):
    """Return a metadata collater when the dataset carries its contract."""
    dataset_dir = Path(lmdb_path).parent
    required = (
        dataset_dir / "metadata_schema.json",
        dataset_dir / "metadata_vocab.json",
        dataset_dir / "metadata_train_stats.json",
    )
    return MetadataCollater(dataset_dir) if all(path.exists() for path in required) else None
