"""Shared HarmoSpec metadata-v2 conditioning for Stage-B models."""

import torch
from torch import nn


# These orders are the frozen tensor contract emitted by MetadataCollater.
CATEGORICAL_FIELDS = (
    "metadata_source", "sample_phase", "preparation", "matrix_high",
    "matrix_low", "measurement_mode", "instrument_architecture",
    "coupled_technique", "apodization_type", "signal_origin", "collection",
    "concentration_unit",
)
CONTINUOUS_FIELDS = (
    "matrix_boundary_cm1", "resolution_cm1",
    "sampling_interval_high_cm1", "sampling_interval_low_cm1",
    "sampling_boundary_cm1", "laser_wavelength_nm", "concentration_value",
    "temperature_k", "pressure_mmhg", "flow_rate_l_min",
)

PHASE = ("sample_phase",)
PHASE_PREPARATION = PHASE + ("preparation",)
MAIN_METADATA = PHASE_PREPARATION + (
    "matrix_high", "matrix_low", "matrix_boundary_cm1")


class ScientificMetadataEncoder(nn.Module):
    """Encode canonical values and their observed/inferred/missing status."""

    def __init__(self, fields, d_model):
        super().__init__()
        self.fields = tuple(fields)
        self.categorical = nn.ModuleDict()
        self.continuous = nn.ModuleDict()
        for name in self.fields:
            if name in CATEGORICAL_FIELDS:
                self.categorical[name] = nn.Embedding(
                    64, d_model, padding_idx=0)
            elif name in CONTINUOUS_FIELDS:
                self.continuous[name] = nn.Linear(1, d_model)
            else:
                raise ValueError(f"Unsupported metadata field: {name}")
        self.status = nn.Embedding(3, d_model)
        self.output_norm = nn.LayerNorm(d_model)
        nn.init.zeros_(self.status.weight)

    def forward(self, data, reference):
        batch_size = data["modality"].reshape(-1).shape[0]
        if not self.fields:
            return reference.new_zeros(batch_size, reference.shape[-1])

        required = (
            "metadata_categorical", "metadata_continuous",
            "metadata_available_mask", "metadata_inferred_mask")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"Metadata-v2 batch is missing {missing}")

        categorical = data["metadata_categorical"].long()
        continuous = data["metadata_continuous"].to(reference.dtype)
        available = data["metadata_available_mask"].bool()
        inferred = data["metadata_inferred_mask"].bool()
        value = reference.new_zeros(batch_size, reference.shape[-1])

        for name in self.fields:
            if name in self.categorical:
                field_index = CATEGORICAL_FIELDS.index(name)
                encoded = self.categorical[name](categorical[:, field_index])
            else:
                continuous_index = CONTINUOUS_FIELDS.index(name)
                field_index = len(CATEGORICAL_FIELDS) + continuous_index
                encoded = self.continuous[name](
                    continuous[:, continuous_index].unsqueeze(-1))
            status = torch.where(
                inferred[:, field_index], 2,
                torch.where(available[:, field_index], 1, 0))
            value = value + encoded + self.status(status)

        return self.output_norm(value / len(self.fields) ** 0.5)
