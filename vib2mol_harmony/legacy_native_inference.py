"""Observe Vib2Mol-v1 CLI outputs without reimplementing decoding or ranking."""

from pathlib import Path

import torch


_MISSING = object()


def restore_method(model, name, previous_override):
    """Avoid introducing bound-method reference cycles while removing hooks."""
    if previous_override is _MISSING:
        delattr(model, name)
    else:
        setattr(model, name, previous_override)


def native_generation(module, model, dataset, device, beam_size, *,
                      temperature=3.5, batch_size=128, split="test", limit=None,
                      spectral_types=None, ir_only=False, raman_only=False):
    """Call native greedy -> beam -> formula filtering, preserving CLI defaults."""
    spectral_types = spectral_types or (["ir"] if dataset == "nist" else ["ir", "raman"])
    original_iterator = module.iter_lmdb_records
    original_open = module.lmdb.open
    original_loader = module.torch.utils.data.DataLoader
    original_beam = model.beam_infer_lm
    beam_override = vars(model).get("beam_infer_lm", _MISSING)

    def selected_records(transaction):
        import itertools
        return itertools.islice(original_iterator(transaction), limit)

    def selected_split(path, *args, **kwargs):
        path = Path(path)
        if split != "test" and path.name == f"{dataset}_test.lmdb":
            path = path.with_name(f"{dataset}_{split}.lmdb")
        return original_open(str(path), *args, **kwargs)

    def selected_loader(data, *args, **kwargs):
        if isinstance(data, module.TestDataset):
            kwargs["batch_size"] = batch_size
        return original_loader(data, *args, **kwargs)

    def selected_temperature(data, **kwargs):
        kwargs["temperature"] = temperature
        return original_beam(data, **kwargs)

    try:
        if limit is not None:
            module.iter_lmdb_records = selected_records
        if split != "test":
            module.lmdb.open = selected_split
        if batch_size != 128:
            module.torch.utils.data.DataLoader = selected_loader
        if temperature != 3.5:
            model.beam_infer_lm = selected_temperature
        return module.molecular_generation(
            model=model, ds=dataset, spectral_types=spectral_types,
            device=device, beam_size=beam_size, use_formula=True,
            ir_only=ir_only, raman_only=raman_only,
        )
    finally:
        module.iter_lmdb_records = original_iterator
        module.lmdb.open = original_open
        module.torch.utils.data.DataLoader = original_loader
        if temperature != 3.5:
            restore_method(model, "beam_infer_lm", beam_override)


def native_matching(module, model, selected, frame, device, topk, *,
                    spectral_types, ir_only=False, raman_only=False):
    """Call native rerank; capture its exact padded torch.topk output and logits.

    Padding, batch size (topk * 32), precision, device, and tie handling remain
    native. Hooks only observe returns. No second model forward is performed.
    """
    original_matching = model.matching
    matching_override = vars(model).get("matching", _MISSING)
    original_evaluate = module.evaluate_topk
    logits = []
    ranked = []

    def observe_matching(*args, **kwargs):
        output = original_matching(*args, **kwargs)
        logits.append(output.detach())
        return output

    def observe_evaluation(predictions, targets, topk_values, *args, **kwargs):
        if kwargs.get("label") == "Re-ranking Metrics":
            ranked.extend([list(row) for row in predictions])
        return original_evaluate(predictions, targets, topk_values, *args, **kwargs)

    try:
        model.matching = observe_matching
        module.evaluate_topk = observe_evaluation
        metrics = module.rerank(
            model=model, all_pred_smiles=selected, test_df=frame, topk=topk,
            spectral_types=spectral_types, device=device, use_formula=True,
            ir_only=ir_only, raman_only=raman_only,
        )
    finally:
        restore_method(model, "matching", matching_override)
        module.evaluate_topk = original_evaluate
    if len(ranked) != len(selected) or not logits:
        raise ValueError("Native CLI did not emit the expected per-record ranking")
    probabilities = torch.softmax(torch.cat(logits), dim=1)[:, 1].reshape(-1, topk)
    if probabilities.shape[0] != len(selected) or not torch.isfinite(probabilities).all():
        raise ValueError("Native matching score count differs from the candidate cohort")
    probabilities = probabilities.cpu().tolist()
    rankings = []
    for pool, order, scores in zip(selected, ranked, probabilities):
        slots = list(dict.fromkeys(module.canonicalize_smiles(s) for s in pool))[:topk]
        expected = set(slots)
        real_order = [s for s in order if s != "*"]
        if len(real_order) != len(slots) or set(real_order) != expected:
            raise ValueError("Native ranking changed the real candidate pool")
        score_by_smiles = dict(zip(slots, scores))
        rankings.append([(s, score_by_smiles[s]) for s in real_order])
    return metrics, rankings
