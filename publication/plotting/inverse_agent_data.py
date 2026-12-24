"""Shared inverse-agent evidence loading, independent of any figure renderer.

Frozen full282 dual-channel SG(7,3) and single-channel SG(14,3) comparisons
are kept distinct; importing never loads results or changes plot styles.
"""

from pathlib import Path
import hashlib
import json

from scripts.evaluation.evaluate_codex_sdbs_inverse import (
    first_smiles, score_cohort, exact_discordance_pvalue,
)
from scripts.evaluation.structure_identity import IDENTITY_POLICY, IDENTITY_DESCRIPTION, identity_scores

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUTPUT_DIR = ROOT / "publication/generated"
AGENT_FIXED_ROOT = RESULTS / "vib2mol_legacy_sdbs/pseudo590_999_both_b10_t35_k5_v1"
AGENT_PIPELINE = AGENT_FIXED_ROOT / "harmony/per_record.jsonl"
AGENT_POOL = AGENT_FIXED_ROOT / "candidates_merged/candidates.jsonl"
AGENT_RUN = RESULTS / "codex_sdbs_inverse_en_full282_pseudo590_999_sg7_v1"
AGENT_COHORTS = (
    (
        "main264",
        "harmony_agent_sdbs_inverse264_en_v1",
        "codex_sdbs_inverse_en_full264_no_mcp_v1_w4",
    ),
    (
        "supplement18",
        "harmony_agent_sdbs_inverse18_supplement_en_v1",
        "codex_sdbs_inverse18_no_mcp_v4",
    ),
)
AGENT_METHOD_KEYS = ("pure", "fixed", "agent")
AGENT_AUDIT = OUTPUT_DIR / "inverse_agent_comparison.json"
AGENT_RECORDS = OUTPUT_DIR / "inverse_agent_comparison_per_record.csv"
SINGLE_MODALITY_RUNS = {
    "ir": ("codex_sdbs_ir_formula282_en_no_mcp_v1", "codex_sdbs_ir_formula282_en_mcp_v1"),
    "raman": ("codex_sdbs_raman_formula282_en_no_mcp_v1", "codex_sdbs_raman_formula282_en_mcp_v2"),
}
NIST_BENCHMARK = RESULTS / "harmony_agent_nist_inverse1215_inferred_en_v1"
NIST_AGENT_RUN = RESULTS / "codex_nist_inverse_en_full1215_inferred_mcp_v1"
NIST_PURE_RUN = RESULTS / "codex_nist_inverse_en_full1215_inferred_no_mcp_v1"
NIST_FIXED_ROOT = RESULTS / "vib2mol_legacy_nist/pseudo805_b10_t35_k5_v1/ensemble/candidates_merged"
NIST_FIXED = NIST_FIXED_ROOT / "harmony_inferred_sg14_v1"


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_agent_comparison():
    pipeline_rows = [json.loads(line) for line in AGENT_PIPELINE.read_text().splitlines()]
    candidate_rows = [json.loads(line) for line in AGENT_POOL.read_text().splitlines()]
    pipeline = {str(row["filename"]): row for row in pipeline_rows}
    candidates = {str(row["filename"]): row for row in candidate_rows}
    if (
        len(pipeline_rows) != 282
        or len(candidate_rows) != 282
        or len(pipeline) != 282
        or len(candidates) != 282
        or set(pipeline) != set(candidates)
    ):
        raise ValueError("Agent evaluation requires the full, unique 282-record fixed cohort")
    selection = read_json(AGENT_RUN / "selection.json")
    status = read_json(AGENT_RUN / "status.json")
    task_ids = {task["task_id"] for task in selection["tasks"]}
    if (
        len(selection["tasks"]) != 282
        or len(task_ids) != 282
        or set(status) != task_ids
        or any(row["status"] != "completed" for row in status.values())
    ):
        raise ValueError("The merged MCP run must contain 282 unique completed tasks")
    protocol = selection["backend_protocol"]
    fixed_manifest = read_json(AGENT_PIPELINE.parent / "manifest.json")
    fixed_summary = read_json(AGENT_PIPELINE.parent / "summary.json")
    pool_manifest = read_json(AGENT_POOL.parent / "manifest.json")
    if (
        fixed_manifest["candidate_file_sha256"] != sha256(AGENT_POOL)
        or fixed_manifest["harmonet_sha256"] != protocol["files"]["forward:harmonet"]["sha256"]
        or fixed_summary["ranking_decision_complete_fraction"] != 1.0
        or fixed_summary["score_failures"]
    ):
        raise ValueError("Fixed workflow scores are incomplete or use mismatched HARMONY inputs")
    if (protocol["sg_window"], protocol["sg_order"]) != (7, 3) or fixed_manifest[
        "score"
    ] != "mean measured-modality cosine, HARMONY SG(7,3)":
        raise ValueError("Agent and fixed-workflow forward smoothing must both be SG(7,3)")
    pool_sources = pool_manifest["source_pools"]
    if (
        not pool_manifest["full_cohort"]
        or pool_manifest["records"] != 282
        or len(pool_sources) != 2
        or [source["generator_sha256"] for source in pool_sources]
        != [protocol["files"][f"generator:{name}"]["sha256"] for name in ("best", "final")]
    ):
        raise ValueError("Agent and fixed workflow must use the same epoch590/999 generators")
    source_paths = [
        AGENT_PIPELINE,
        AGENT_POOL,
        AGENT_PIPELINE.parent / "manifest.json",
        AGENT_POOL.parent / "manifest.json",
        AGENT_RUN / "selection.json",
        AGENT_RUN / "status.json",
    ]
    records = []
    for cohort, benchmark, pure_run in AGENT_COHORTS:
        agent = score_cohort(
            cohort, RESULTS / benchmark, AGENT_RUN, pipeline, candidates, allow_superset=True
        )
        pure = score_cohort(cohort, RESULTS / benchmark, RESULTS / pure_run, pipeline, candidates)
        source_paths.extend(
            [
                RESULTS / benchmark / "evaluator_only/answers.json",
                RESULTS / pure_run / "selection.json",
                RESULTS / pure_run / "status.json",
            ]
        )
        if len(agent) != len(pure):
            raise ValueError("Agent and no-MCP cohorts differ")
        for a, p in zip(agent, pure):
            if (a["task_id"], a["source_index"], a["target_inchikey"]) != (
                p["task_id"],
                p["source_index"],
                p["target_inchikey"],
            ):
                raise ValueError("Agent/no-MCP record alignment differs")
            source_paths.extend(
                [
                    AGENT_RUN / a["task_id"] / "response.txt",
                    RESULTS / pure_run / p["task_id"] / "response.txt",
                ]
            )
            records.append(
                {
                    "cohort": cohort,
                    "task_id": a["task_id"],
                    "filename": a["filename"],
                    "source_index": a["source_index"],
                    "target_inchikey": a["target_inchikey"],
                    "agent": a["codex_reference_correct"],
                    "pure": p["codex_reference_correct"],
                    "fixed": a["pipeline_reference_correct"],
                    "fixed_pool_hit": a["pipeline_reference_candidate_hit"],
                    "agent_strict": a["codex_full_correct"],
                    "pure_strict": p["codex_full_correct"],
                    "fixed_strict": a["pipeline_full_correct"],
                    "agent_smiles": a["codex_first_smiles"],
                    "pure_smiles": p["codex_first_smiles"],
                }
            )
    if (
        len(records) != 282
        or len({row["source_index"] for row in records}) != 282
        or {str(row["filename"]) for row in records} != set(pipeline)
    ):
        raise ValueError("Merged agent cohort is not exactly the full SDBS test set")
    summary = {
        "records": 282,
        "identity_policy": IDENTITY_POLICY,
        "identity_description": IDENTITY_DESCRIPTION,
        "correct": {key: sum(row[key] for row in records) for key in AGENT_METHOD_KEYS},
        "strict_correct": {
            key: sum(row[key + "_strict"] for row in records) for key in AGENT_METHOD_KEYS
        },
        "paired": {},
        "agent_correct_outside_fixed_pool": sum(
            row["agent"] and not row["fixed_pool_hit"] for row in records
        ),
        "agent_run": str(AGENT_RUN.relative_to(ROOT)),
        "agent_model": selection["model"],
        "reasoning_effort": selection["reasoning_effort"],
        "guidance_version": selection["guidance_version"],
        "sg_window": protocol["sg_window"],
        "sg_order": protocol["sg_order"],
        "generator_sources": pool_sources,
        "source_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        "caveats": [
            "The new MCP run covers main264 and supplement18 together; Codex alone retains its frozen historical answers.",
            "Agent and fixed workflow use the same pseudo epoch590/999 generators and SG(7,3), but search budgets and some metadata treatments differ.",
            "Reported matching aggregates remain separate from these uniformly reference-aware E/Z outcomes.",
            "This dual-channel comparison retains its frozen pseudo-pretrained epoch590/999 candidate pool and SG(7,3) protocol.",
        ],
    }
    for key in ("pure", "fixed"):
        recovered = sum(row["agent"] and not row[key] for row in records)
        lost = sum(row[key] and not row["agent"] for row in records)
        summary["paired"][key] = {
            "recovered": recovered,
            "lost": lost,
            "exact_paired_pvalue": exact_discordance_pvalue(recovered, lost),
        }
    return records, summary


def validate_single_modality_protocol(modality, pure_selection, agent_selection,
                                      pool_manifest, fixed_manifest, fixed_summary, pool_path):
    """Require the same frozen questions and scientific models within each modality."""
    def tasks(selection):
        rows = selection["tasks"]
        if len(rows) != 282 or len({row["task_id"] for row in rows}) != 282:
            raise ValueError("Single-modality comparison needs 282 unique tasks")
        if any(row["modalities"] != [modality] for row in rows):
            raise ValueError("Question modalities differ from the requested comparison")
        return {row["task_id"]: (row["formula"], row["question_sha256"], row["input_sha256"])
                for row in rows}

    if tasks(pure_selection) != tasks(agent_selection):
        raise ValueError("Codex alone and MCP must receive identical frozen questions and spectra")
    if any(pure_selection[field] != agent_selection[field]
           for field in ("model", "reasoning_effort")):
        raise ValueError("Codex alone and MCP use different LLM configurations")
    protocol = agent_selection["backend_protocol"]
    if (protocol["sg_window"], protocol["sg_order"]) != (14, 3):
        raise ValueError("Single-modality agent results require SG(14,3)")
    if (fixed_manifest["input_modality"] != modality
            or pool_manifest["input_modality"] != modality
            or fixed_manifest["score"] != f"{modality} measured-modality cosine, HARMONY SG(14,3)"
            or fixed_manifest["candidate_file_sha256"] != sha256(pool_path)
            or fixed_manifest["harmonet_sha256"] != protocol["files"]["forward:harmonet"]["sha256"]
            or fixed_summary["ranking_decision_complete_fraction"] != 1.0
            or fixed_summary["score_failures"]):
        raise ValueError("Fixed/agent forward protocol or candidate coverage differs")
    sources = pool_manifest["source_pools"]
    if (not pool_manifest["full_cohort"] or pool_manifest["records"] != 282
            or len(sources) != 2
            or [row["generator_sha256"] for row in sources]
            != [protocol["files"][f"generator:{name}"]["sha256"] for name in ("best", "final")]):
        raise ValueError("Fixed/agent generator checkpoints differ")


def load_single_modality_comparison(modality):
    pure_name, agent_name = SINGLE_MODALITY_RUNS[modality]
    benchmark = RESULTS / f"harmony_agent_sdbs_{modality}_formula282_en_v1"
    root = RESULTS / f"vib2mol_legacy_sdbs/pseudo590_999_{modality}_only_sg14_v1/ensemble"
    pool_path, pipeline_path = root / "candidates/candidates.jsonl", root / "harmony/per_record.jsonl"
    pool_rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    pipeline_rows = [json.loads(line) for line in pipeline_path.read_text().splitlines()]
    candidates = {str(row["filename"]): row for row in pool_rows}
    pipeline = {str(row["filename"]): row for row in pipeline_rows}
    if (len(pool_rows) != 282 or len(pipeline_rows) != 282 or len(candidates) != 282
            or set(pipeline) != set(candidates)):
        raise ValueError("Single-modality fixed cohort is incomplete or duplicated")
    pure_dir, agent_dir = RESULTS / pure_name, RESULTS / agent_name
    pure_selection = read_json(pure_dir / "selection.json")
    selection = read_json(agent_dir / "selection.json")
    pool_manifest = read_json(pool_path.parent / "manifest.json")
    validate_single_modality_protocol(
        modality, pure_selection, selection, pool_manifest,
        read_json(pipeline_path.parent / "manifest.json"),
        read_json(pipeline_path.parent / "summary.json"), pool_path)
    pure = score_cohort(modality, benchmark, pure_dir, pipeline, candidates)
    agent = score_cohort(modality, benchmark, agent_dir, pipeline, candidates)
    records = []
    for a, p in zip(agent, pure):
        if (a["task_id"], a["source_index"], a["target_inchikey"]) != (
                p["task_id"], p["source_index"], p["target_inchikey"]):
            raise ValueError("Single-modality agent and no-MCP record alignment differs")
        records.append(dict(
            task_id=a["task_id"], filename=str(a["filename"]), source_index=a["source_index"],
            target_inchikey=a["target_inchikey"], agent=a["codex_reference_correct"],
            pure=p["codex_reference_correct"], fixed=a["pipeline_reference_correct"],
            agent_strict=a["codex_full_correct"], pure_strict=p["codex_full_correct"],
            fixed_strict=a["pipeline_full_correct"], agent_smiles=a["codex_first_smiles"],
            pure_smiles=p["codex_first_smiles"], fixed_smiles=a["pipeline_selected_smiles"]))
    if len(records) != 282 or len({row["source_index"] for row in records}) != 282:
        raise ValueError("Single-modality comparison is not the full SDBS test set")
    paths = [pool_path, pipeline_path, pool_path.parent / "manifest.json",
             pipeline_path.parent / "manifest.json", pipeline_path.parent / "summary.json",
             benchmark / "evaluator_only/answers.json"]
    for run in (pure_dir, agent_dir):
        paths.extend([run / "selection.json", run / "status.json"])
        paths.extend(run / row["task_id"] / "response.txt" for row in records)
    return records, dict(
        records=282, identity_policy=IDENTITY_POLICY,
        correct={key: sum(row[key] for row in records) for key in AGENT_METHOD_KEYS},
        strict_correct={key: sum(row[key + "_strict"] for row in records) for key in AGENT_METHOD_KEYS},
        sg_window=14, sg_order=3, agent_run=str(agent_dir.relative_to(ROOT)),
        pure_run=str(pure_dir.relative_to(ROOT)), agent_model=selection["model"],
        reasoning_effort=selection["reasoning_effort"], generator_sources=pool_manifest["source_pools"],
        source_hashes={str(path.relative_to(ROOT)): sha256(path) for path in paths})


def load_modality_comparisons(both_records, both_summary):
    """Keep historical dual-channel SG(7,3) separate from single-channel SG(14,3)."""
    comparisons, records = [], []
    targets = {(row["source_index"], row["filename"], row["target_inchikey"]) for row in both_records}
    for modality, label in (("raman", "Raman"), ("ir", "IR"), ("both", "IR + Raman")):
        rows, summary = ((both_records, both_summary) if modality == "both"
                         else load_single_modality_comparison(modality))
        if {(row["source_index"], row["filename"], row["target_inchikey"]) for row in rows} != targets:
            raise ValueError("Modalities do not cover identical SDBS reference records")
        comparisons.append(dict(summary, dataset="sdbs", modality=modality,
                                label="SDBS\n" + label, formula_provided=True))
        records.extend(dict(row, dataset="sdbs", modality=modality) for row in rows)
    return comparisons, records


def load_nist_agent_comparison():
    """Compare all 1,215 NIST records, counting missing fixed outputs as failures."""
    answers_path = NIST_BENCHMARK / "evaluator_only/answers.json"
    answers = read_json(answers_path)
    answer_by_task = {row["tasks"][0]: row for row in answers}
    if (len(answers) != 1215 or len(answer_by_task) != 1215
            or len({row["source_index"] for row in answers}) != 1215
            or any(len(row["tasks"]) != 1 for row in answers)):
        raise ValueError("NIST benchmark requires 1,215 unique one-question records")

    runs = {"pure": NIST_PURE_RUN, "agent": NIST_AGENT_RUN}
    selections = {key: read_json(path / "selection.json") for key, path in runs.items()}
    tasks = {}
    paths = [answers_path]
    for key, path in runs.items():
        selection = selections[key]
        task_rows = selection["tasks"]
        tasks[key] = {row["task_id"]: row for row in task_rows}
        status = read_json(path / "status.json")
        if (len(task_rows) != 1215 or set(tasks[key]) != set(answer_by_task)
                or set(status) != set(answer_by_task)
                or any(row["status"] != "completed" for row in status.values())
                or any(row["modalities"] != ["ir"] for row in task_rows)):
            raise ValueError("NIST agent comparison requires all 1,215 completed IR tasks")
        paths.extend([path / "selection.json", path / "status.json"])
    for task_id in answer_by_task:
        for field in ("formula", "question_sha256", "input_sha256"):
            if tasks["pure"][task_id][field] != tasks["agent"][task_id][field]:
                raise ValueError("NIST Codex and MCP question inputs differ")
    if any(selections["pure"][key] != selections["agent"][key]
           for key in ("model", "reasoning_effort", "metadata_annotation")):
        raise ValueError("NIST LLM settings or supplied metadata differ")

    protocol = selections["agent"]["backend_protocol"]
    manifest = read_json(NIST_FIXED / "manifest.json")
    fixed_summary = read_json(NIST_FIXED / "summary.json")
    pool_path = NIST_FIXED_ROOT / "candidates.jsonl"
    pool_manifest = read_json(NIST_FIXED_ROOT / "manifest.json")
    annotation = selections["agent"]["metadata_annotation"]
    if (manifest["candidate_file_sha256"] != sha256(pool_path)
            or manifest["inferred_metadata"]["sidecar_sha256"] != annotation["sidecar_sha256"]
            or sha256(Path(annotation["sidecar"])) != annotation["sidecar_sha256"]
            or manifest["harmonet_sha256"] != protocol["files"]["forward:harmonet"]["sha256"]
            or (protocol["sg_window"], protocol["sg_order"]) != (14, 3)
            or manifest["score"] != "mean measured-modality cosine, HARMONY SG(14,3)"
            or fixed_summary["ranking_decision_complete_fraction"] != 1
            or fixed_summary["score_failures"]):
        raise ValueError("NIST fixed/agent forward protocol or metadata differ")
    sources = pool_manifest["source_pools"]
    if (not pool_manifest["full_cohort"] or len(sources) != 2
            or [row["generator_sha256"] for row in sources]
            != [protocol["files"][f"generator:{name}"]["sha256"] for name in ("best", "final")]):
        raise ValueError("NIST fixed/agent generators differ")

    pool_rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    pool = {str(row["filename"]): row for row in pool_rows}
    detail_path = NIST_FIXED / "per_record.jsonl"
    details = [json.loads(line) for line in detail_path.read_text().splitlines()]
    fixed = {str(row["filename"]): row for row in details}
    expected = {str(row["filename"]) for row in answers if row["component_count"] == 1}
    if (len(expected) != 1198 or len(details) != 1198
            or set(fixed) != expected or len(pool) != len(pool_rows)
            or len(pool_rows) != 1215
            or set(pool) != {str(row["filename"]) for row in answers}):
        raise ValueError("NIST fixed predictions must cover exactly the 1,198 non-mixtures")
    paths.extend([pool_path, NIST_FIXED_ROOT / "manifest.json", detail_path,
                  NIST_FIXED / "manifest.json", NIST_FIXED / "summary.json",
                  Path(annotation["sidecar"])])

    records, full_records = [], []
    for answer in answers:
        task_id = answer["tasks"][0]
        row = dict(task_id=task_id, filename=str(answer["filename"]),
                   source_index=answer["source_index"], target_inchikey=answer["inchikey"])
        for key, path in runs.items():
            response = path / task_id / "response.txt"
            prediction, _ = first_smiles(response.read_text())
            strict, aware, _ = identity_scores(prediction, answer["smiles"])
            row.update({key: aware, key + "_strict": strict, key + "_smiles": prediction})
            paths.append(response)
        full_records.append(dict(row))
        if answer["component_count"] != 1:
            row.update(fixed=False, fixed_strict=False, fixed_smiles=None,
                       fixed_output_status="not_produced_multicomponent")
            records.append(row)
            continue
        candidate = pool[row["filename"]]
        detail = fixed[row["filename"]]
        if (candidate["source_index"] != answer["source_index"]
                or candidate["target_inchikey"] != answer["inchikey"]
                or candidate["formula"] != answer["formula"]):
            raise ValueError("NIST fixed/agent target alignment differs")
        rank = detail["selected_original_rank"]
        prediction = candidate["predictions"][rank - 1] if rank is not None else None
        strict, aware, _ = identity_scores(prediction, answer["smiles"])
        if strict != detail["harmony_correct"]:
            raise ValueError("NIST fixed strict identity audit differs")
        row.update(fixed=aware, fixed_strict=strict, fixed_smiles=prediction,
                   fixed_output_status="scored")
        records.append(row)

    summary = dict(
        dataset="nist", modality="ir", label="NIST\nIR", formula_provided=True,
        records=1215, identity_policy=IDENTITY_POLICY,
        fixed_missing_outputs=17,
        missing_output_policy="No fixed-workflow prediction: count as incorrect; retain in denominator",
        correct={key: sum(row[key] for row in records) for key in AGENT_METHOD_KEYS},
        strict_correct={key: sum(row[key + "_strict"] for row in records) for key in AGENT_METHOD_KEYS},
        full_benchmark={"records": 1215, "excluded_from_three_way_comparison": 0,
                        "correct": {key: sum(row[key] for row in full_records) for key in runs},
                        "strict_correct": {key: sum(row[key + "_strict"] for row in full_records) for key in runs}},
        paired={"recovered": sum(row["agent"] and not row["fixed"] for row in records),
                "lost": sum(row["fixed"] and not row["agent"] for row in records)},
        sg_window=14, sg_order=3, agent_run=str(NIST_AGENT_RUN.relative_to(ROOT)),
        pure_run=str(NIST_PURE_RUN.relative_to(ROOT)), agent_model=selections["agent"]["model"],
        reasoning_effort=selections["agent"]["reasoning_effort"],
        metadata_annotation=annotation, generator_sources=sources,
        source_hashes={str(path.relative_to(ROOT)): sha256(path) for path in paths},
    )
    return records, summary
