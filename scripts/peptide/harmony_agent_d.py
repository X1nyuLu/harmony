"""Prepare composition-constrained HARMONY Raman predictions and score autonomous Codex sessions."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.peptide.agent_models import ROOT

SOURCE = ROOT / "results/peptide_autonomous_vib2mol_abcd_v1"
BENCH = ROOT / "results/peptide_autonomous_harmony_d_v1"
RUN = ROOT / "results/codex_peptide_autonomous_harmony_d_v1"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serving_protocol(selection):
    for item in selection["tasks"]:
        if digest(Path(item["prediction_bank"])) != item["prediction_sha256"]:
            raise ValueError(f"Prediction bank changed for {item['task_id']}")
    return {name: digest(Path(__file__).with_name(name + ".py"))
            for name in ("harmony_agent_server", "agent_server")}


async def smoke():
    import asyncio
    import sys
    import numpy as np
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from scripts.peptide.harmony_agent_server import TOOLS

    folder = BENCH / "length2"
    ident, info = next(iter(read(folder / "manifest.json").items()))
    bank = folder / (ident + ".npz")
    with np.load(bank, allow_pickle=False) as f:
        sequences = f["sequences"].tolist()
    server = StdioServerParameters(command=sys.executable, args=["-m", "scripts.peptide.harmony_agent_server"],
                                   cwd=ROOT, env=dict(PEPTIDE_HARMONY_BANK=str(bank),
                                   PEPTIDE_HARMONY_BANK_SHA256=info["prediction_sha256"],
                                   HARMONY_INPUT_DIR=str(SOURCE / "agent" / ident), OPENBLAS_NUM_THREADS="1"))
    async with asyncio.timeout(90), stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        if {t.name for t in (await client.list_tools()).tools} != set(TOOLS):
            raise RuntimeError("Unexpected peptide tools")
        reference = await client.call_tool("inspect_raman", {"residue": "G"})
        prediction = await client.call_tool("predict_raman", {"sequences": sequences, "low": 800, "high": 1000,
                                                               "raw_points": True})
        if reference.isError or prediction.isError:
            raise RuntimeError(f"Peptide MCP failed: {reference.content}, {prediction.content}")
        payload = prediction.structuredContent or json.loads(prediction.content[0].text)
        rows = payload["candidates"]
        if not all(len(r["predicted"]) == len(payload["observed"]) > 1 for r in rows):
            raise RuntimeError("Incomplete regional prediction")
        if sorted(rows, key=lambda r: (-r["cosine"], r["sequence"]))[0]["sequence"] != info["fixed_top1"]:
            raise RuntimeError("Served scores disagree with the fixed workflow")
    print("PASS: MCP discovery, measured reference, regional predictions and fixed Top-1 (no LLM call)")


def prepare_length(destination, records, items, labels, length, device):
    import numpy as np
    from harmony_mcp.codex_mapping_smoke import checked_csv
    from scripts.peptide.blind_peptide_codex import GRID, save, spectrum, test_prompt
    from scripts.peptide.enumerate_inverse_cv import CV, DATA, OUTPUT, prepare_library, score_fold
    from harmony_mcp.provenance import fingerprint

    pools = {}
    by_record = {}
    by_fold = defaultdict(list)
    for item in items:
        ident = item["task_id"]
        label = labels[ident]
        if label["length"] != length:
            continue
        row = records[item["fold"], label["experimental_id"]]
        prior = label["prior"]
        question = Path(item["question_path"])
        text = question.read_text()
        counts = ", ".join(f"{aa} × {n}" for aa, n in sorted(Counter(prior).items()))
        if (digest(question) != item["question_sha256"] or f"residue counts ({counts})" not in text
                or not text.startswith(test_prompt(row)[0]) or row["sequence"] != label["sequence"]
                or label["fold"] != item["fold"] or row["sample_phase"] != label["phase"]):
            raise ValueError(f"Fold, condition, composition or question mismatch: {ident}")
        for name, sha in item["csv_sha256"].items():
            checked_csv(question, name, sha)
        mask, observed = spectrum(row)
        public = np.loadtxt(question.parent / "raman.csv", delimiter=",", skiprows=1)
        np.testing.assert_allclose(public[:, 0], GRID[mask], atol=.00006, rtol=0)
        np.testing.assert_allclose(public[:, 1], observed[mask]/observed[mask].max(), atol=1e-7, rtol=0)
        key = ("D", prior)
        pools[key] = {"".join(s) for s in permutations(prior)}
        if len(pools[key]) != label["pool_size"] or row["sequence"] not in pools[key]:
            raise ValueError(f"Invalid composition pool: {ident}")
        by_record[row["experimental_id"]] = ident
        by_fold[item["fold"]].append(dict(row, pool_keys=[key]))

    pipeline = read(DATA / CV / "build.json")["stage_a"]
    seqs = sorted(set.union(*pools.values()))
    library, cache = prepare_library(seqs, OUTPUT / f"length{length}", pipeline, device)
    manifest = {}
    for fold, group in sorted(by_fold.items()):
        spectra = defaultdict(dict)

        def collect(row, seq, prediction):
            mask, _ = spectrum(row)
            spectra[row["experimental_id"]][seq] = prediction[mask]

        for result in score_fold(group, pools, library, cache, device, fold, on_prediction=collect):
            rid = result["experimental_id"]
            ident = by_record[rid]
            curves = spectra[rid]
            ordered = sorted(curves)
            if set(ordered) != pools["D", result["prior"]]:
                raise ValueError(f"Incomplete predictions: {ident}")
            row = records[fold, rid]
            mask, _ = spectrum(row)
            bank = destination / (ident + ".npz")
            np.savez_compressed(bank, sequences=ordered, wavenumber=GRID[mask],
                                predicted=np.stack([curves[s] for s in ordered]))
            # Kept in the host manifest only; the MCP sees neither reference sequence nor rank.
            manifest[ident] = dict(prediction_sha256=digest(bank), fixed_rank=result["rank"],
                                   fixed_top1=result["top1"], checkpoint=result["checkpoint"],
                                   checkpoint_sha256=fingerprint(result["checkpoint"])["sha256"])
        print(f"{length}-mer fold {fold}: {len(group)} spectra", flush=True)
    save(destination / "manifest.json", manifest)
    save(destination / "stage_a.json", pipeline)


def prepare(lengths, device):
    from scripts.peptide.blind_peptide_codex import read_records, save
    from scripts.peptide.enumerate_inverse_cv import CV, DATA

    frozen = read(SOURCE / "selection.json")
    labels = read(SOURCE / "evaluator_only/answers.json")
    items = [t for t in frozen["tasks"] if labels[t["task_id"]]["task"] == "D"]
    if len(items) != 97 or len({labels[t["task_id"]]["experimental_id"] for t in items}) != 97:
        raise ValueError("Expected 97 distinct held-out Raman spectra")
    records = {(fold, r["experimental_id"]): r for fold in range(5)
               for r in read_records(DATA / f"{CV}-fold{fold}/test.lmdb")}
    BENCH.mkdir(parents=True, exist_ok=True)
    with (BENCH / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for length in lengths:
            dest = BENCH / f"length{length}"
            if not dest.exists():
                with TemporaryDirectory(dir=BENCH) as tmp:
                    stage = Path(tmp) / "banks"
                    stage.mkdir()
                    prepare_length(stage, records, items, labels, length, device)
                    stage.rename(dest)
        if not all((BENCH / f"length{n}/manifest.json").is_file() for n in (2, 3, 4)):
            print("Partial preparation. Run prepare for the remaining lengths before the full benchmark.")
            return
        manifests = {n: read(BENCH / f"length{n}/manifest.json") for n in (2, 3, 4)}
        for item in items:
            ident = item["task_id"]
            n = labels[ident]["length"]
            info = manifests[n][ident]
            item.update(prediction_bank=str(BENCH / f"length{n}" / (ident + ".npz")),
                        prediction_sha256=info["prediction_sha256"])
        frozen.update(tasks=items, peptide_backend="harmony", benchmark=str(BENCH),
                      guidance_version="peptide-harmony-d-v1", sampling="Task D, all five test folds")
        serving_protocol(frozen)
        save(BENCH / "selection.json", frozen)
        print(f"{len(items)} questions ready: {BENCH / 'selection.json'}")


def score(run):
    from scripts.peptide.blind_peptide_codex import parse_ranking, run_path, save

    selection = read(BENCH / "selection.json")
    replay = read(run / "selection.json")
    for key in ("tasks", "model", "reasoning_effort", "web_search", "peptide_agent", "peptide_backend"):
        if selection[key] != replay.get(key):
            raise ValueError(f"Run differs from the frozen benchmark: {key}")
    if not replay["mcp_only"] or replay["backend_protocol"] != serving_protocol(selection):
        raise ValueError("MCP protocol mismatch")
    status = read(run / "status.json")
    labels = read(SOURCE / "evaluator_only/answers.json")
    control = {r["task_id"]: r for r in read(run_path("cd", "with_reference") / "scores.json")["per_question"]}
    manifests = {n: read(BENCH / f"length{n}/manifest.json") for n in (2, 3, 4)}
    rows = []
    for item in selection["tasks"]:
        ident = item["task_id"]
        if status[ident]["status"] != "completed":
            continue
        label = labels[ident]
        target = label["sequence"]
        prior = control[label["source_task_id"]]
        if (any(prior[k] != label[k] for k in ("fold", "experimental_id", "sequence", "task", "arm"))
                or prior["status"] not in ("completed", "invalid_answer")):
            raise ValueError("Unpaired Codex control")
        fixed = manifests[label["length"]][ident]
        try:
            ranking = parse_ranking((run / ident / "response.txt").read_text(), len(target), min(5, label["pool_size"]))
            error = None
        except (ValueError, OSError) as exc:
            ranking, error = [], str(exc)
        rows.append(dict(task_id=ident, experimental_id=label["experimental_id"], target=target,
                         agent_ranking=ranking, error=error, fixed_rank=fixed["fixed_rank"],
                         fixed_top1=fixed["fixed_top1"], codex_ranking=prior.get("ranking", []),
                         tools=status[ident].get("execution_audit", {}).get("tool_names", [])))
    summary = dict(planned=len(selection["tasks"]), scored=len(rows), invalid=sum(bool(r["error"]) for r in rows))
    for k in (1, 5):
        agent = [r["target"] in r["agent_ranking"][:k] for r in rows]
        summary[f"top{k}"] = {"agent_hits": sum(agent)}
        for name, base in (("codex", [r["target"] in r["codex_ranking"][:k] for r in rows]),
                           ("harmony", [r["fixed_rank"] <= k for r in rows])):
            summary[f"top{k}"][name] = dict(hits=sum(base), gained=sum(a and not b for a,b in zip(agent,base)),
                                             lost=sum(b and not a for a,b in zip(agent,base)))
    save(run / "scores.json", dict(summary=summary, per_question=rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--lengths", nargs="+", type=int, choices=(2,3,4), default=[2,3,4])
    prep.add_argument("--device", default="cuda:0")
    commands.add_parser("smoke")
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.lengths, args.device)
    elif args.action == "smoke":
        import asyncio
        asyncio.run(smoke())
    else:
        score(args.run)
