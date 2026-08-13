"""
Name: rerun_failed_chunks.py
Date: 12th August 2026
Author: Leo Arogundade

Description:
Finds chunks recorded in the generation error files and re-runs only
those chunks through the existing full_generation.py pipeline.
"""

import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# Paths

PROJECT_DIR = Path(
    "/home/la3g22/psdi_eln/eln_qa_project"
)

PROCESSED_FOLDER = (
    PROJECT_DIR /
    "data/processed"
)

TRACKING_FOLDER = (
    PROJECT_DIR /
    "qas/full_set/tracking"
)

FULL_GENERATION_SCRIPT = (
    PROJECT_DIR /
    "scripts/main/full_generation.py"
)

RERUN_INPUT_FOLDER = (
    PROJECT_DIR /
    "data/rerun_failed"
)

# Testing

ONLY_ERROR_FILE = None

def timestamp():
    return datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

def print_header(text):
    line = "=" * 78

    print(
        f"\n{line}\n{text}\n{line}",
        flush=True
    )

def load_json(path):
    if not path.exists():
        return None

    try:
        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            text = file.read().strip()

        if not text:
            return None

        return json.loads(text)

    except json.JSONDecodeError as error:

        print(
            f"[{timestamp()}] WARNING: Could not read "
            f"{path}: {error}",
            flush=True
        )

        return None

def save_json(path, data):
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

        file.flush()

    temporary_path.replace(path)

# Find failed chunk IDs

def get_failed_chunk_ids():
    print_header(
        "STEP 1: FINDING FAILED CHUNKS"
    )

    if ONLY_ERROR_FILE is not None:

        error_files = [
            TRACKING_FOLDER /
            ONLY_ERROR_FILE
        ]

    else:

        error_files = sorted(
            TRACKING_FOLDER.glob(
                "*_generation_errors.json"
            )
        )

    if not error_files:

        print(
            "No generation error files were found.",
            flush=True
        )

        return set()

    print(
        f"Found {len(error_files)} error files.",
        flush=True
    )

    failed_chunk_ids = set()

    for error_file in error_files:

        errors = load_json(error_file)

        if not errors:
            continue

        if not isinstance(errors, list):

            print(
                f"Skipping unexpected error file format: "
                f"{error_file}",
                flush=True
            )

            continue

        file_failed_chunks = set()

        for error in errors:

            if not isinstance(error, dict):
                continue

            chunk_id = error.get("chunk_id")

            if not chunk_id:
                continue

            failed_chunk_ids.add(chunk_id)
            file_failed_chunks.add(chunk_id)

        if file_failed_chunks:

            print(
                f"\n{error_file.name}"
            )

            for chunk_id in sorted(
                file_failed_chunks
            ):

                print(
                    f"  - {chunk_id}"
                )

    print()
    print(
        f"Unique failed chunks found: "
        f"{len(failed_chunk_ids)}",
        flush=True
    )

    return failed_chunk_ids

# Index original chunks

def build_chunk_index():
    print_header(
        "STEP 2: INDEXING ORIGINAL CHUNKS"
    )

    processed_files = sorted(
        PROCESSED_FOLDER.glob("*.json")
    )

    print(
        f"Processed JSON files found: "
        f"{len(processed_files)}",
        flush=True
    )

    chunk_index = {}

    duplicate_chunk_ids = []

    for source_file in processed_files:

        data = load_json(source_file)

        if not isinstance(data, list):

            print(
                f"Skipping {source_file.name}: "
                "file does not contain a JSON list.",
                flush=True
            )

            continue

        for chunk in data:

            if not isinstance(chunk, dict):
                continue

            chunk_id = chunk.get("chunk_id")

            if not chunk_id:
                continue

            if chunk_id in chunk_index:

                duplicate_chunk_ids.append(
                    chunk_id
                )

                continue

            chunk_index[chunk_id] = {
                "chunk": chunk,
                "source_file": source_file
            }

    if duplicate_chunk_ids:

        print(
            "WARNING: Duplicate chunk IDs were found:",
            flush=True
        )

        for chunk_id in sorted(
            set(duplicate_chunk_ids)
        ):

            print(
                f"  - {chunk_id}",
                flush=True
            )

    print(
        f"Total unique chunks indexed: "
        f"{len(chunk_index)}",
        flush=True
    )

    return chunk_index

# Match failed chunks to original

def group_failed_chunks(failed_chunk_ids,chunk_index):
    print_header(
        "STEP 3: MATCHING FAILED CHUNKS TO SOURCES"
    )

    grouped = defaultdict(list)

    missing = []

    for chunk_id in sorted(
        failed_chunk_ids
    ):

        if chunk_id not in chunk_index:

            missing.append(chunk_id)
            continue

        item = chunk_index[chunk_id]

        grouped[
            item["source_file"]
        ].append(
            item["chunk"]
        )

    for source_file, chunks in sorted(
        grouped.items(),
        key=lambda item: item[0].name
    ):

        print(
            f"\n{source_file.name}"
        )

        for chunk in chunks:

            print(
                f"  - {chunk['chunk_id']}: "
                f"{chunk.get('chunk_title', '')}"
            )

    if missing:

        print(
            "\nWARNING: The following failed chunk IDs "
            "could not be located:",
            flush=True
        )

        for chunk_id in missing:

            print(
                f"  - {chunk_id}"
            )

    print()
    print(
        f"Affected source files: "
        f"{len(grouped)}",
        flush=True
    )

    return grouped

# Rerun input files

def create_rerun_files(grouped_chunks):
    print_header(
        "STEP 4: CREATING RERUN INPUT FILES"
    )

    rerun_files = []

    for source_file, chunks in sorted(
        grouped_chunks.items(),
        key=lambda item: item[0].name
    ):

        run_name = source_file.stem

        rerun_folder = (
            RERUN_INPUT_FOLDER /
            run_name
        )

        rerun_file = (
            rerun_folder /
            source_file.name
        )

        save_json(
            rerun_file,
            chunks
        )

        rerun_files.append(
            {
                "original_file": source_file,
                "rerun_file": rerun_file,
                "chunks": chunks
            }
        )

        print(
            f"\nCreated: {rerun_file}"
        )

        print(
            f"Failed chunks included: "
            f"{len(chunks)}"
        )

    return rerun_files

# Full pipeline

def rerun_failed_sources(rerun_files):
    print_header(
        "STEP 5: RE-RUNNING FAILED CHUNKS"
    )

    successful_sources = []

    failed_sources = []

    for position, item in enumerate(
        rerun_files,
        start=1
    ):

        rerun_file = item["rerun_file"]

        print_header(
            f"RERUN SOURCE "
            f"{position}/{len(rerun_files)}\n"
            f"{rerun_file.name}"
        )

        print(
            "Chunks:",
            flush=True
        )

        for chunk in item["chunks"]:

            print(
                f"  - {chunk['chunk_id']}",
                flush=True
            )

        print()
        print(
            f"[{timestamp()}] Starting "
            f"full_generation.py...",
            flush=True
        )

        command = [
            sys.executable,
            "-u",
            str(FULL_GENERATION_SCRIPT),
            str(rerun_file)
        ]

        result = subprocess.run(
            command,
            check=False
        )

        run_name = rerun_file.stem

        progress_file = (
            TRACKING_FOLDER /
            f"{run_name}_generation_progress.json"
        )

        progress = load_json(
            progress_file
        )

        rerun_failed_chunks = []

        if isinstance(progress, dict):

            rerun_failed_chunks = (
                progress.get(
                    "failed_chunks",
                    []
                )
                or []
            )

        if (
            result.returncode == 0
            and not rerun_failed_chunks
        ):

            successful_sources.append(
                run_name
            )

            print(
                f"[{timestamp()}] "
                f"{run_name} rerun completed "
                "successfully.",
                flush=True
            )

        else:

            failed_sources.append(
                {
                    "run_name": run_name,
                    "return_code": (
                        result.returncode
                    ),
                    "failed_chunks": (
                        rerun_failed_chunks
                    )
                }
            )

            print(
                f"[{timestamp()}] WARNING: "
                f"{run_name} still has failures.",
                flush=True
            )

            if rerun_failed_chunks:

                print(
                    "Chunks still failing:",
                    flush=True
                )

                for chunk_id in (
                    rerun_failed_chunks
                ):

                    print(
                        f"  - {chunk_id}",
                        flush=True
                    )

    return (
        successful_sources,
        failed_sources
    )

# Main

def main():
    print_header(
        "FAILED CHUNK RE-GENERATION PIPELINE"
    )

    print(
        f"Processed folder: "
        f"{PROCESSED_FOLDER}",
        flush=True
    )

    print(
        f"Tracking folder: "
        f"{TRACKING_FOLDER}",
        flush=True
    )

    print(
        f"Generation script: "
        f"{FULL_GENERATION_SCRIPT}",
        flush=True
    )

    if not FULL_GENERATION_SCRIPT.exists():

        raise FileNotFoundError(
            f"Could not find full_generation.py: "
            f"{FULL_GENERATION_SCRIPT}"
        )

    if not PROCESSED_FOLDER.exists():

        raise FileNotFoundError(
            f"Could not find processed folder: "
            f"{PROCESSED_FOLDER}"
        )

    if not TRACKING_FOLDER.exists():

        raise FileNotFoundError(
            f"Could not find tracking folder: "
            f"{TRACKING_FOLDER}"
        )

    failed_chunk_ids = (
        get_failed_chunk_ids()
    )

    if not failed_chunk_ids:

        print_header(
            "NO FAILED CHUNKS FOUND"
        )

        return

    chunk_index = (
        build_chunk_index()
    )

    grouped_chunks = (
        group_failed_chunks(
            failed_chunk_ids,
            chunk_index
        )
    )

    if not grouped_chunks:

        raise RuntimeError(
            "Failed chunks were found in the "
            "error logs, but none could be matched "
            "to the original processed files."
        )

    rerun_files = (
        create_rerun_files(
            grouped_chunks
        )
    )

    successful, failed = (
        rerun_failed_sources(
            rerun_files
        )
    )

    print_header(
        "RERUN FINISHED"
    )

    print(
        f"Successful source reruns: "
        f"{len(successful)}",
        flush=True
    )

    for run_name in successful:

        print(
            f"  - {run_name}",
            flush=True
        )

    print(
        f"\nSource reruns still containing "
        f"errors: {len(failed)}",
        flush=True
    )

    for item in failed:

        print(
            f"  - {item['run_name']}",
            flush=True
        )

        if item["failed_chunks"]:

            for chunk_id in (
                item["failed_chunks"]
            ):

                print(
                    f"      {chunk_id}",
                    flush=True
                )

    print()
    print(
        "Existing Q&A and example files were "
        "not deleted.",
        flush=True
    )

    print(
        "Partially completed chunks should "
        "therefore have resumed from their "
        "existing progress.",
        flush=True
    )

if __name__ == "__main__":
    main()