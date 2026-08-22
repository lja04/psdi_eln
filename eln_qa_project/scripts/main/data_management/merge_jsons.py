"""
Name: merge_jsons.py
Date: 14th August 2026
Author: Leo Arogundade

Description:
Finds all generated Q&A JSON files containing ELN examples and merges them into a single full_qas.json file.
"""

import json
from pathlib import Path

INPUT_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/full_set/with_examples"
)

OUTPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/full_set/full_qas.json"
)

FILE_PATTERN = "*_QAs_gemma3_v4_with_examples.json"


def load_json(path):
    with path.open(
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)

def main():
    print(f"\nInput folder:")
    print(INPUT_FOLDER)

    print(f"\nOutput file:")
    print(OUTPUT_FILE)


    # Find the question and answer pairs

    qa_files = sorted(INPUT_FOLDER.rglob(FILE_PATTERN))

    print(f"\nFound {len(qa_files)} Q&A files.")


    if not qa_files:
        raise RuntimeError("No Q&A files were found.")


    # Load files

    merged_qas = []

    failed_files = []


    for position, qa_file in enumerate(qa_files,start=1):

        print(f"[{position}/{len(qa_files)}] "f"{qa_file}")

        try:
            data = load_json(qa_file)

        except Exception as error:
            print(f"ERROR: {error}")
            failed_files.append(str(qa_file))
            continue

        if not isinstance(data, list):
            print("WARNING: Expected a JSON list, Skipping file.")
            failed_files.append(str(qa_file))
            continue

        for item in data:
            if isinstance(item, list):
                merged_qas.extend(item)
            else:
                merged_qas.append(item)

    merged_qas.sort(key=lambda item: item.get("chunk_id",""))

    # Check for duplicates

    chunk_ids = [
        item["chunk_id"]
        for item in merged_qas
    ]

    duplicate_chunk_ids = sorted({
        chunk_id
        for chunk_id in chunk_ids
        if chunk_ids.count(chunk_id) > 1
    })


    if duplicate_chunk_ids:
        print("WARNING: Duplicate chunk IDs found:")
        for chunk_id in duplicate_chunk_ids:
            print(
                f"    {chunk_id}")

    total_examples = 0

    for qa_data in merged_qas:

        examples = qa_data.get(
            "examples",
            []
        )

        if isinstance(examples, list):
            total_examples += len(
                examples)


    # Save dataset

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        json.dump(
            merged_qas,
            file,
            indent=2,
            ensure_ascii=False
        )


    # Summary

    print()
    print("=" * 78)
    print("MERGE COMPLETE")
    print("=" * 78)

    print(
        f"\nChunks merged: "
        f"{len(merged_qas)}"
    )

    print(
        f"Total ELN examples: "
        f"{total_examples}"
    )

    print(
        f"Files skipped: "
        f"{len(failed_files)}"
    )

    print(
        f"Duplicate chunk IDs: "
        f"{len(duplicate_chunk_ids)}")

    print(f"\nSaved to:")

    print(OUTPUT_FILE)


    if failed_files:

        print()
        print(
            "WARNING: These files could not "
            "be merged:"
        )

        for file_path in failed_files:

            print(
                f"    {file_path}"
            )

if __name__ == "__main__":
    main()