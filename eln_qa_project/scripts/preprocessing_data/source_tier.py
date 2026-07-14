'''
Name: canonical_concept.py
Date: 14th July 2026
Author: Leo Arogundade
Description:
'''

import json
from pathlib import Path

RAW_FILES_DIRECTORY = Path('//Users/leoarogundade/Documents/Summer Internship (PSDI) - Local/Code/eln_qa_project/data/raw/version_4')
PROCESSED_FILES_DIRECTORY = Path(rf'/Users/leoarogundade/Documents/Summer Internship (PSDI) - Local/Code/eln_qa_project/data/processed')

SOURCE_IDS = [
    "Glasgow_LabNotebook",
    "Southampton_LabReports",
    "Aberystwyth_LabNotebook",
    "York_LabNotebook",
    "Kentucky_LabNotebook",
    "Oxford_LabNotebook",
    "Birmingham_LabNotebook",
    "Reading_LabNotebook",
    "Columbia_LabNotebook",
    "Newcastle_LabNotebook",
    "Wisconsin_LabNotebook",
    "Pennsylvania_LabNotebook"
]

for json_file in RAW_FILES_DIRECTORY.glob("*.json"):
    with json_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
        
        for chunk in data:
            name = chunk.get("source_id")

            if name in SOURCE_IDS:
                chunk["source_tier"] = "B"


    relative_path = json_file.relative_to(RAW_FILES_DIRECTORY)
    output_file = PROCESSED_FILES_DIRECTORY / relative_path

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
