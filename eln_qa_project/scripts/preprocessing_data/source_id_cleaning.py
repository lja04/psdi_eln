'''
Name: canonical_concept.py
Date: 14th July 2026
Author: Leo Arogundade
Description:
'''

import json
from pathlib import Path

RAW_FILES_DIRECTORY = Path('//Users/leoarogundade/Documents/Summer Internship (PSDI) - Local/Code/eln_qa_project/data/raw/version_2')
PROCESSED_FILES_DIRECTORY = Path(rf'/Users/leoarogundade/Documents/Summer Internship (PSDI) - Local/Code/eln_qa_project/data/processed')

for json_file in RAW_FILES_DIRECTORY.glob("*.json"):
    with json_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
        
        for chunk in data:
            chunk.pop("source_title")
            chunk.pop("institution")
            chunk.pop("importance")

    relative_path = json_file.relative_to(RAW_FILES_DIRECTORY)
    output_file = PROCESSED_FILES_DIRECTORY / relative_path

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
