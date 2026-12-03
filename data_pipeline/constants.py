"""Dataset identity, licence and default paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "iot_sfc_v8"
PROCESSED_DIR = ROOT / "data" / "processed" / "iot_sfc_v8"
SPLITS_DIR = ROOT / "data" / "splits"
METADATA_DIR = ROOT / "data" / "metadata"

DATASET = {
    "name": "IoT-SFC: A Labeled Network Traffic Dataset for Cyberattack Detection in IoT/IIoT Edge-Fog-Cloud Environments",
    "version": 8,
    "mendeley_id": "j9xffc2psb",
    "doi": "10.17632/j9xffc2psb.8",
    "url": "https://data.mendeley.com/datasets/j9xffc2psb/8",
    "license": "CC BY 4.0",
    "contributor": "Abdelwahid Oubaalla",
    "institution": "Naif Arab University for Security Sciences, Riyadh",
    "published": "4 November 2026",
    "citation": ("Oubaalla, Abdelwahid (2026), \"IoT-SFC: A Labeled Network Traffic Dataset for Cyberattack "
                 "Detection in IoT/IIoT Edge-Fog-Cloud Environments\", Mendeley Data, V8, doi: 10.17632/j9xffc2psb.8"),
    "collection": "3-17 April 2025, 302 attack windows over 12 days; attacks executed one at a time",
    # Files listed on the dataset page (sizes as stated there)
    "files": {"iot_dataset_v7.zip": "741 MB (CSV 12.63 GB uncompressed)", "zeek_backups.zip": "953 MB",
              "data_dictionary_v7.csv": "6.33 KB", "all_attacks_logs.json": "107 KB",
              "attack_windows_merged.json": "99.1 KB", "generation_manifest.json": "641 KB",
              "GenerateDataset_v7.py": "49.8 KB"},
    "api_files": "https://data.mendeley.com/public-api/datasets/j9xffc2psb/files?folder_id=root&version=8",
    # Reported by the dataset page (not independently verified in this repo):
    "reported_records": 42_020_554,
    "reported_columns": 87,
    "reported_labeled_file": "iot_dataset_v7.csv (inside iot_dataset_v7.zip, ~12.63 GB)",
}

# Names of columns are NOT hard-coded: see columns.py for tolerant resolution.
