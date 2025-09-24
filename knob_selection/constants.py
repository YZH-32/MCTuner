"""
This module defines constants for file paths used in the knob selection process.
This centralization prevents hardcoding and improves maintainability.
"""
import os

# Base path for the knob knowledge collection
KNOB_COLLECTION_BASE_PATH = "/root/mctuner/knob_selection/knowledge_collection/postgres"

# Path to the file containing the list of target knobs to be considered for tuning.
TARGET_KNOBS_PATH = os.path.join(KNOB_COLLECTION_BASE_PATH, "target_knobs.txt")

# Directory containing detailed information about each knob.
KNOB_INFO_PATH = os.path.join(KNOB_COLLECTION_BASE_PATH, "knob_info")

# Directory containing knowledge gathered from various sources (e.g., web, gpt).
KNOWLEDGE_SOURCES_PATH = os.path.join(KNOB_COLLECTION_BASE_PATH, "knowledge_sources")

# Path to the JSON file containing descriptions from the official documentation.
OFFICIAL_DOC_PATH = os.path.join(KNOB_INFO_PATH, "official_document.json")

# Path to the JSON file containing knob metadata from the system view (e.g., unit, vartype).
SYSTEM_VIEW_PATH = os.path.join(KNOB_INFO_PATH, "system_view.json")
