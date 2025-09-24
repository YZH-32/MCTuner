"""
This module provides functions to access the knob knowledge base,
reading information from various pre-compiled files.
"""
import os
import json
import logging
from typing import Tuple

from . import constants

def get_knob_info_from_source(knob_name: str, source: str) -> str:
    """
    Safely reads knowledge content for a knob from a specific source file
    (e.g., 'web', 'gpt').

    Args:
        knob_name: The name of the knob.
        source: The knowledge source directory (e.g., 'web', 'gpt').

    Returns:
        The content of the knowledge file as a string, or an empty string if not found.
    """
    file_path = os.path.join(constants.KNOWLEDGE_SOURCES_PATH, source, f"{knob_name}.txt")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""
    except Exception as e:
        logging.warning(f"Could not read {file_path}: {e}")
        return ""

def get_official_doc_description(knob_name: str, gpt_client) -> str:
    """
    Extracts a knob's description from the official documentation JSON file.

    Args:
        knob_name: The name of the knob.
        gpt_client: An instance of the GPT client to use for HTML tag removal.

    Returns:
        The cleaned knob description, or an empty string if not found.
    """
    try:
        with open(constants.OFFICIAL_DOC_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for knob_data in data.get("params", []):
            if knob_data.get("name") == knob_name:
                return gpt_client.remove_html_tags(knob_data.get("description", ""))
        return ""
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logging.error(f"Could not load or parse official documentation: {e}")
        return ""

def get_knob_metadata(knob_name: str) -> Tuple[str, str]:
    """
    Retrieves a knob's unit and vartype from the system view file.

    Args:
        knob_name: The name of the knob.

    Returns:
        A tuple containing the knob's unit and vartype, or (None, None) if not found.
    """
    try:
        with open(constants.SYSTEM_VIEW_PATH, 'r', encoding='utf-8') as f:
            system_view = json.load(f)
        knob_meta = system_view.get(knob_name, {})
        return knob_meta.get("unit"), knob_meta.get("vartype")
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logging.warning(f"Could not load system view metadata: {e}")
        return None, None
