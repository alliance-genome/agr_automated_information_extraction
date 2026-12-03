"""Tests for the curated entity cache in entity_extraction_utils (SCRUM-7067)."""
import importlib
import json
import os
import time
from pathlib import Path
from unittest import mock

import pytest

with mock.patch.object(Path, "mkdir"):  # the module creates /data/agr_entity_extraction/cache on import
    entity_extraction_utils = importlib.import_module("utils.entity_extraction_utils")

E_COLI = "NCBITaxon:562"
FRESH = (["OP50"], {"OP50": "WB:WBStrain00041969"}, {"WB:WBStrain00041969": E_COLI})


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(entity_extraction_utils, "ENTITY_CACHE_DIR", tmp_path)
    monkeypatch.setattr(entity_extraction_utils, "_ENTITY_CACHE", {})
    return tmp_path


def _write(cache_dir, data, age_days=0.0):
    cache_file = cache_dir / "WB_strain.json"
    cache_file.write_text(json.dumps(data), encoding="utf-8")
    if age_days:
        stamp = time.time() - age_days * 86400
        os.utime(cache_file, (stamp, stamp))
    return cache_file


def _load(loader):
    return entity_extraction_utils.get_all_curated_entities_cached("WB", "strain", loader)


def test_cache_without_taxon_mapping_is_rebuilt(cache_dir):
    # a file written before the strain taxa existed: it used to give every strain the MOD's taxon
    cache_file = _write(cache_dir, {"names": ["OP50"], "mapping": {"OP50": "WB:WBStrain00041969"}})
    loader = mock.Mock(return_value=FRESH)
    assert _load(loader)[2] == {"WB:WBStrain00041969": E_COLI}
    loader.assert_called_once_with("WB", "strain")
    assert json.loads(cache_file.read_text(encoding="utf-8"))["taxon_mapping"] == {"WB:WBStrain00041969": E_COLI}


def test_recent_complete_cache_is_used(cache_dir):
    _write(cache_dir, {"names": FRESH[0], "mapping": FRESH[1], "taxon_mapping": FRESH[2]}, age_days=1)
    loader = mock.Mock()
    assert _load(loader) == FRESH
    loader.assert_not_called()


def test_old_cache_is_rebuilt(cache_dir):
    _write(cache_dir, {"names": [], "mapping": {}, "taxon_mapping": {}},
           age_days=entity_extraction_utils.ENTITY_CACHE_MAX_AGE_DAYS + 1)
    loader = mock.Mock(return_value=FRESH)
    assert _load(loader) == FRESH
    loader.assert_called_once()


def test_unreadable_cache_is_rebuilt(cache_dir):
    (cache_dir / "WB_strain.json").write_text("{not json", encoding="utf-8")
    loader = mock.Mock(return_value=FRESH)
    assert _load(loader) == FRESH


def test_missing_cache_is_built(cache_dir):
    loader = mock.Mock(return_value=FRESH)
    assert _load(loader) == FRESH
    assert (cache_dir / "WB_strain.json").exists()
