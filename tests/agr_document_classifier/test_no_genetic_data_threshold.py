"""FB "no genetic data" classification (job and model topic ATP:0000207).

SCRUM-6669: a paper the model calls positive gets a negated "genetic data" (ATP:0000402) topic
tag; a paper it calls negative gets nothing. No manual_indexing_tag is written any more.
SCRUM-6996: no workflow tag is written either. The "manual indexing status TBD" tag
(ATP:0000359) that SCRUM-6203 added for confident calls is gone: FlyBase finds these papers
through the negated "genetic data" tag.
"""
from unittest.mock import patch

from agr_document_classifier import agr_document_classifier_classify as clf


def _run(conf_scores, classifications, tag_result=True, species="NCBITaxon:7214"):
    curies = [f"AGRKB:10100000000000{i}" for i in range(len(conf_scores))]
    files_loaded = [f"/tmp/{c.replace(':', '_')}.md" for c in curies]
    valid_embeddings = [True] * len(conf_scores)
    job_map = {c: {"job": i} for i, c in enumerate(curies)}
    model_meta_data = {"negated": True, "data_novelty": "ATP:0000335", "data_context": "ATP:0000405",
                       "species": species, "ml_model_id": 60}
    with patch.object(clf, "send_classification_tag_to_abc", return_value=tag_result) as m_tet, \
            patch.object(clf, "transition_workflow_tag") as m_wft, \
            patch.object(clf, "set_job_success") as m_success, \
            patch.object(clf, "set_job_started"), \
            patch.object(clf, "set_job_failure"), \
            patch.object(clf, "get_cached_mod_species_map", return_value={"FB": "NCBITaxon:7227"}):
        clf.send_classification_results(
            files_loaded, classifications, conf_scores, valid_embeddings, job_map,
            "FB", "ATP:0000207", 1, model_meta_data)
    return curies, m_tet, m_wft, m_success


def test_positive_call_is_a_negated_genetic_data_tag():
    curies, m_tet, _, _ = _run(conf_scores=[0.9], classifications=[1])
    assert m_tet.call_count == 1
    args, kwargs = m_tet.call_args
    assert args == (curies[0], "NCBITaxon:7214", "ATP:0000402")
    assert kwargs["negated"] is True
    assert kwargs["confidence_score"] == 0.9
    assert kwargs["confidence_level"] == "HIGH"
    assert kwargs["data_novelty"] == "ATP:0000335"
    assert kwargs["data_context"] == "ATP:0000405"
    assert kwargs["tet_source_id"] == 1
    assert kwargs["ml_model_id"] == 60


def test_negative_call_writes_nothing_and_completes_the_job():
    # the model is negated, so the generic path would have tagged this paper too
    _, m_tet, m_wft, m_success = _run(conf_scores=[0.3], classifications=[0])
    assert m_tet.call_count == 0
    assert m_wft.call_count == 0
    assert m_success.call_count == 1


def test_no_workflow_tag_at_any_confidence():
    # SCRUM-6996: before, a positive call with a confidence of 0.5 or more also set the paper's
    # manual indexing status to "TBD" (ATP:0000359)
    _, m_tet, m_wft, m_success = _run(conf_scores=[0.99, 0.5, 0.49, 0.3], classifications=[1, 1, 1, 0])
    assert m_tet.call_count == 3
    assert m_wft.call_count == 0
    assert m_success.call_count == 4


def test_failed_tag_write_leaves_the_job_open_and_writes_no_workflow_tag():
    _, m_tet, m_wft, m_success = _run(conf_scores=[0.9], classifications=[1], tag_result=False)
    assert m_tet.call_count == 1
    assert m_wft.call_count == 0
    assert m_success.call_count == 0


def test_model_without_a_species_gets_the_mod_default_taxon():
    curies, m_tet, _, _ = _run(conf_scores=[0.9], classifications=[1], species=None)
    args, _ = m_tet.call_args
    assert args == (curies[0], "NCBITaxon:7227", "ATP:0000402")
