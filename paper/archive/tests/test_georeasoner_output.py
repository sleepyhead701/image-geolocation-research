import pytest

from geofusion.georeasoner_output import explicit_country
from geofusion.geopaper_protocol import native_country


@pytest.mark.parametrize("text,expected", [
    ("{'country':'Turkey','city':'Istanbul','reasons':['Istanbul's coast.']}", "Turkey"),
    ("{'city':'Istanbul','country':'Turkey','reasons': [broken", "Turkey"),
    ("{'country':'France','city': 'Paris', 'reasons':", "France"),
    ('{"reasons":["clear"],"country":"United States","city":"Boston"}', "United States"),
    ("{'country':'','city':'','reasons':['France']}", ""),
    ('{"country":"Vietnam","reasons":null}', "Vietnam"),
])
def test_explicit_country_survives_broken_explanation(text, expected):
    assert explicit_country(text)[0] == expected


@pytest.mark.parametrize("text", [
    "Maybe France, maybe Vietnam",
    "{'reasons': [{'country': 'France'}]}",
    "{'country': '{'country': 'France'}",
    "{'country':'France or Vietnam'}",
    "{'country':'France','country':'Vietnam'}",
    "{'country': ['France','Vietnam']}",
    "{'city':'Paris'} followed by {'country':'France'}",
])
def test_no_guessing_from_explanation_or_ambiguous_fields(text):
    assert native_country(text, "georeasoner", ["France", "Vietnam"],
                          country_parser="field_prefix_v1")[0] == -1


def test_historical_strict_score_remains_reproducible():
    text = "{'country':'Turkey','reasons':['Istanbul's coast.']}"
    assert native_country(text, "georeasoner", ["Turkey"])[0] == -1
    assert native_country(text, "georeasoner", ["Turkey"],
                          country_parser="field_prefix_v1")[0] == 0


def test_query_template_matches_released_checkpoint_and_retains_original_control():
    from geofusion.geopaper_runtime import GeoReasonerHF
    class Tokenizer:
        def from_list_format(self, entries):
            return "Picture 1: <img>" + entries[0]["image"] + "</img>\n" + entries[1]["text"]
    subject = GeoReasonerHF.__new__(GeoReasonerHF)
    subject.tokenizer = Tokenizer()
    subject.spec = {}
    assert subject._query("/image.png", "same prompt") == "Picture 1: <img>/image.png</img>\nsame prompt"
    subject.spec = {"image_query_template": "released_checkpoint"}
    assert subject._query("/image.png", "same prompt") == "Picture 1:<img>/image.png</img>\nsame prompt"


def test_unrecognized_template_cannot_silently_change_the_prompt():
    from geofusion.geopaper_runtime import GeoReasonerHF
    subject = GeoReasonerHF.__new__(GeoReasonerHF)
    subject.tokenizer = type("Tokenizer", (), {"from_list_format": lambda *a: "unknown template"})()
    subject.spec = {"image_query_template": "released_checkpoint"}
    with pytest.raises(ValueError):
        subject._query("/image.png", "same prompt")
