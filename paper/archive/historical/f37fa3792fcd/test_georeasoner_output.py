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
