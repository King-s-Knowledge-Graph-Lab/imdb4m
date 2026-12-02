from collections import Counter

from scripts.analysis import w4_person_labels as w4

WD = "http://www.wikidata.org/entity/"
NORMAL = "http://wikiba.se/ontology#NormalRank"


def lit(v):
    return {"type": "literal", "value": str(v)}


def uri(q):
    return {"type": "uri", "value": WD + q}


def birth(item, st, time, precision, rank=NORMAL):
    return {"item": uri(item), "prop": lit("P569"), "st": lit(st), "rank": lit(rank),
            "time": lit(time), "precision": lit(precision)}


def citizen(item, st, country, label, historical=False, rank=NORMAL):
    return {"item": uri(item), "prop": lit("P27"), "st": lit(st), "rank": lit(rank), "country": uri(country),
            "countryLabel": lit(label), "historical": lit("true" if historical else "false")}


def test_birth_decade_rule():
    assert w4.birth_decade([]) == (None, "no_p569")
    assert w4.birth_decade([("1965-03-04T00:00:00Z", 11)]) == (1960, "ok")
    assert w4.birth_decade([("1960-01-01T00:00:00Z", 8)]) == (None, "precision_coarser_than_year")
    assert w4.birth_decade([("1969-01-01T00:00:00Z", 9), ("1970-05-01T00:00:00Z", 11)]) == \
        (None, "values_disagree_on_decade")
    assert w4.birth_decade([("1961-01-01T00:00:00Z", 9), ("1900-01-01T00:00:00Z", 7)]) == (1960, "ok")
    assert w4.birth_decade([("-0045-01-01T00:00:00Z", 9)]) == (None, "year_before_1850")
    assert w4.birth_decade([("0173-02-13T00:00:00Z", 11)]) == (None, "year_before_1850")
    assert w4.birth_decade([("1849-12-31T00:00:00Z", 11)]) == (None, "year_before_1850")
    assert w4.birth_decade([("1850-01-01T00:00:00Z", 9)]) == (1850, "ok")
    assert w4.birth_decade([("0173-02-13T00:00:00Z", 11), ("1965-03-04T00:00:00Z", 11)]) == (1960, "ok")


def test_choose_country_by_tier_frequency_then_qid():
    freq = Counter({"Q30": 5, "Q145": 5, "Q142": 2})
    assert w4.choose_country({"Q142": ("France", False), "Q145": ("UK", False)}, freq) == "Q145"
    assert w4.choose_country({"Q145": ("UK", False), "Q30": ("USA", False)}, freq) == "Q30"
    assert w4.choose_country({}, freq) is None


def test_build_rows_report_and_distribution():
    tier = ["nm1", "nm2", "nm3", "nm4"]
    qids = {"nm1": ["Q1"], "nm2": ["Q2"], "nm3": ["Q3", "Q33"]}
    bindings = [
        birth("Q1", "s1", "1950-02-02T00:00:00Z", 11),
        birth("Q1", "s1", "1950-02-02T00:00:00Z", 11),
        birth("Q1", "s2", "1890-01-01T00:00:00Z", 9, rank=w4.DEPRECATED),
        citizen("Q1", "s3", "Q30", "United States"),
        citizen("Q1", "s4", "Q15180", "Soviet Union", historical=True),
        citizen("Q2", "s5", "Q30", "United States"),
        birth("Q2", "s6", "1900-01-01T00:00:00Z", 7),
    ]
    rows, report, dist = w4.build(tier, qids, {"results": {"bindings": bindings}})
    assert [r[0] for r in rows] == tier
    by = {r[0]: r for r in rows}
    assert by["nm1"][1:5] == ("Q1", 1950, "United States", "Q30")
    assert by["nm1"][7:] == (2, "Q30;Q15180", "United States;Soviet Union", "0;1")
    assert by["nm2"][2] == "" and by["nm2"][3] == "United States"
    assert by["nm3"][1] == "" and by["nm4"][1] == ""
    assert report["qids_per_person"] == {"0": 1, "1": 2, "2": 1}
    assert report["dropped_several_qids"] == ["nm3"]
    assert report["deprecated_statements_ignored"] == 1
    assert report["birth_decade"]["missing"]["precision_coarser_than_year"] == 1
    assert report["citizenship"]["several_p27"] == 1
    assert report["citizenship"]["persons_with_a_historical_state"] == 1
    assert report["citizenship"]["persons_whose_chosen_country_is_historical"] == 0
    assert ("person_tier", "birth_decade", 1950, 1, 1.0) in dist
    assert ("person_tier", "citizenship", "United States", 2, 1.0) in dist
    assert ("person_tier", "birth_decade", "(missing)", 1, "") in dist


def test_year_before_1850_is_listed_and_missing():
    tier = ["nm0235103"]
    rows, report, dist = w4.build(
        tier, {"nm0235103": ["Q6162394"]},
        {"results": {"bindings": [birth("Q6162394", "s1", "0173-02-13T00:00:00Z", 11)]}})
    assert rows[0][2] == ""
    assert report["birth_decade"]["labelled"] == 0
    assert report["birth_decade"]["missing"]["year_before_1850"] == 1
    assert report["birth_decade"]["persons_year_before_1850"] == ["nm0235103 (173)"]
    assert ("person_tier", "birth_decade", "(missing)", 1, "") in dist


def test_no_gender_or_occupation():
    assert not any(f in w4.QUERY for f in w4.FORBIDDEN)
    assert not any(f in " ".join(w4.CSV_HEADER) for f in w4.FORBIDDEN)
