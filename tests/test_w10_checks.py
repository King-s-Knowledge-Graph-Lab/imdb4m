"""W10 Part B: the check functions and the prompt (no model, no network)."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.w10 import checks as ck
from scripts.w10 import prompts

NAMES = ck.NameIndex(["Maria Lopez", "John Carter", "Alpha Film", "Up", "The"])


def test_name_index_matches_longest_names_and_skips_short_or_common_ones():
    found = NAMES.find("Yesterday Maria Lopez met John Carter, then went Up the hill.")
    assert [n for n, _, _ in found] == ["Maria Lopez", "John Carter"]
    assert NAMES.find("maria lopez") == []          # case-sensitive


def test_numbers_and_missing_facts():
    assert ck.numbers("In 1997, 2,500 people paid $3.50 each.") == ["1997", "2500", "3.50"]
    assert ck.missing_facts("2,500 people", "2500 persons", None) == []
    orig = "Maria Lopez moves to Rome in 1997."
    assert ck.missing_facts(orig, "In 1997 the actress Maria Lopez relocates to Rome.", NAMES) == []
    assert ck.missing_facts(orig, "Maria Lopez relocates to Rome.", NAMES) == ["1997"]
    assert ck.missing_facts(orig, "In 1997 an actress relocates to Rome.", NAMES) == ["Maria Lopez"]


def test_longest_shared_run_masks_protected_words():
    orig = "the old man walks to the river every morning with Maria Lopez"
    para = "every morning the old man walks to the water with Maria Lopez"
    n, run = ck.longest_shared_run(orig, para)
    assert (n, run) == (6, "the old man walks to the")
    prot = ck.protected_words(orig, NAMES)
    assert {"maria", "lopez"} <= prot
    n2, _ = ck.longest_shared_run("Maria Lopez Maria Lopez Maria Lopez", "Maria Lopez Maria Lopez Maria Lopez", prot)
    assert n2 == 0


def test_lcs_and_rouge_l():
    assert ck.lcs_length(list("ABCBDAB"), list("BDCABA")) == 4
    assert ck.lcs_length([], ["a"]) == 0
    assert ck.rouge_l_f1("a b c d", "a b c d") == pytest.approx(1.0)
    assert ck.rouge_l_f1("a b c d", "x y z") == 0.0
    assert ck.rouge_l_f1("a b c d", "a x c y") == pytest.approx(0.5)


def test_form_issues():
    orig = "A young farmer travels to the city and finds work in a factory there."
    assert ck.form_issues(orig, "A farmer from the countryside moves to town and takes a job in a plant.") == []
    assert "preamble" in ck.form_issues(orig, "Here is a paraphrase: a farmer moves to town.")
    assert "quotation marks around the text" in ck.form_issues(orig, '"A farmer moves to town and works."')
    assert ck.form_issues(orig, "  ") == ["empty"]
    de = "Ein junger Bauer reist in die Stadt und findet dort Arbeit in einer Fabrik, und er ist mit dem Zug da."
    assert any(i.startswith("language") for i in ck.form_issues(orig + " It is a story of the war and the land.", de))


def test_check_pair_pass_and_each_failure():
    orig = "A young farmer travels to the city in 1950 and meets Maria Lopez there by chance."
    good = "In 1950 a farm boy heads for town, where he happens to run into Maria Lopez."
    res = ck.check_pair(orig, good, 0.93, names=NAMES)
    assert res.passed, res
    assert ck.check_pair(orig, good, 0.80, names=NAMES).failing == ["similarity"]
    copy = "A young farmer travels to the city in 1950 and meets Maria Lopez there."
    assert "lexical" in ck.check_pair(orig, copy, 0.99, names=NAMES).failing
    assert "facts" in ck.check_pair(orig, good.replace("1950", "1951"), 0.93, names=NAMES).failing
    long = good + " He stays there for many years and never goes back to the village of his birth."
    assert "length" in ck.check_pair(orig, long, 0.93, names=NAMES).failing
    assert ck.check_pair(orig, orig, 1.0, names=NAMES).failing[-1] == "identical"


def test_short_texts_get_the_wider_length_tolerance():
    th = dict(ck.DEFAULT_THRESHOLDS)
    assert "length" not in ck.check_pair("Great film", "A superb movie", 0.9, th).failing      # 14/10, short
    assert "length" in ck.check_pair("Great film", "An absolutely superb movie", 0.9, th).failing


def test_cosine():
    assert ck.cosine(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert ck.cosine(np.array([1.0, 0.0]), np.array([0.0, 2.0])) == pytest.approx(0.0)


def test_prompt_states_the_rules_and_the_length_bounds():
    text = "A young farmer travels to the city in 1950 and meets Maria Lopez there by chance."
    p = prompts.request_params(text, "abstract", ck.DEFAULT_THRESHOLDS)
    assert p["model"] == prompts.MODEL and "temperature" not in p and p["thinking"] == {"type": "disabled"}
    content = p["messages"][0]["content"]
    assert f"<original>\n{text}\n</original>" in content
    lo, hi = prompts.length_bounds(text)
    assert str(lo) in content and str(hi) in content
    assert prompts.MAX_TOKENS_FLOOR <= p["max_tokens"] <= prompts.MAX_TOKENS_CEILING


def test_retry_prompt_names_the_failing_checks():
    text = "A young farmer travels to the city in 1950 and meets Maria Lopez there by chance."
    p = prompts.request_params(text, "abstract", ck.DEFAULT_THRESHOLDS, failing=["lexical", "facts"],
                               details={"lexical": {"run": "travels to the city in"}, "facts": {"missing": ["1950"]}},
                               previous="A farmer travels to the city in a hurry.")
    content = p["messages"][0]["content"]
    assert "travels to the city in" in content and "1950" in content
    assert "<previous_paraphrase>" in content
    assert prompts.request_params(text, "abstract")["messages"][0]["content"] != content


def test_prompt_version_is_stable():
    assert prompts.PROMPT_VERSION == prompts.PROMPT_VERSION and len(prompts.PROMPT_VERSION) == 12


def test_dates_without_a_space_and_role_labels():
    assert ck.numbers("born on September 4,1955 in Paris") == ["4", "1955"]
    assert ck.missing_facts("born September 4,1955", "born on 4 September 1955", None) == []
    names = ck.NameIndex(["Self", "Patriot", "Maria Lopez"])
    assert [n for n, _, _ in names.find("Maria Lopez. Self: Patriot")] == ["Maria Lopez", "Patriot"]


def test_refusals_and_translations_fail_the_form_check():
    orig = "A mysterious game invades the ordered life of a man who has kept to himself for many years."
    assert "refusal" in ck.form_issues("open", "I can't paraphrase this, since the text is a single word.")
    assert "refusal" in ck.form_issues("DEMO", "Please provide the full description you would like rewritten.")
    assert ck.form_issues(orig, "Un gioco misterioso sconvolge la vita ordinata di un uomo che è rimasto solo per "
                                "molti anni.") == ["language it instead of en"]
    assert ck.form_issues(orig, "An enigmatic game disrupts the tidy existence of a man who has lived alone for "
                                "many years.") == []


def test_cosine_threshold_by_type_and_selection_score():
    th = {**ck.DEFAULT_THRESHOLDS, "cosine_min": 0.80, "cosine_min_by_type": {"review_title": 0.60}}
    assert "similarity" not in ck.check_pair("Brilliant", "Outstanding", 0.65, th, None, "review_title").failing
    long = "A retired baker reopens the shop of his late father in a small coastal town in the north."
    para = "In a little seaside town up north, a baker who had retired opens his dead father's shop once more."
    assert len(long) >= 80
    assert "similarity" in ck.check_pair(long, para, 0.65, th, None, "abstract").failing
    # under 80 characters every type uses the review-title threshold (decision of 2026-11-26)
    assert "similarity" not in ck.check_pair("Brilliant", "Outstanding", 0.65, th, None, "abstract").failing
    assert "similarity" in ck.check_pair("Brilliant", "Outstanding", 0.55, th, None, "abstract").failing
    res = ck.check_pair("a b c d", "e f g h", 0.9, th)
    assert ck.score(res, th) == pytest.approx(0.9 - 0.3 * res.rouge_l_f1)


def test_three_candidates_as_structured_output():
    p = prompts.request_params("A man opens a bakery.", "abstract")
    assert p["output_config"]["format"]["schema"]["required"] == ["paraphrase_1", "paraphrase_2", "paraphrase_3"]
    assert "three distinct paraphrases" in p["messages"][0]["content"]
    assert "more than three consecutive words" in p["messages"][0]["content"]
    assert "Never translate" in p["messages"][0]["content"]
    s = prompts.request_params("A man opens a bakery.", "abstract", model=prompts.FALLBACK_MODEL)
    assert s["model"] == "claude-sonnet-5-5" and s["thinking"] == {"type": "between_tools"}
    assert [prompts.model_for_round(r) for r in range(5)] == ["claude-haiku-5-5"] * 3 + ["claude-sonnet-5-5"] * 2
    assert prompts.parse_candidates('{"paraphrase_1": "a", "paraphrase_2": " a ", "paraphrase_3": "b"}') == ["a", "b"]
    assert prompts.parse_candidates('{"paraphrase_1": "cut off') == []


def test_biography_header_is_kept():
    from scripts.w10.scope import split_bio

    titles = {"The Glass Harbour", "Dr. Nobody Home", "Letters from Elsewhere"}
    text = "Anna Weller. Actress: The Glass Harbour. Anna Weller was born in Chicago."
    assert split_bio(text, titles) == ("Anna Weller. Actress: The Glass Harbour. ",
                                       "Anna Weller was born in Chicago.")
    assert split_bio("J.T. Marlow. Actor: Dr. Nobody Home. He was an actor.", titles) == (
        "J.T. Marlow. Actor: Dr. Nobody Home. ", "He was an actor.")
    assert split_bio("Paul Hendry. Self: Letters from Elsewhere", titles) == (
        "Paul Hendry. Self: Letters from Elsewhere", "")
    assert split_bio("Few actors have had a career as diverse as his.", titles) == (
        "", "Few actors have had a career as diverse as his.")


def test_copied_runs_are_all_quoted():
    orig = "we were getting to know her slowly and the film stands as a timeless classic of the genre"
    para = "slowly we were getting to know her, and the picture endures as a timeless classic today"
    runs = ck.shared_runs(orig, para)
    assert "we were getting to know her" in runs and "as a timeless classic" in runs
    assert all(len(r.split()) >= 4 for r in runs)


def test_regeneration_feedback_names_exactly_what_failed():
    orig = "A young farmer travels to the city in 1950 and meets Maria Lopez there by chance."
    para = ("Un giovane contadino si trasferisce in una grande città e per caso incontra una donna che non è del "
            "luogo, travels to the city in fretta.")
    res = ck.check_pair(orig, para, 0.7, ck.DEFAULT_THRESHOLDS, NAMES, "abstract")
    det = res.details(orig, ck.DEFAULT_THRESHOLDS)
    text = prompts.failure_lines(res.failing, det)
    assert '"1950"' in text and '"Maria Lopez"' in text
    assert '"travels to the city"' in text or '"travels to the city in"' in text
    assert "written in Italian" in text and "original is in English" in text
    long = ck.check_pair("A short line of text here.", "A much longer line of text " * 4, 0.9)
    lt = prompts.failure_lines(long.failing, long.details("A short line of text here.", ck.DEFAULT_THRESHOLDS))
    assert "characters too long" in lt


LEXICON = {"together", "strange", "apocalypse", "boss", "big", "they", "directed", "by"}
REVISED = ck.NameIndex(["Together", "Strange", "Apocalypse", "Boss", "Directed by", "Q & A", "Maria Lopez"], LEXICON)


def test_common_words_starting_a_sentence_are_no_titles():
    orig = "The sisters argue. Together they rebuild the hotel. It feels like the Apocalypse."
    assert REVISED.required(orig) == ["Apocalypse"]
    assert ck.missing_facts(orig, "Both sisters quarrel, then rebuild the hotel. It seems like doomsday.",
                            REVISED) == ["Apocalypse"]
    assert ck.missing_facts('She shouts "Together" at the crowd.', "She yells it at the crowd.", REVISED) == \
        ["Together"]                                          # quoted: a title
    assert REVISED.required("Written & Directed by Maria Lopez.") == ["Maria Lopez"]      # credit label
    assert REVISED.find("It was Q.\n\nA new day.") == []                                  # no name across lines


def test_names_are_kept_in_any_case_of_the_original():
    orig = "Her agent BIG BOSS is taken; she climbs the tower to rescue Big Boss."
    assert ck.missing_facts(orig, "She climbs the tower to free her agent BIG BOSS.", REVISED) == []
    assert ck.missing_facts("Maria Lopez sings.", "MARIA LOPEZ sings.", REVISED) == ["Maria Lopez"]


def test_spelled_out_numbers_years_and_decades():
    assert ck.missing_facts("After the previous 2 films, 13 people died.", "After two earlier films, Thirteen "
                            "people died.", None) == []
    assert ck.missing_facts("It lasted 125 days.", "It lasted one hundred and twenty-five days.", None) == []
    assert ck.missing_facts("It came out in 1984.", "It came out in nineteen eighty-four.", None) == ["1984"]
    assert ck.missing_facts("Cheap films of the late 1960s and early 1970s.",
                            "Cheap films of the late sixties and the early '70s.", None) == []
    assert ck.missing_facts("Made in 1960 and 1970.", "Made in the sixties and the seventies.", None) == \
        ["1960", "1970"]                                      # no decade in the original
    assert ck.missing_facts("You will love it 100% and turn 180 degrees.", "You will love it completely.",
                            None) == ["100", "180"]


def test_quotations_and_foreign_phrases_are_kept_verbatim():
    orig = ('He keeps saying "you take a chance getting up in the morning and crossing the street" until the end '
            "of the film, and the score is loud.")
    para = ('Until the film ends he repeats "you take a chance getting up in the morning and crossing the street", '
            "while the music is loud.")
    res = ck.check_pair(orig, para, 0.9, ck.DEFAULT_THRESHOLDS, REVISED, "review_body")
    assert res.longest_run <= 3 and "lexical" not in res.failing
    bio = ("She starred in three comedies, Sus ojos se cerraron y el mundo sigue andando, and later moved to "
           "the stage, where she worked for many years.")
    assert ck.foreign_spans(bio, LEXICON) and ck.words(bio[slice(*ck.foreign_spans(bio, LEXICON)[0])])[:3] == \
        ["sus", "ojos", "se"]
    copy = ("Later she moved to the stage after starring in comedies, Sus ojos se cerraron y el mundo sigue "
            "andando, and stayed for many years.")
    assert "sus ojos se cerraron y el mundo" not in " ".join(ck.shared_runs(bio, copy, spans=ck.verbatim_spans(
        bio, REVISED)))
    plain = "the old man walks to the river every morning and comes back late"
    assert ck.longest_shared_run(plain, plain, spans=ck.verbatim_spans(plain, REVISED))[0] == len(plain.split())


def test_max_tokens_follow_the_characters_per_token_of_each_model():
    text = "x" * 1000
    assert prompts.max_tokens(text, prompts.MODEL) == int(3 * 1.5 * 1000 / 2.0 + 128)
    assert prompts.max_tokens(text, prompts.FALLBACK_MODEL) == int(3 * 1.5 * 1000 / 1.5 + 128)
    assert prompts.request_params(text, "abstract", model=prompts.FALLBACK_MODEL)["max_tokens"] == 3128


def test_sonnet_rounds_repeat_the_no_copying_rule():
    args = ("A man opens a bakery in Lisbon.", "abstract", None, ["lexical"],
            {"lexical": {"run": "opens a bakery in", "runs": ["opens a bakery in"]}}, "He opens a bakery in Lisbon.")
    haiku = prompts.request_params(*args, model=prompts.MODEL)["messages"][0]["content"]
    sonnet = prompts.request_params(*args, model=prompts.FALLBACK_MODEL)["messages"][0]["content"]
    assert "Fix only these problems" in haiku and '"opens a bakery in"' in haiku
    assert "rephrase every quoted run" not in haiku and "rephrase every quoted run" in sonnet
