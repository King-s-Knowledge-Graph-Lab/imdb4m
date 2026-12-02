# W10: text substitution (paraphrased free texts, pseudonymised reviewers)

Handover: `docs/handovers/HANDOVER_W10_text_substitution.md`. Code: `scripts/w10/`. Every file of this folder holds
numbers, predicate names and hashes only; the original texts, the usernames, the paraphrase pairs and the mapping
stay in the private folder `IMDB4M_Claude/text_substitution/` (`IMDB4M_TEXT_SUBSTITUTION_DIR`), outside every
repository. The API key comes from `ANTHROPIC_API_KEY` and is never written anywhere.

## Steps

Each step is a separate command; it writes its completion marker `<private>/markers/<step>.done.json` last, and
running it again resumes or does nothing. The paraphrasing commands run in the environment with `torch`,
`transformers` and `anthropic` (BGE for the similarity check); the others with the repository's `python3`.

| Part | Command | Marker |
|---|---|---|
| A | `python -m scripts.w10.inventory` (read-only) | `inventory` |
| E1 | `python -m scripts.w10.gold prepare` (the Q6 gold answers that are no graph original; read-only) | `gold_prepare` |
| B | `python -m scripts.w10.paraphrase pilot --thresholds results/w10/thresholds.json [--dry-run]` (API) | `pilot_v2` |
| B | `python -m scripts.w10.paraphrase recheck --thresholds results/w10/thresholds.json` (API; rounds 1-4 again for the unresolved pilot texts, own store `v2_recheck`) | `recheck_v2` |
| B | `python -m scripts.w10.paraphrase full --thresholds results/w10/thresholds.json [--dry-run]` (API; exits 5 without the manual queue if more than 1% of a type is unresolved) | `full_v2` |
| B | `python -m scripts.w10.paraphrase regen --thresholds results/w10/thresholds.json [--dry-run]` (API; the revised checks on the stored candidates, then a second ladder and review bodies paragraph by paragraph; writes the manual queue and the check sheet, and `full_v2`, if at most 1% of every type is unresolved) | `regen_v2` |
| B | `python -m scripts.w10.paraphrase import-manual --thresholds ...` (if `manual.csv` has rows) | `manual_v2` |
| B | `python -m scripts.w10.paraphrase finalize --thresholds ...` | `mapping` |
| C | `python -m scripts.w10.pseudonymise` | `pseudonymise` |
| D1 | `python -m scripts.w10.rewrite_graph` | `graph` |
| D2 | `python -m scripts.w10.relabel_rotate --embed-dir ../imdb4m_code/embeddings_output/v1.2` | `rotate` |
| D3 | `python -m scripts.w10.text_audit` (report only) | `text_audit` |
| E1 | `python -m scripts.w10.gold map`, then `gold evaluate` | `gold_map`, `gold_eval` |
| E2, E3 | `python -m scripts.w10.regenerate all` | `regen_<step>` |
| F | `python -m scripts.w10.package build`, `checks`, `reproduce` | `package`, `package_checks`, `reproduce` |
| G | `python -m scripts.w10.public_tree update`, then `check` (nothing is committed) | `public_update`, `public_check` |

`--dry-run` (pilot and full) prints the texts per type, the estimated tokens and cost and the spend so far, and
sends nothing. Before each submission the run stops if the spend so far plus the estimate exceeds $40.

The first pilot (`pilot/`, 200 texts, one paraphrase per request, round 0 only) fixed the rules of
`thresholds.json`; the run of the release (`v2`: three candidates per request, best score kept, Haiku rounds 0-2,
Sonnet rounds 3-4, then manual) has its own store and writes `pilot_v2/` and `full_v2/`.
`--stop-after submit|collect` interrupts a run on purpose; `--no-wait` returns after a submission.

## Part A: inventory

`inventory.json` and `inventory_predicates.csv` (every literal predicate by subject class: triples, distinct
values, mean and maximum length, share of prose, datatypes, languages), on the graph `133b6366…`.

- In scope as planned: 376 abstracts, 5,484 biographies, 563 review bodies (376 user reviews, 187 AI summaries),
  376 user review titles (374 distinct; the fixed name "Summary" of the 187 AI summaries is kept), 3,210 non-empty
  video descriptions (2,859 distinct; 637 empty descriptions are kept), 376 review authors.
- The 376 author nodes carry 323 distinct usernames (27 usernames name several nodes): the labels run from
  `IMDb user 1` to `IMDb user 323`, one per username, so that the mapping stays one to one on literal nodes.
- 210 in-scope strings are also the object of an out-of-scope triple, i.e. the same literal node (199 video
  descriptions such as "Official Trailer", which is also the name of 840 videos, or a genre; 9 review titles that
  are movie titles; 2 biographies that are person names). Policy `keep` (`scripts/w10/scope.py`): they are not
  sent and stay as they are, since replacing only their in-scope triples would split the node. Pending decision.
- Free text outside the scope: `schema:keywords` of movies (mean 65.6 characters, comma-separated keywords, no
  prose), declared out of scope as facts. `schema:caption` (mean 57.8, maximum 1,789; the long ones are cast lists)
  falls below the free-text rule (mean over 60 characters or over 20 % prose) and is not in scope.
- 28 strings are both an abstract and a video description: one paraphrase each.
- To send: 9,418 distinct texts (9,628 minus the 210 kept). The 20 Q6 gold answers are all abstracts of the graph.

## Paraphrase statistics

Written by `paraphrase finalize` (`paraphrase_stats.csv`).

<!-- paraphrase-stats:begin -->
| type | n | cosine_median | cosine_p5 | longest_run_median | longest_run_max | rouge_l_median | length_ratio_median | accepted_round_0 | accepted_round_1 | accepted_round_2 | accepted_round_3 | accepted_round_4 | accepted_round_5 | accepted_round_6 | accepted_round_7 | regenerated | manual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| abstract | 376 | 0.9287 | 0.8767 | 2.0000 | 6 | 0.3571 | 1.1380 | 350 | 22 | 2 | 2 | 0 | 0 | 0 | 0 | 26 | 0 |
| bio | 5474 | 0.9784 | 0.9467 | 2.0000 | 8 | 0.5882 | 1.1693 | 4901 | 429 | 65 | 61 | 13 | 1 | 0 | 1 | 570 | 3 |
| review_body | 563 | 0.9531 | 0.9048 | 4.0000 | 6 | 0.3780 | 1.0669 | 384 | 73 | 33 | 35 | 25 | 7 | 3 | 2 | 178 | 1 |
| video_description | 2474 | 0.9351 | 0.8590 | 2.0000 | 6 | 0.4000 | 1.1164 | 2183 | 204 | 32 | 35 | 15 | 0 | 0 | 4 | 290 | 1 |
| review_title | 294 | 0.8853 | 0.7710 | 1.0000 | 4 | 0.2474 | 1.0200 | 270 | 22 | 0 | 2 | 0 | 0 | 0 | 0 | 24 | 0 |
| all | 9181 | 0.9684 | 0.8796 | 2.0000 | 8 | 0.5116 | 1.1509 | 8088 | 750 | 132 | 135 | 53 | 8 | 3 | 7 | 1088 | 5 |
<!-- paraphrase-stats:end -->
