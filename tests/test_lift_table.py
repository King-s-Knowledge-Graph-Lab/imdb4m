import numpy as np
import pytest
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize

from scripts.analysis import lift_table as lt

ep = lt.ep


def _data(n=60, d=8, k=3, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([f"c{i % k}" for i in range(n)], dtype=object)
    centers = rng.normal(size=(k, d))
    X = normalize(centers[[int(c[1]) for c in y]] + rng.normal(scale=1.5, size=(n, d))).astype(np.float32)
    return X, y


def test_loo_predictions_match_the_v11_accuracy():
    X, y = _data()
    S = (X @ X.T).astype(np.float32)
    pred = ep.ncc_sim_loo_predict(S, y)
    assert np.mean(pred == y) == ep.ncc_sim_loo_accuracy(S, y)


def test_loo_excludes_the_movie_itself():
    X, y = _data()
    S = (X @ X.T).astype(np.float32)
    pred = ep.ncc_sim_loo_predict(S, y)
    for i in range(len(y)):
        S2 = S.copy()
        S2[i, i] = 1e6
        assert ep.ncc_sim_loo_predict(S2, y)[i] == pred[i]
    i = next(j for j in range(len(y)) if pred[j] == y[j])
    X2 = np.vstack([X, X[i:i + 1]])
    assert ep.ncc_sim_loo_predict((X2 @ X2.T).astype(np.float32), np.append(y, y[i]))[i] == pred[i]


def test_train_test_predictions_match_the_v11_accuracy():
    X, y = _data()
    S = (X @ X.T).astype(np.float32)
    train, test = np.arange(0, 40), np.arange(40, 60)
    p = ep._ncc_train_test_predict(S, y, train, test)
    assert np.mean(p == y[test]) == ep._ncc_train_test_accuracy(S, y, train, test)


def test_nested_cv_predictions_reproduce_the_v11_fold_mean():
    Xa, y = _data(seed=1)
    Xb, _ = _data(seed=2)
    r = ep.supervised_late_fusion_cv_predict([Xa, Xb], y, seed=0)
    m = ep.compute_supervised_late_fusion_cv_metrics([Xa, Xb], y, modality_names=["a", "b"], seed=0)
    assert np.mean(r["fold_acc"]) == pytest.approx(m["ncc_acc"])
    assert (r["fold"] >= 0).all() and all(p is not None for p in r["pred"])
    assert np.mean(np.vstack(r["fold_weights"]), axis=0) == pytest.approx(list(m["weights_mean"].values()))


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    yt = rng.integers(0, 4, size=(20, 50))
    yp = rng.integers(0, 4, size=(20, 50))
    yp[0] = 0
    fast = lt.macro_f1_codes(yt, yp, 4)
    for b in range(20):
        assert fast[b] == pytest.approx(f1_score(yt[b], yp[b], average="macro", labels=range(4), zero_division=0))


def test_rows_give_one_prediction_per_movie_and_paired_bootstrap():
    X, y = _data()
    Xb, _ = _data(seed=3)
    pool = {"image": X, "video": Xb, "audio": X, "kg": Xb, "text_avg": X}
    idx = np.arange(5, 60)
    preds, details = lt.predict_rows(pool, idx, y[idx], lt.MOVIE_ROWS, pca_dim=4)
    assert set(preds) == {r.row_id for r in lt.MOVIE_ROWS} - {"uniform"}
    assert all(len(p) == len(idx) for p in preds.values())
    assert len(details["late_all_cv"]["fold_weights"]) == 5
    ev = lt.evaluate_target(y[idx], preds, lt.MOVIE_ROWS, seed=0, n_boot=50)
    p = np.max(np.unique(y[idx], return_counts=True)[1]) / len(idx)
    assert ev["rows"]["majority"]["mf1"] == pytest.approx(100 * (2 * p / (1 + p)) / 3)
    assert ev["rows"]["uniform"]["acc"] == pytest.approx(100 / 3)
    d = {x["comparison"]: x for x in lt.deltas(ev["rows"]) if x["metric"] == "acc"}
    assert d["t_i - text"]["delta"] == pytest.approx(ev["rows"]["t_i"]["acc"] - ev["rows"]["text"]["acc"])


def test_movie_rows_are_unchanged_and_person_rows_use_text_bio():
    assert [r.slots for r in lt.MOVIE_ROWS if r.row_id == "late_all"] == [("image", "video", "audio", "kg", "text_avg")]
    assert [r.row_id for r in lt.PERSON_ROWS] == [r.row_id for r in lt.MOVIE_ROWS]
    assert all("text_avg" not in r.slots for r in lt.PERSON_ROWS)
    assert dict((r.row_id, r.slots) for r in lt.PERSON_ROWS)["t_i_v_a"] == ("text_bio", "image", "video", "audio")


def test_birth_decade_tail_merge():
    decades = [1900] * 3 + [1910] * 60 + [1920] * 70 + [1930] * 55 + [1940] * 2
    name, info = lt.birth_decade_classes(decades, min_class=50)
    assert (info["first_decade_with_min_class"], info["last_decade_with_min_class"]) == (1910, 1930)
    assert [name(d) for d in (1900, 1910, 1920, 1930, 1940)] == [
        "1910s_or_earlier", "1910s_or_earlier", "1920s", "1930s_or_later", "1930s_or_later"]
    assert list(np.unique([name(d) for d in (1940, 1920, 1900)])) == ["1910s_or_earlier", "1920s", "1930s_or_later"]


def test_citizenship_top_countries_and_other():
    qids = ["Q30"] * 9 + ["Q145"] * 5 + ["Q16"] * 5 + ["Q142"] * 2 + ["Q183"]
    names = {"Q30": "United States", "Q145": "United Kingdom", "Q16": "Canada", "Q142": "France", "Q183": "Germany"}
    fn, info = lt.citizenship_classes(qids, names, n_named=2)
    assert [c["qid"] for c in info["named"]] == ["Q30", "Q16"]  # tie 5/5 broken by the lower QID number
    assert [fn(q) for q in ("Q30", "Q16", "Q145", "Q183")] == ["United States", "Canada", "Other", "Other"]


def test_person_mode_end_to_end(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setattr(lt, "MIN_POOL", 10)
    monkeypatch.setattr(lt, "MIN_CLASS", 5)
    n = 90
    ids = [f"nm{i:07d}" for i in range(n)]
    X, y = _data(n=n, k=3)
    cols = {c: [list(map(float, _data(n=n, k=3, seed=s)[0][i])) for i in range(n)]
            for s, c in enumerate(("image", "video", "text_bio", "kg_full", "kg_heldout_person_labels"), start=1)}
    cols["image"][0] = None
    pq.write_table(pa.table({"entity_id": ids, **cols}), tmp_path / "persons.parquet")
    pq.write_table(pa.table({"entity_id": ids[1:], "audio": [list(map(float, X[i])) for i in range(1, n)]}),
                   tmp_path / "audio.parquet")
    countries = ["Q30", "Q145", "Q16"]
    with open(tmp_path / "labels.csv", "w") as fh:
        fh.write("entity_id,qid,birth_decade,citizenship,citizenship_qid\n")
        for i, e in enumerate(ids):
            q = countries[i % 3]
            fh.write(f"{e},{'' if i == 2 else f'Q{1000 + i}'},{1950 + 10 * (i % 4)},{q}_name,{q}\n")
    raw = tmp_path / "raw.json"
    raw.write_text('{"head": {"vars": ["item", "prop"]}, "results": {"bindings": [{"prop": {"value": "P27"}}]}}')
    out = tmp_path / "out"
    (out / "labels").mkdir(parents=True)
    (out / "labels" / "README.md").write_text("Gender and occupation are not queried, stored or derived.\n")
    labels_stage = b"scope,target,class,n,share\nperson_tier,birth_decade,1950,1,0.5\n"
    (out / "class_distribution.csv").write_bytes(labels_stage)
    rc = lt.main(["--mode", "persons", "--person-table", str(tmp_path / "persons.parquet"), "--person-audio",
                  str(tmp_path / "audio.parquet"), "--person-labels", str(tmp_path / "labels.csv"), "--wikidata-raw",
                  str(raw), "--out-dir", str(out), "--bootstrap", "20", "--dry-run"])
    checks = __import__("json").loads((out / "checks.json").read_text())
    assert checks["pool"]["n"] == n - 2  # nm0000000: no image and no audio; nm0000002: no QID
    assert checks["no_duplicate_persons"]["ok"] and checks["no_sensitive_fields"]["ok"]
    assert all(v["ok"] for v in checks["majority_acc_equals_largest_class_share"].values())
    lift = (out / "lift_persons.csv").read_text().splitlines()
    assert len(lift) == 1 + 2 * len(lt.PERSON_ROWS) and "kg_full" not in (out / "lift_persons.csv").read_text()
    assert "kg_full - kg" in (out / "lift_persons_deltas.csv").read_text()
    assert len((out / "supplementary_maximal_pools.csv").read_text().splitlines()) == 1 + 2 * len(lt.MAXIMAL_POOL_ROWS)
    assert (out / "predictions" / "citizenship__kg_full.csv").exists()
    assert __import__("json").loads((out / "run_manifest.json").read_text())["dry_run"] is True
    assert rc == 0
    assert set(checks["kg_full_minus_kg"]["birth_decade"]["acc"]) >= {"delta", "lo", "hi", "flag"}
    assert (out / "class_distribution.csv").read_bytes() == labels_stage
    assert (out / "class_distribution_pool.csv").read_text().startswith("scope,target,class,n,share\npool")

    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    rc = lt.main(["--mode", "persons", "--checks-only", "--person-table", str(tmp_path / "persons.parquet"),
                  "--person-audio", str(tmp_path / "audio.parquet"), "--person-labels", str(tmp_path / "labels.csv"),
                  "--wikidata-raw", str(raw), "--out-dir", str(out), "--bootstrap", "20"])
    assert rc == 0
    changed = {p.name for p in out.rglob("*") if p.is_file() and p.read_bytes() != before[p]}
    assert changed <= {"checks.json", "run_manifest.json"}
    rerun = __import__("json").loads((out / "checks.json").read_text())
    assert rerun["outputs_reproduced_from_predictions"]["ok"]
    assert rerun["kg_full_minus_kg"] == checks["kg_full_minus_kg"]
    assert "checks_rerun" in __import__("json").loads((out / "run_manifest.json").read_text())
    assert (out / "class_distribution.csv").read_bytes() == labels_stage


def _scan_inputs(tmp_path):
    labels = tmp_path / "person_labels.csv"
    labels.write_text("entity_id,qid,birth_decade,citizenship\nnm0000001,Q1,1950,United States\n")
    raw = tmp_path / "wikidata_raw.json"
    raw.write_text('{"head": {"vars": ["item", "prop"]}, "results": {"bindings": [{"prop": {"value": "P27"}}]}}')
    out = tmp_path / "out"
    (out / "labels").mkdir(parents=True)
    return out, labels, raw


def test_sensitive_scan_skips_readme_prose(tmp_path):
    out, labels, raw = _scan_inputs(tmp_path)
    (out / "labels" / "README.md").write_text("Gender and occupation are not queried, stored or derived.\n")
    (out / "labels" / "person_labels.csv").write_text("entity_id,birth_decade\nnm0000001,1950s\n")
    scan = lt.sensitive_field_scan(out, labels, raw)
    assert scan["ok"] and scan["hits"] == []


def test_sensitive_scan_fails_on_a_gender_column(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    out, labels, raw = _scan_inputs(tmp_path)
    (out / "labels" / "person_labels.csv").write_text("entity_id,gender\nnm0000001,x\n")
    scan = lt.sensitive_field_scan(out, labels, raw)
    assert not scan["ok"] and scan["hits"] == ["labels/person_labels.csv: column gender"]

    (out / "labels" / "person_labels.csv").unlink()
    (out / "labels" / "report.json").write_text('{"counts": {"occupation": 3}}')
    pq.write_table(pa.table({"entity_id": ["nm1"], "note": ["sex"]}), out / "t.parquet")
    scan = lt.sensitive_field_scan(out, labels, raw)
    assert not scan["ok"] and scan["hits"] == ["labels/report.json: occupation", "t.parquet: sex"]


def test_load_movie_labels_merges_the_two_v11_copies(tmp_path):
    kg = tmp_path / "kg.ttl"
    kg.write_text("""
@prefix schema: <http://schema.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
<https://www.imdb.com/title/tt0000001> a schema:Movie ; schema:genre "Drama", "Action" ;
    schema:datePublished "1990-01-05"^^xsd:date ; schema:contentRating "PG" ;
    schema:inLanguage "Spanish", "English" .
<https://www.imdb.com/title/tt0000001/> a schema:Movie ; schema:datePublished "1989"^^xsd:gYear .
<https://www.imdb.com/title/tt0000002/> a schema:Movie ; schema:datePublished "2001-02-03"^^xsd:date .
""")
    labels = ep.load_movie_labels(kg)
    assert labels["tt0000001"] == {"genres": ["Action", "Drama"], "year": 1989, "decade": "1980s",
                                   "contentRating": "PG", "languages": ["English", "Spanish"]}
    assert labels["tt0000002"] == {"year": 2001, "decade": "2000s"}
