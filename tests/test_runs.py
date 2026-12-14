import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pytest

from flatppl import flatppl
from flatppl.runs import Analysis, Fit, load


def test_analysis_with_weights_and_independent_fits(tmp_path: Path):
    path = tmp_path / "fits.flatpplrun.zip"
    source = (
        'x = load_data("data/x.json", reals)\ntheta ~ Normal(x,1.0)\nP = lawof(theta)'
    )
    a = Fit(
        source,
        "P",
        np.array([4.0, 3.0, 6.0]),
        files={"data/x.json": b"3.0"},
        label="First",
        settings={"chains": 2},
        seed=12,
        chain=[2, 1, 2],
        diagnostics={"ess": 1.6},
        log_weights=[-np.inf, 1000, 1000 + np.log(3)],
    )
    b = Fit(source, "P", [4.0, 5.0], files={"data/x.json": b"5.0"}, draw=[34, 41])
    view = {"kind": "comparison", "quantiles": [0.1, 0.75]}
    Analysis([a, b], view).save(path)
    restored = load(path)
    assert restored.view == view
    one, two = restored.models
    assert one.module() != two.module()
    assert one.files == a.files and two.files == b.files
    assert one.label == "First" and one.settings == a.settings and one.seed == 12
    assert one.diagnostics == a.diagnostics
    np.testing.assert_array_equal(one.draws, a.draws)
    np.testing.assert_array_equal(one.chain, a.chain)
    np.testing.assert_array_equal(one.draw, [1, 1, 2])
    np.testing.assert_array_equal(two.draw, b.draw)
    np.testing.assert_array_equal(one.log_weights, a.log_weights)
    assert one.weights is not None
    np.testing.assert_allclose(one.weights, [0.0, 0.25, 0.75])
    assert two.weights is None
    Analysis([one, one]).save(path)
    assert [fit.id for fit in load(path).models] == [1, 2]


def test_capture_module_with_relative_inputs(tmp_path: Path):
    data = tmp_path / "input.json"
    data.write_text("[3,4]")
    module = flatppl(
        'mu = load_data("input.json", cartpow(reals, 2))\nP = Normal(mu[1], 1.0)',
        source_path=tmp_path / "model.flatppl",
    )
    fit = Fit.from_module(module, "P", [2.4, 3.1], method="Direct")
    data.unlink()
    path = tmp_path / "fit.flatpplrun.zip"
    Analysis([fit]).save(path)
    restored = load(path).models[0]
    assert restored.module() == module
    assert restored.method == "Direct"
    assert b"[3,4]" in restored.files.values()


def test_structured_components_and_setup(tmp_path: Path):
    path = tmp_path / "test.flatpplrun.zip"
    matrix = np.arange(24).reshape(4, 2, 3)
    vector = np.array([[1j, 2j]] * 4)
    draws = {"a": (matrix, vector), "__draw": np.arange(4)}
    analysis = Analysis([Fit("p ~ Normal(0, 1)", "p", draws, method="NUTS")])
    analysis.save(path)
    fit = load(path).models[0]
    np.testing.assert_array_equal(fit.draws["a"][0], matrix)
    np.testing.assert_array_equal(fit.draws["a"][1], vector)
    np.testing.assert_array_equal(fit.draws["__draw"], np.arange(4))
    np.testing.assert_array_equal(fit.draw, np.arange(1, 5))
    analysis.save(path, include_draws=False)
    assert load(path).models[0].draws is None
    with ZipFile(path) as archive:
        assert set(archive.namelist()) == {"run.json", "M1/model/main.flatppl"}
        assert "result" not in json.loads(archive.read("run.json"))["models"][0]


def test_reject_inconsistent_draws_and_changed_files(tmp_path: Path):
    path = tmp_path / "test.flatpplrun.zip"
    fit = Fit("p ~ Normal(0, 1)", "p", [1.0, 2.0], chain=[1])
    with pytest.raises(ValueError, match="same number"):
        Analysis([fit]).save(path)
    Analysis([fit]).save(path, include_draws=False)
    with ZipFile(path) as archive:
        manifest = archive.read("run.json")
    with ZipFile(path, "w") as archive:
        archive.writestr("run.json", manifest)
        archive.writestr("M1/model/main.flatppl", "p ~ Normal(4, 5)")
    with pytest.raises(ValueError, match="changed analysis file"):
        load(path)


def test_model_ids_survive_reordering_and_combination(tmp_path: Path):
    path = tmp_path / "fits.zip"
    p = Fit("P = Normal(0,1)", "P", [1], id=7, label="A", slot=3)
    q = Fit("P = Normal(2,1)", "P", [2], id=4, label="B")
    pending = Fit(q.source, "P", id=7)
    view = {"kind": "comparison", "pair": [7, 4], "quantiles": [0.25, 0.75]}
    Analysis([p, q, pending], view).save(path)
    with ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(files.pop("run.json"))
    manifest["models"].reverse()
    with ZipFile(path, "w") as archive:
        archive.writestr("run.json", json.dumps(manifest))
        for name, data in files.items():
            archive.writestr(name, data)
    analysis = load(path)
    assert analysis.view == view
    new, b, a = analysis.models
    assert (a.id, a.slot, a.label, a.source) == (7, 3, "A", p.source)
    assert b.source == q.source and b.label == "B"
    np.testing.assert_array_equal(a.draws, [1])
    np.testing.assert_array_equal(b.draws, [2])
    assert new.id == 8 and new.draws is None


def test_prior_and_supporting_files(tmp_path: Path):
    path = tmp_path / "prior.zip"
    fit = Fit(
        'm = load_module("main.flatppl")\nP = m.P',
        "P",
        [0.2, 0.4],
        role="prior",
        file="model.flatppl",
        files={
            "main.flatppl": b"P = Normal(0.,1.)",
            "recipe.json": b"{}",
            "LICENSE": b"example",
        },
        seed=2**63 + 1,
        provenance={"entrypoint": "fit.py", "seeds": {"init": 42}},
    )
    Analysis([fit]).save(path)
    with ZipFile(path) as archive:
        assert json.loads(archive.read("run.json"))["models"][0]["seed"] == str(
            fit.seed
        )
    saved = load(path).models[0]
    assert saved.seed == fit.seed and saved.role == "prior"
    assert saved.files == fit.files and saved.provenance == fit.provenance
    saved.module()
    fit.draws = [2**53 + 1]
    with pytest.raises(ValueError, match="integer draw"):
        Analysis([fit]).save(path)


def test_diagnostics_follow_draws_in_interleaved_chains(tmp_path: Path):
    path = tmp_path / "chains.zip"
    stats = [
        [{"energy": 10, "bad": True}],
        [{"energy": 20, "bad": False}, {"energy": 21, "bad": True}],
    ]
    fit = Fit(
        "P = Normal(0,1)",
        "P",
        [2, 1, 3],
        chain=[5, 0, 5],
        diagnostics={
            "chainStats": [{"chainId": 0}, {"chainId": 5}],
            "nSamples": np.int64(811),
            "ess": np.array([3, np.nan]),
            "samplingStats": stats,
        },
    )
    view = {
        "kind": "comparison",
        "settings": {"x": {"op": ">", "cut": 2, "high": 3, "manual": {"single": 2}}},
    }
    analysis = Analysis([fit], view)
    analysis.save(path)
    with ZipFile(path) as archive:
        result = json.loads(archive.read("run.json"))["models"][0]["result"]
        assert result["rows"] == 3 and result["diagnostics"]["nSamples"] == 811
        assert "samplingStats" not in result["diagnostics"]
        assert set(result["metadata"]["stats"]) == {"energy", "bad"}
        table = pa.ipc.open_stream(archive.read("M1/draws.arrow")).read_all()
        assert table[result["metadata"]["stats"]["energy"]].to_pylist() == [20, 10, 21]
    saved = load(path).models[0]
    assert saved.diagnostics["samplingStats"] == stats
    assert saved.diagnostics["ess"] == [3, None]
    analysis.save(path, include_draws=False)
    assert load(path).view["settings"]["x"] == {"op": ">", "manual": {"single": 2}}
    assert "cut" in analysis.view["settings"]["x"]
