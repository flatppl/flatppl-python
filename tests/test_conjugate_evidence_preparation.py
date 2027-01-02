import math
import re

import jax
import numpy as np
import pytest
from jax.experimental import checkify

from flatppl import Module, flatppl


def evidence_query(
    size: int, hyperparameter: str, latent: str, prior: str, law: str, cell: str
) -> Module:
    return flatppl(f"""
        h = external({hyperparameter})
        t = elementof({latent})
        y = external(cartpow({cell}, {size}))
        K = functionof(iid({law}, {size}), theta=t)
        P = bayesupdate(likelihoodof(K, y), joint(theta={prior}))
        inputs = (h, y)
        outputs = log(totalmass(P))
    """)


def summary_args(value: jax.Array | tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    return value if isinstance(value, tuple) else (value,)


@pytest.mark.parametrize(
    "hyperparameter,latent,prior,law,cell,events",
    [
        ("posreals", "posreals", "Gamma(h,3)", "Poisson(t)", "integers", (0, 2)),
        ("posreals", "reals", "Normal(0.5,h)", "Normal(t,h)", "reals", (-1.0, 1.5)),
        (
            "posreals",
            "posreals",
            "InverseGamma(h,3)",
            "Normal(h,sqrt(t))",
            "reals",
            (-1.0, 2.0),
        ),
        (
            "posreals",
            "stdsimplex(3)",
            "Dirichlet([h,3.,4.])",
            "Categorical(t)",
            "integers",
            (1, 3),
        ),
        (
            "posreals",
            "stdsimplex(3)",
            "Dirichlet([h,3.,4.])",
            "Categorical0(t)",
            "integers",
            (0, 2),
        ),
        (
            "posintegers",
            "stdsimplex(3)",
            "Dirichlet([real(h),3.,4.])",
            "Multinomial(h,t)",
            "cartpow(integers,3)",
            ((2, 0, 0), (0, 1, 1)),
        ),
    ],
    ids=[
        "poisson",
        "normal-mean",
        "normal-variance",
        "categorical",
        "categorical0",
        "multinomial",
    ],
)
def test_prepared_evidence_score_has_fixed_size_summaries(
    hyperparameter: str,
    latent: str,
    prior: str,
    law: str,
    cell: str,
    events: tuple[int | float | tuple[int, int, int], ...],
) -> None:
    layouts: list[tuple[tuple[tuple[int, ...], ...], int]] = []
    with jax.enable_x64():
        for size in (31, 257):
            query = evidence_query(size, hyperparameter, latent, prior, law, cell)
            preparation, online, names = query.prepare_likelihood("y")
            score = online.compile(dtype="float64", autodiff=False)
            fields = score.schema["inputs"]
            assert names
            assert [field["name"] for field in fields] == ["h", *names]
            shapes = tuple(tuple(field["value"]["shape"]) for field in fields[1:])
            layouts.append((shapes, score.stats()["total"]))
            assert not re.search(rf"tensor<(?:\d+x)*{size}x", score.stablehlo)

            if size == 31:
                prepare = preparation.compile(
                    dtype="float64", autodiff=False, checks="raise"
                )
                assert [field["name"] for field in prepare.schema["inputs"]] == ["y"]
                data = np.take(
                    np.asarray(events), np.arange(size) % len(events), axis=0
                )
                summaries = summary_args(prepare(data))
                direct = query.compile(dtype="float64", autodiff=False)
                assert float(score(2, *summaries)) == pytest.approx(
                    float(direct(2, data)), rel=2e-12, abs=2e-11
                )
    assert layouts[0] == layouts[1]


def test_preparing_mutated_poisson_counts_recomputes_allocation_and_support() -> None:
    query = evidence_query(
        4, "posreals", "posreals", "Gamma(h,3)", "Poisson(t)", "integers"
    )
    preparation, online, _ = query.prepare_likelihood("y")
    with jax.enable_x64():
        prepare = preparation.compile(dtype="float64", autodiff=False, checks="raise")
        score = online.compile(dtype="float64", autodiff=False)
        data = np.array([0, 2, 0, 0], dtype=np.int64)
        original = summary_args(jax.block_until_ready(prepare(data)))
        data[:2] = [1, 1]
        split = summary_args(jax.block_until_ready(prepare(data)))
        data[:2] = [-1, 3]
        impossible = summary_args(prepare(data))

        # Both valid allocations have two events. The double count contributes 1/2!.
        for shape in (2.0, 5.0):
            expected = shape * math.log(3 / 7) + math.log(shape * (shape + 1) / 49)
            assert float(score(shape, *original)) == pytest.approx(
                expected - math.log(2), abs=2e-12
            )
            assert float(score(shape, *split)) == pytest.approx(expected, abs=2e-12)
            assert float(score(shape, *impossible)) == -math.inf


@pytest.mark.parametrize("rate", ["a", "exp(a)"])
def test_online_score_accepts_preparation_status(rate: str) -> None:
    query = flatppl(f"""
        a = elementof(reals)
        y = external(cartpow(integers, 4))
        inputs = (a, y)
        outputs = logdensityof(iid(Poisson({rate}), 4), y)
    """)
    preparation, online, names = query.prepare_likelihood("y")
    summary = preparation.compile(autodiff=False)([1, 2, 0, 3])
    score = online.compile()
    values, status = summary
    assert len(values) == len(names) and status == 0
    expected = query.compile(sufficient_statistics=False)(2.0, [1, 2, 0, 3])
    np.testing.assert_allclose(score(2.0, *summary), expected, rtol=2e-6)
    assert np.isnan(jax.jit(score)(2.0, values, 9))
    _, code = online.compile(checks="status")(2.0, values, 9)
    assert code == 9


def test_preparation_status_survives_binding_and_normal_coordinates() -> None:
    query = flatppl("""
        m = elementof(reals)
        u = elementof(reals)
        b = external(reals)
        y = external(cartpow(integers, 8))
        inputs = (m, u, b, y)
        prior = logdensityof(Normal(m, 0.5), u)
        outputs = prior + logdensityof(iid(Poisson(exp(u + b)), 8), y)
    """)
    preparation, online, _ = query.prepare_likelihood("y")
    data = [0, 1, 1, 1, 2, 2, 2, 3]
    prepared = preparation.compile(autodiff=False)(data)
    bound = online.set(b=0.3)
    m, u, z = 0.05, 0.25, 0.4
    expected = query.compile(sufficient_statistics=False)(m, u, 0.3, data)
    score = bound.compile()
    np.testing.assert_allclose(score(m, u, *prepared), expected, rtol=2e-6)
    assert np.isnan(score(m, u, prepared[0], 9))
    target = bound.compile_transformed(normal_coordinate="u", logdensity=True)
    np.testing.assert_allclose(
        target.score(m, z, *prepared), expected + math.log(0.5), rtol=2e-6
    )
    assert target.forward(m, z, *prepared) == pytest.approx(u)
    assert target.inverse(m, u, *prepared) == pytest.approx(z)
    assert target.log_jacobian(m, z, *prepared) == pytest.approx(math.log(0.5))
    with pytest.raises(checkify.JaxRuntimeError):
        target.score(m, z, prepared[0], 9)


@pytest.mark.parametrize(
    ("law", "domain"),
    [("Geometric(a)", "nonnegintegers"), ("Exponential(a)", "reals")],
)
def test_single_summary_with_and_without_status(law: str, domain: str) -> None:
    query = flatppl(f"""
        a = elementof(reals)
        y = external(cartpow({domain}, 8))
        inputs = (a, y)
        outputs = logdensityof(iid({law}, 8), y)
    """)
    prep, online, names = query.prepare_likelihood("y")
    assert len(names) == 1
    data = [1, 2] * 4
    summary = prep.compile(autodiff=False)(data)
    pair = prep.compile(autodiff=False, checks="status")(data)
    expected = query.compile(sufficient_statistics=False)(0.4, data)
    score = online.compile()
    np.testing.assert_allclose(score(0.4, summary), expected, rtol=2e-6)
    np.testing.assert_allclose(jax.jit(score)(0.4, *pair), expected, rtol=2e-6)
    _, code = online.compile(checks="status")(0.4, summary, 9)
    assert code == 9


def test_bound_score_does_not_consume_a_summary_as_a_status() -> None:
    query = flatppl("""
        a = elementof(reals)
        b = external(reals)
        y = external(cartpow(nonnegintegers, 8))
        inputs = (a, b, y)
        outputs = logdensityof(iid(Geometric(invlogit(a + b)), 8), y)
    """)
    preparation, online, _ = query.prepare_likelihood("y")
    a, b = 0.2, 0.3
    score = online.set(b=b).compile()
    prepare = preparation.compile(autodiff=False)
    pair = preparation.compile(autodiff=False, checks="status")
    for data in ([0] * 8, [1] * 8):
        summary = prepare(data)
        expected = -8 * np.logaddexp(0, -a - b) - sum(data) * np.logaddexp(0, a + b)
        for call in (score, jax.jit(score)):
            np.testing.assert_allclose(call(a, summary), expected, rtol=2e-6)
            np.testing.assert_allclose(call(a, *pair(data)), expected, rtol=2e-6)
            with pytest.raises(TypeError, match="expected 2 inputs, got 3"):
                call(a, b, summary)


@pytest.mark.parametrize("domain,b", [("integers", 1), ("reals", 0.3)])
def test_prepared_count_and_status_are_distinct(domain: str, b: int | float) -> None:
    query = flatppl(f"""
        a = elementof(reals)
        b = external({domain})
        y = external(cartpow(booleans, 8))
        inputs = (a, b, y)
        outputs = logdensityof(iid(Bernoulli(invlogit(a + b)), 8), y)
    """)
    prep, online, _ = query.prepare_likelihood("y")
    prepare = prep.compile(autodiff=False)
    pair = prep.compile(autodiff=False, checks="status")
    bound = online.set(b=b)
    score = bound.compile()
    report = bound.compile(checks="status")
    for data in ([False] * 8, [True] * 3 + [False] * 5):
        summary = prepare(data)
        (count,) = summary
        expected = sum(data) * (0.2 + b) - 8 * np.logaddexp(0, 0.2 + b)
        for call in (score, jax.jit(score)):
            for args in [(summary,), (count,), pair(data), (summary, 0)]:
                np.testing.assert_allclose(call(0.2, *args), expected, rtol=2e-6)
            for extra in (1, np.int32(1), summary):
                with pytest.raises(TypeError, match="expected 2 inputs, got 3"):
                    call(0.2, extra, summary)
            with pytest.raises(TypeError, match="expected 2 inputs, got 3"):
                call(0.2, 1, count)
        assert report(0.2, summary, 9)[1] == 9
        with pytest.raises(TypeError, match="expected 2 inputs, got 3"):
            report(0.2, 1, summary)


def test_preparation_failure_masks_real_fields_and_preserves_status() -> None:
    query = flatppl("""
        p = elementof(reals)
        y = external(cartpow(integers, 6))
        lp = logdensityof(iid(Poisson(exp(p)), 6), y)
        inputs = (p, y)
        outputs = record(lp = lp, ok = p > 0.0)
    """)
    preparation, online, _ = query.prepare_likelihood("y")
    summary = preparation.compile(autodiff=False)([1, 1, 1, 2, 3, 3])
    score = jax.jit(online.compile())
    valid, code = score(0.5, *summary)
    assert code == 0 and valid["ok"]
    expected = 5.5 - 6 * math.exp(0.5) - math.log(72)
    assert float(valid["lp"]) == pytest.approx(expected, abs=1e-6)
    invalid, code = score(0.5, summary[0], 9)
    assert code == 9 and np.isnan(invalid["lp"])
