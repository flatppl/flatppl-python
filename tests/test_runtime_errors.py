"""Device checks survive JAX transforms without accepting invalid query values."""

from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from flatppl import flatppl


def test_checked_indices_preserve_values_and_gradients():
    function = flatppl("""
        w = external(cartpow(reals, 3))
        k = external(integers)
        inputs = (w, k)
        outputs = get(w, k)
    """).compile()
    point = jnp.array([2.0, 4.0, 8.0], dtype=jnp.float32)
    checked = jax.jit(checkify.checkify(jax.value_and_grad(function)))
    error, (value, gradient) = checked(point, jnp.int32(2))
    error.throw()
    np.testing.assert_array_equal(value, 4.0)
    np.testing.assert_array_equal(gradient, [0.0, 1.0, 0.0])
    for index in (0, 4, np.iinfo(np.int32).min):
        error, _ = checked(point, jnp.int32(index))
        with pytest.raises(checkify.JaxRuntimeError, match="index out of range"):
            error.throw()
    with pytest.raises(checkify.JaxRuntimeError, match="index out of range"):
        function(point, jnp.int32(4))


def test_nested_maps_report_the_failing_lane():
    function = flatppl("""
        w = external(cartpow(reals, 3))
        k = external(integers)
        inputs = (w, k)
        outputs = record(value = get0(w, k), hot = onehot(k + 1, 3),
                         flag = get0([false, true, false], k), count = get0([3, 5, 7], k))
    """).compile()
    inner = jax.vmap(checkify.checkify(function), in_axes=(None, 0))
    mapped = jax.jit(jax.vmap(inner, in_axes=(None, 0)))
    point = jnp.array([2.0, 4.0, 8.0], dtype=jnp.float32)
    error, value = mapped(point, jnp.array([[0, 2], [1, 0]], dtype=jnp.int32))
    error.throw()
    np.testing.assert_array_equal(value["value"], [[2, 8], [4, 2]])
    np.testing.assert_array_equal(value["flag"], [[False, False], [True, False]])
    np.testing.assert_array_equal(value["count"], [[3, 7], [5, 3]])
    np.testing.assert_array_equal(value["hot"][1, 0], [0, 1, 0])
    error, _ = mapped(point, jnp.array([[0, 2], [-1, 0]], dtype=jnp.int32))
    assert "at mapped index 1, 0" in error.get()
    for shape in ((0, 2), (2, 0)):
        empty = jax.jit(
            checkify.checkify(
                jax.vmap(jax.vmap(function, in_axes=(None, 0)), in_axes=(None, 0))
            )
        )
        error, value = empty(point, jnp.empty(shape, dtype=jnp.int32))
        error.throw()
        assert value["value"].shape == shape


@pytest.mark.parametrize("dtype,bits", [("float32", 32), ("float64", 64)])
def test_integer_conversion_checks_the_selected_width(dtype: str, bits: int):
    with jax.enable_x64():
        function = flatppl("""
            x = external(reals)
            inputs = x
            outputs = integer(round(x))
        """).compile(dtype=dtype)
        checked = jax.jit(checkify.checkify(function))
        limit = float(2 ** (bits - 1))
        high = np.nextafter(np.array(limit, dtype=dtype), np.array(0, dtype=dtype))
        for value in (-limit, high, 2.0):
            error, result = checked(jnp.asarray(value, dtype=dtype))
            error.throw()
            assert int(result) == int(value)
        for value in (limit, -np.inf, np.inf, np.nan):
            error, _ = checked(jnp.asarray(value, dtype=dtype))
            with pytest.raises(checkify.JaxRuntimeError, match="target width"):
                error.throw()


def test_scan_retains_errors_from_executed_steps():
    function = flatppl("""
        ks = external(cartpow(integers, 2))
        step(s, k) = s + get([10.0, 20.0], k)
        inputs = ks
        outputs = scan(step, 0.0, ks)
    """).compile()
    checked = jax.jit(checkify.checkify(function))
    error, result = checked(jnp.array([1, 2], dtype=jnp.int32))
    error.throw()
    np.testing.assert_array_equal(result, [10, 30])
    error, _ = checked(jnp.array([1, 3], dtype=jnp.int32))
    with pytest.raises(checkify.JaxRuntimeError, match="index out of range"):
        error.throw()


def test_negative_infinite_density_is_not_a_runtime_error():
    function = flatppl("""
        x = external(reals)
        inputs = x
        outputs = logdensityof(Uniform(interval(0.0, 1.0)), x)
    """).compile()
    assert "runtime_status" not in function.schema
    assert np.isneginf(jax.jit(function)(jnp.float32(2)))


def test_checked_queries_keep_compiler_options_and_higher_derivatives():
    query = flatppl("""
        x = elementof(reals)
        inputs = x
        score = -0.5 * get([1.0, 2.0, 3.0], integer(round(x))) * x*x
        outputs = score
    """)
    for function in (
        query.compile(),
        query.compile(optimize_forward=True),
        query.compile(autodiff=False),
    ):
        error, value = jax.jit(checkify.checkify(function))(jnp.float32(2))
        error.throw()
        assert value == -4
    function = query.compile()
    error, second = jax.jit(checkify.checkify(jax.grad(jax.grad(function))))(
        jnp.float32(2)
    )
    error.throw()
    assert second == -2
    gradient_query = query.query("score", gradient=True).compile()
    error, (value, derivative) = jax.jit(checkify.checkify(gradient_query))(
        {"x": jnp.float32(2)}
    )
    error.throw()
    assert value == -4
    assert derivative["x"] == -4


def test_checked_transformed_density_keeps_its_jacobian():
    function = (
        flatppl("""
        x = elementof(posreals)
        inputs = x
        outputs = -0.5 * get([1.0, 2.0, 3.0], integer(round(x))) * x*x
    """)
        .compile_transformed(logdensity=True)
        .unconstrained
    )
    checked = jax.jit(checkify.checkify(jax.value_and_grad(function)))
    error, (value, gradient) = checked(jnp.log(jnp.float32(2)))
    error.throw()
    np.testing.assert_allclose(value, -4 + np.log(2), rtol=2e-6)
    np.testing.assert_allclose(gradient, -7, rtol=2e-6)
    error, _ = checked(jnp.log(jnp.float32(4)))
    with pytest.raises(checkify.JaxRuntimeError, match="index out of range"):
        error.throw()


def test_source_gradient_keeps_the_transformed_mixture_status():
    query = flatppl("""
        s = elementof(posreals)
        m = normalize(superpose(Normal(0, s), Normal(0, 1)))
        inputs = s
        outputs = logdensityof(iid(m, 3), [0.0, 0.0, 0.0])
    """)
    score = query.compile_transformed(logdensity=True, autodiff="source").unconstrained
    evaluate = jax.jit(jax.vmap(jax.value_and_grad(score)))
    values, slopes = evaluate(jnp.array([0.0, -1000.0], dtype=jnp.float32))
    # At s = 1 each observation has log-scale derivative -1/2.
    # The log Jacobian adds one to the slope. A rejected chart has zero slope.
    np.testing.assert_allclose(values, [-1.5 * np.log(2 * np.pi), -np.inf], rtol=2e-6)
    np.testing.assert_allclose(slopes, [-0.5, 0.0], atol=2e-6)


def test_source_gradient_keeps_parameter_checks_alongside_index_checks():
    query = flatppl("""
        a = elementof(reals)
        k = external(integers)
        s = exp(a)
        m = normalize(superpose(Normal(0, s), Normal(0, 1)))
        inputs = (a, k)
        outputs = logdensityof(iid(m, 3), [0.0, 0.0, 0.0]) + get([1.0, 2.0], k)
    """)
    strict = query.compile(autodiff="source", checks="raise")
    checked = jax.jit(checkify.checkify(jax.value_and_grad(strict)))
    # The density sees the underflowed scale, even when the derivative
    # simplifies the parameter check using the range of exp.
    error, _ = checked(jnp.float32(-1000), jnp.int32(1))
    with pytest.raises(
        checkify.JaxRuntimeError, match="outside its declared value set"
    ):
        error.throw()
    error, _ = checked(jnp.float32(0), jnp.int32(3))
    with pytest.raises(checkify.JaxRuntimeError, match="index out of range"):
        error.throw()


def test_order_statistics_preserve_values_and_gradients_and_check_probability():
    function = flatppl("""
        xs = external(cartpow(reals, 3))
        p = external(reals)
        inputs = (xs, p)
        outputs = median(xs) + quantile(xs, p)
    """).compile()
    checked = jax.jit(checkify.checkify(jax.value_and_grad(function, argnums=(0, 1))))
    point = jnp.array([8.0, 2.0, 4.0])
    error, (value, (dx, dp)) = checked(point, jnp.float32(0.25))
    error.throw()
    assert value == 7
    np.testing.assert_array_equal(dx, [0.0, 0.5, 1.5])
    assert dp == 4
    error, (value, _) = checked(point, jnp.float32(np.nan))
    error.throw()
    assert np.isnan(value)
    for probability in (-0.1, 1.1, np.inf):
        error, _ = checked(point, jnp.float32(probability))
        with pytest.raises(checkify.JaxRuntimeError, match="quantile probability"):
            error.throw()


@pytest.mark.parametrize("target,n", [("cpu", 2), ("gpu", 8)])
def test_linear_solve_preserves_values_and_gradients_and_checks_singularity(
    target: Literal["cpu", "gpu"], n: int
):
    function = flatppl(f"""
        A = external(cartpow(reals, [{n}, {n}]))
        b = external(cartpow(reals, {n}))
        inputs = (A, b)
        outputs = sum(linsolve(A, b))
    """).compile(target=target)
    checked = jax.jit(checkify.checkify(jax.value_and_grad(function, argnums=1)))
    matrix = np.eye(n, dtype=np.float32)
    matrix[:2, :2] = [[2, 1], [1, 3]]
    right = np.zeros(n, dtype=np.float32)
    right[:2] = [5, 7]
    error, (value, gradient) = checked(matrix, right)
    error.throw()
    np.testing.assert_allclose(value, 3.4, rtol=2e-6)
    np.testing.assert_allclose(gradient, np.r_[0.4, 0.2, np.ones(n - 2)], rtol=2e-6)
    for block in ([[1, 2], [2, 4]], [[np.inf, 1], [1, 3]]):
        matrix[:2, :2] = block
        error, _ = checked(matrix, right)
        with pytest.raises(checkify.JaxRuntimeError, match="nonsingular matrix"):
            error.throw()


def test_inverse_uniform_transport_checks_probability_and_keeps_endpoints():
    function = flatppl("""
        u = external(reals)
        inputs = u
        outputs = builtin_fromuniform(Exponential, record(rate = 2), u)
    """).compile()
    checked = jax.jit(checkify.checkify(jax.value_and_grad(function)))
    error, (value, gradient) = checked(jnp.float32(0.5))
    error.throw()
    np.testing.assert_allclose(value, np.log(2) / 2, rtol=2e-6)
    assert gradient == 1
    assert function(jnp.float32(0)) == 0
    assert np.isposinf(function(jnp.float32(1)))
    for probability in (-0.1, 1.1, np.nan):
        error, _ = checked(jnp.float32(probability))
        with pytest.raises(checkify.JaxRuntimeError, match="uniform variate"):
            error.throw()


@pytest.mark.parametrize("byte_seed", [False, True])
def test_rnginit_checks_seed_range_and_preserves_integer_byte_equivalence(
    byte_seed: bool,
):
    with jax.enable_x64():
        domain = "cartpow(integers, 8)" if byte_seed else "integers"
        function = flatppl(f"""
            seed = external({domain})
            inputs = seed
            outputs = rnginit(seed)
        """).compile(autodiff=False)
        reference = flatppl("outputs = rnginit(1)").compile(autodiff=False)
        checked = jax.jit(checkify.checkify(function))
        valid = [1, 0, 0, 0, 0, 0, 0, 0] if byte_seed else 1
        error, result = checked(jnp.asarray(valid, dtype=jnp.int32))
        error.throw()
        np.testing.assert_array_equal(result, reference())
        invalid = (
            [[256, 0, 0, 0, 0, 0, 0, 0], [-1, 0, 0, 0, 0, 0, 0, 0]]
            if byte_seed
            else [-1]
        )
        for seed in invalid:
            error, _ = checked(jnp.asarray(seed, dtype=jnp.int32))
            with pytest.raises(checkify.JaxRuntimeError, match="RNG seed"):
                error.throw()


@pytest.mark.parametrize("lanes", ["", ", 4"], ids=["single", "iid"])
def test_mixture_sampling_checks_its_weights(lanes: str):
    law = "normalize(ksuperpose(Normal, w, mu = [-3.0, 3.0], sigma = 1.0))"
    law = f"iid({law}{lanes})" if lanes else law
    with jax.enable_x64():
        function = flatppl(f"""
            w = external(cartpow(reals, 2))
            state = rnginit(0)
            inputs = (state, w)
            outputs = rand({law}, state)
        """).compile(autodiff=False, checks="raise")
        checked = jax.jit(checkify.checkify(function))
        state = jnp.array([1729, 0], dtype=jnp.uint64)
        error, (value, _) = checked(state, jnp.array([0.0, 1.0], dtype=jnp.float32))
        error.throw()
        # A zero weight never selects its component.
        assert np.all(np.asarray(value) > 0)
        for weights in ([0.0, 0.0], [-1.0, 2.0], [1.0, np.inf], [np.nan, 1.0]):
            error, _ = checked(state, jnp.array(weights, dtype=jnp.float32))
            # Normalized weights are Categorical probabilities: a negative or
            # infinite one is outside stdsimplex(n), a zero total is status 7.
            with pytest.raises(
                checkify.JaxRuntimeError,
                match=r"categorical probabilities|outside its declared value set",
            ):
                error.throw()


def test_parameters_outside_their_sets_give_nan_by_default():
    # Spec §08 declares sigma = elementof(posreals). By default a call outside the
    # set returns NaN in the graph, so plain jax.jit needs no checkify.
    query = flatppl("""
        mu = external(reals)
        sigma = external(reals)
        x = external(reals)
        inputs = (mu, sigma, x)
        outputs = logdensityof(Normal(mu, sigma), x)
    """)
    function = query.compile()
    assert function.schema["runtime_status"]["codes"] == (9,)
    value_and_grad = jax.jit(jax.value_and_grad(function, argnums=(0, 1)))
    value, (d_mu, d_sigma) = value_and_grad(
        jnp.float32(0.3), jnp.float32(1.2), jnp.float32(0.7)
    )
    # Independent closed form and its derivatives in mu and sigma.
    z = (0.7 - 0.3) / 1.2
    np.testing.assert_allclose(
        value, -np.log(1.2) - 0.5 * np.log(2 * np.pi) - 0.5 * z * z, rtol=1e-6
    )
    np.testing.assert_allclose(d_mu, z / 1.2, rtol=1e-5)
    np.testing.assert_allclose(d_sigma, (z * z - 1) / 1.2, rtol=1e-5)
    for sigma in (0.0, -1.0):
        value, (d_mu, d_sigma) = value_and_grad(
            jnp.float32(0.3), jnp.float32(sigma), jnp.float32(0.7)
        )
        assert np.isnan(value)
        assert np.isnan(d_mu) and np.isnan(d_sigma)
    mapped = jax.jit(jax.vmap(function, in_axes=(None, 0, None)))
    values = mapped(
        jnp.float32(0.3), jnp.array([1.2, -1.0], jnp.float32), jnp.float32(0.7)
    )
    assert np.isfinite(values[0]) and np.isnan(values[1])
    strict = jax.jit(checkify.checkify(query.compile(checks="raise")))
    error, _ = strict(jnp.float32(0.3), jnp.float32(-1.0), jnp.float32(0.7))
    with pytest.raises(
        checkify.JaxRuntimeError, match="outside its declared value set"
    ):
        error.throw()
    assert np.isnan(query.compile()(0.3, -1.0, 0.7))


@pytest.mark.parametrize("output", ["ifelse(flag, 5, 6)", "flag", "(score, flag)"])
def test_discrete_outputs_carry_the_parameter_status_by_default(output: str):
    query = flatppl(f"""
        sigma = external(reals)
        inputs = sigma
        score = logdensityof(Normal(0.0, sigma), 0.0)
        flag = score < 0.0
        outputs = {output}
    """)
    function = query.compile()
    assert function.schema["runtime_status"]["codes"] == (9,)
    assert function.returns_status
    _, failure = function(-1.0)
    assert int(failure) == 9
    points = jnp.array([1.0, -1.0, 2.0], dtype=jnp.float32)
    strict = query.compile(checks="raise")
    error, _ = jax.jit(jax.vmap(checkify.checkify(strict)))(points)
    assert "at mapped index 1" in error.get()
    for mode in ("nan", "status"):
        value, code = jax.jit(jax.vmap(query.compile(checks=mode)))(points)
        np.testing.assert_array_equal(code, [0, 9, 0])
        for i in (0, 2):
            jax.tree.map(
                np.testing.assert_array_equal,
                jax.tree.map(lambda x: x[i], value),
                strict(points[i]),
            )


def test_other_checks_still_raise_by_default():
    function = flatppl("""
        sigma = external(reals)
        k = external(integers)
        w = external(cartpow(reals, 3))
        inputs = (sigma, k, w)
        outputs = logdensityof(Normal(0.0, sigma), get(w, k))
    """).compile()
    assert function.schema["runtime_status"]["codes"] == (1, 9)
    checked = jax.jit(checkify.checkify(function))
    point = jnp.array([0.1, 0.2, 0.3], dtype=jnp.float32)
    error, value = checked(jnp.float32(-1.0), jnp.int32(2), point)
    error.throw()
    assert np.isnan(value)
    error, _ = checked(jnp.float32(1.0), jnp.int32(4), point)
    with pytest.raises(checkify.JaxRuntimeError, match="index out of range"):
        error.throw()


def test_bincounts_checks_that_input_edges_strictly_increase():
    function = flatppl("""
        edges = external(cartpow(reals, 3))
        x = external(cartpow(reals, 4))
        inputs = (edges, x)
        outputs = sum(bincounts(edges, x))
    """).compile(autodiff=False)
    assert 8 in function.schema["runtime_status"]["codes"]
    checked = jax.jit(checkify.checkify(function))
    x = jnp.array([0.5, 1.5, 2.0, 3.0], dtype=jnp.float32)
    error, count = checked(jnp.array([0.0, 1.0, 2.0], dtype=jnp.float32), x)
    error.throw()
    # The last bin is closed, so 2.0 counts and 3.0 does not.
    assert count == 3
    for edges in ([0.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0.0, np.nan, 2.0]):
        error, _ = checked(jnp.array(edges, dtype=jnp.float32), x)
        with pytest.raises(checkify.JaxRuntimeError, match="bin edges"):
            error.throw()
    with pytest.raises(checkify.JaxRuntimeError, match="bin edges"):
        function(jnp.array([0.0, 2.0, 1.0], dtype=jnp.float32), x)


def test_raise_mode_reports_parameters_outside_their_sets():
    # Spec §08 declares each parameter's value set, e.g. sigma = elementof(posreals).
    function = flatppl("""
        mu = external(reals)
        sigma = external(reals)
        x = external(reals)
        inputs = (mu, sigma, x)
        outputs = logdensityof(Normal(mu, sigma), x)
    """).compile(checks="raise")
    assert "runtime_status" in function.schema
    checked = jax.jit(checkify.checkify(jax.value_and_grad(function, argnums=(0, 1))))
    error, (value, (d_mu, d_sigma)) = checked(
        jnp.float32(0.3), jnp.float32(1.2), jnp.float32(0.7)
    )
    error.throw()
    # Independent closed form and its derivatives in mu and sigma.
    z = (0.7 - 0.3) / 1.2
    np.testing.assert_allclose(
        value, -np.log(1.2) - 0.5 * np.log(2 * np.pi) - 0.5 * z * z, rtol=1e-6
    )
    np.testing.assert_allclose(d_mu, z / 1.2, rtol=1e-5)
    np.testing.assert_allclose(d_sigma, (z * z - 1) / 1.2, rtol=1e-5)
    for sigma in (0.0, -1.0):
        error, _ = checked(jnp.float32(0.3), jnp.float32(sigma), jnp.float32(0.7))
        with pytest.raises(
            checkify.JaxRuntimeError, match="outside its declared value set"
        ):
            error.throw()
    # NaN propagates without an error.
    error, (value, _) = checked(jnp.float32(0.3), jnp.float32(np.nan), jnp.float32(0.7))
    error.throw()
    assert np.isnan(value)


@pytest.mark.parametrize(
    ("law", "variate", "valid", "invalid", "expected"),
    [
        ("Poisson(a)", "3", [2.5], [[-0.5]], 3 * np.log(2.5) - 2.5 - np.log(6)),
        ("Bernoulli(a)", "1", [0.25], [[1.5], [-0.25]], np.log(0.25)),
        (
            "Categorical(v)",
            "2",
            [0.2, 0.3, 0.5],
            [[0.5, 0.6, 0.1], [-0.2, 0.7, 0.5]],
            np.log(0.3),
        ),
    ],
    ids=["poisson", "bernoulli", "categorical"],
)
def test_vector_and_scalar_sets_match_oracles_and_raise(
    law: str,
    variate: str,
    valid: list[float],
    invalid: list[list[float]],
    expected: float,
):
    declaration = (
        "v = external(cartpow(reals, 3))" if "v" in law else "a = external(reals)"
    )
    name = "v" if "v" in law else "a"
    function = flatppl(f"""
        {declaration}
        inputs = {name}
        outputs = logdensityof({law}, {variate})
    """).compile(autodiff=False, checks="raise")
    checked = jax.jit(checkify.checkify(function))

    def point(values: list[float]) -> jax.Array:
        array = jnp.array(values, dtype=jnp.float32)
        return array if name == "v" else array[0]

    error, value = checked(point(valid))
    error.throw()
    np.testing.assert_allclose(value, expected, rtol=1e-6)
    for values in invalid:
        error, _ = checked(point(values))
        with pytest.raises(
            checkify.JaxRuntimeError, match="outside its declared value set"
        ):
            error.throw()
    default = jax.jit(
        flatppl(f"""
        {declaration}
        inputs = {name}
        outputs = logdensityof({law}, {variate})
    """).compile(autodiff=False)
    )
    np.testing.assert_allclose(default(point(valid)), expected, rtol=1e-6)
    for values in invalid:
        assert np.isnan(default(point(values)))


def test_transforms_that_guarantee_the_set_add_no_check():
    function = flatppl("""
        a = external(reals)
        x = external(reals)
        inputs = (a, x)
        outputs = logdensityof(Normal(0.0, exp(a)), x)
    """).compile()
    assert "runtime_status" not in function.schema


def test_random_walk_rejects_proposals_outside_a_parameter_set():
    import blackjax

    function = flatppl("""
        s = external(reals)
        inputs = s
        outputs = logdensityof(Normal(0.0, s), 0.3) + logdensityof(Normal(1.0, 1.0), s)
    """).compile()
    kernel = blackjax.additive_step_random_walk(
        function, blackjax.mcmc.random_walk.normal(jnp.float32(1.5))
    )
    state = kernel.init(jnp.float32(0.5))

    def step(state: Any, key: jax.Array) -> tuple[Any, Any]:
        state, info = kernel.step(key, state)
        return state, (state.position, info.acceptance_rate, info.is_accepted)

    keys = jax.random.split(jax.random.key(0), 400)
    _, (positions, rates, accepted) = jax.jit(lambda s: jax.lax.scan(step, s, keys))(
        state
    )
    # Every s > 0 has positive density, so only a NaN proposal (s <= 0) has a
    # zero acceptance probability.
    outside = np.asarray(rates) == 0
    assert outside.sum() > 0
    assert not np.any(np.asarray(accepted)[outside])
    assert np.all(np.asarray(positions) > 0)


@pytest.mark.parametrize("autodiff", [True, "source"])
def test_failed_parameter_masks_the_full_hessian(autodiff: Literal[True, "source"]):
    query = flatppl("""
        s = elementof(reals)
        x = elementof(reals)
        inputs = (s, x)
        outputs = logdensityof(Normal(0.0, s), x)
    """)
    point = jnp.float32(2), jnp.float32(1)
    for checks in ("nan", "raise"):
        score = query.compile(autodiff=autodiff, checks=checks)
        evaluate = jax.jit(checkify.checkify(jax.hessian(score, (0, 1))))
        error, hessian = evaluate(*point)
        error.throw()
        np.testing.assert_allclose(hessian, [[0.0625, 0.25], [0.25, -0.25]])
        error, hessian = evaluate(-point[0], point[1])
        if checks == "raise":
            with pytest.raises(checkify.JaxRuntimeError, match="outside"):
                error.throw()
        else:
            error.throw()
            assert np.isnan(hessian).all()


@pytest.mark.parametrize(
    "law", ["Normal(0.0, s)", "iid(Normal(0.0, s), 3)", "Poisson(s)"]
)
def test_plain_jit_of_draw_with_state(law: str):
    with jax.enable_x64():
        sample = flatppl(f"""
            s = external(reals)
            state = rnginit(0)
            inputs = (state, s)
            outputs = rand({law}, state)
        """).compile(autodiff=False)
        key = jnp.array([1729, 0], dtype=jnp.uint64)
        points = jnp.array([2.0, 3.0], dtype=jnp.float32)
        mapped = jax.jit(jax.vmap(sample, (None, 0)))
        results = mapped(key, points)
        for i, p in enumerate(points):
            expected = sample(key, p)
            jax.tree.map(
                np.testing.assert_array_equal, jax.jit(sample)(key, p), expected
            )
            jax.tree.map(
                np.testing.assert_array_equal,
                jax.tree.map(lambda x: x[i], results),
                expected,
            )


@pytest.mark.parametrize(
    "output", ["get(rand(Poisson(s), state), 1)", "rand(Poisson(s), state)"]
)
def test_discrete_jit_preserves_valid_checkified_lanes(output: str):
    with jax.enable_x64():
        query = flatppl(f"""
            s = external(reals)
            state = rnginit(0)
            inputs = (state, s)
            outputs = {output}
        """)
        draw = query.compile(autodiff=False)
        strict = query.compile(autodiff=False, checks="raise")
        key = jnp.array([1729, 0], dtype=jnp.uint64)
        points = jnp.array([2.0, -1.0, 3.0], dtype=jnp.float32)
        mapped = jax.jit(jax.vmap(checkify.checkify(strict), (None, 0)))
        error, samples = mapped(key, points)
        assert "at mapped index 1" in error.get()
        for i in [0, 2]:
            result, code = jax.jit(draw)(key, points[i])
            assert code == 0
            jax.tree.map(
                lambda batch, ref: np.testing.assert_array_equal(batch[i], ref),
                samples,
                result,
            )


def test_mapped_control_flow_can_use_a_discrete_query():
    query = flatppl("""
        s = external(reals)
        inputs = s
        outputs = (logdensityof(Normal(0.0, s), 0.3), s > 1.0)
    """).compile(autodiff=False)
    points = jnp.array([0.75, 1.25, 2.0], dtype=jnp.float32)

    def evaluate(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        def step(value: jax.Array) -> jax.Array:
            return jax.lax.cond(query(value)[0][1], lambda v: v - 1, lambda v: v, value)

        y = jax.lax.while_loop(lambda v: query(v)[0][1], step, x)
        return jax.lax.switch((x > 1).astype(jnp.int32), (query, query), y)

    ref = jax.vmap(query)(jnp.array([0.75, 0.25, 1.0], dtype=jnp.float32))
    result = jax.jit(jax.vmap(evaluate))(points)
    error, checked = jax.jit(jax.vmap(checkify.checkify(evaluate)))(points)
    error.throw()
    for actual in [checked, result]:
        jax.tree.map(np.testing.assert_array_equal, actual, ref)


@pytest.mark.parametrize(
    "output", ["lp", "lp < 0.0", "ifelse(lp < 0.0, 1, 2)", "(lp, s > 0.0)"]
)
def test_status_follows_the_selected_result(output: str):
    query = flatppl(f"""
        s = external(reals)
        inputs = s
        lp = logdensityof(Normal(0.0, s), 0.3)
        outputs = {output}
    """)
    report = query.compile(autodiff=False, checks="status")
    strict = query.compile(autodiff=False, checks="raise")
    default = query.compile(autodiff=False)
    points = jnp.array([1.0, -1.0, -1.0], dtype=jnp.float32)
    select = jnp.array([True, False, True])

    def choose(call: Any, active: jax.Array, s: jax.Array) -> Any:
        return jax.lax.cond(active, call, lambda x: call(-x), s)

    _, code = jax.jit(jax.vmap(lambda take, s: choose(report, take, s)))(select, points)
    np.testing.assert_array_equal(code, [0, 0, 9])
    errors, _ = jax.jit(
        jax.vmap(checkify.checkify(lambda take, s: choose(strict, take, s)))
    )(select, points)
    assert "at mapped index 2" in errors.get() and "index 1" not in errors.get()
    if default.returns_status:
        _, code = jax.jit(jax.vmap(lambda take, s: choose(default, take, s)))(
            select, points
        )
        np.testing.assert_array_equal(code, [0, 0, 9])

    def switch(active: jax.Array, s: jax.Array) -> Any:
        return jax.lax.switch(
            active.astype(jnp.int32), (lambda x: report(-x), report), s
        )

    _, switched = jax.jit(jax.vmap(switch))(select, points)
    np.testing.assert_array_equal(switched, code)

    def step(carry: Any, pair: Any) -> tuple[Any, Any]:
        return carry, choose(report, *pair)

    _, (_, scanned) = jax.jit(lambda: jax.lax.scan(step, (), (select, points)))()
    np.testing.assert_array_equal(scanned, code)

    def loops(n: int | jax.Array, s: jax.Array) -> Any:
        start = report(-s)
        counted = jax.lax.fori_loop(0, n, lambda i, c: report(s), start)
        _, bounded = jax.lax.while_loop(
            lambda t: t[0] < n, lambda t: (t[0] + 1, report(s)), (0, start)
        )
        return counted, bounded

    steps = jnp.array([0, 1, 0])
    for call in (loops, jax.jit(loops)):
        for _, status in call(0, points[1]):
            assert status == 0
    for _, status in jax.jit(jax.vmap(loops))(steps, -jnp.ones_like(points)):
        np.testing.assert_array_equal(status, [0, 9, 0])


def test_status_of_a_query_without_checks():
    query = flatppl("x = elementof(reals)\ninputs = x\noutputs = x + 1.0")
    result, status = jax.jit(query.compile(checks="status"))(jnp.float32(1.0))
    assert result == 2 and status == 0


@pytest.mark.parametrize("ad", [True, "source"])
def test_failed_mixed_query_masks_floating_derivatives_and_keeps_status(
    ad: bool | Literal["source"],
) -> None:
    query = flatppl("""
        s = elementof(reals)
        x = elementof(reals)
        inputs = (s,x)
        outputs = record(lp = logdensityof(Normal(0.0,s),x), ok = s > 0.0)
    """).compile(autodiff=ad)
    v = jnp.array([-1.0, 1.0])
    result, status = jax.jit(query)(*v)
    assert status == 9 and np.isnan(result["lp"])

    def score(p: jax.Array) -> jax.Array:
        return query(*p)[0]["lp"]

    assert np.isnan(jax.grad(score)(v)).all()
    assert np.isnan(jax.hessian(score)(v)).all()
    np.testing.assert_allclose(jax.grad(score)(-v), [0, 1])


def test_failed_mixed_draw_masks_sample_and_keeps_status():
    sample = flatppl("""
        s = elementof(reals)
        inputs = s
        y = get(rand(Normal(0.0, s), rnginit(0)), 1)
        outputs = record(y = y, big = s > 1.0)
    """).compile(autodiff=False)
    result, status = jax.jit(jax.vmap(sample))(jnp.array([2.0, -1.0]))
    np.testing.assert_array_equal(status, [0, 9])
    np.testing.assert_array_equal(np.isnan(result["y"]), [False, True])
