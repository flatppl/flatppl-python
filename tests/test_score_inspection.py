import numpy as np
import pytest

from flatppl import flatppl
from flatppl.inspection import Inspector

SOURCE = """theta ~ Normal(0.0, 2.0)
twice = 2.0 * theta
y ~ iid(Normal(theta, 1.0), 2)
K = kernelof(y, theta)
obs = [1.0, 3.0]
L = likelihoodof(K, obs)
P = lawof(record(theta = theta))
post = bayesupdate(L, P)
exp_theta=exp(theta)
square=theta^2
"""


def test_exact_normal_and_weighted_joint_anchor():
    inspector = Inspector(
        flatppl(SOURCE),
        "post",
        analysis={
            "labels": {"obs": "Data"},
            "groups": {
                "A": [{"binding": "obs", "rows": [1]}],
                "B": [{"binding": "obs", "rows": [1, 2]}],
            },
        },
    )
    scan = inspector.scan(
        "theta",
        draws={"theta": [1.0, 0.0, 2.0]},
        weights=[0.1, 0.8, 0.1],
        grid=[0, 1, 2],
    )
    assert scan.index == 1
    assert scan.prior and scan.likelihood
    np.testing.assert_allclose(scan.prior.delta, [0, -0.125, -0.5], atol=1e-10)
    np.testing.assert_allclose(scan.likelihood.delta, [0, 3, 4], atol=1e-10)
    np.testing.assert_allclose(scan.total.slope, [4, 1.75, -0.5], atol=1e-10)
    np.testing.assert_allclose(scan.total.curvature, -2.25, atol=1e-10)
    assert [t.row for t in scan.ranked("B")] == [2, 1]
    row = scan.ranked("A")[0]
    assert (row.label, row.groups, row.line) == ("Data", ("A", "B"), 5)
    np.testing.assert_allclose(
        sum(t.trace.delta for t in scan.terms), scan.total.delta, atol=1e-10
    )


def test_generated_density_and_fold():
    inspector = Inspector(flatppl(SOURCE), "post")
    scan = inspector.scan("exp_theta", point={"theta": 0.0}, grid=[-1, 0, 1])
    np.testing.assert_allclose(scan.x, np.exp([-1, 0, 1]))
    assert scan.transformed and scan.prior
    np.testing.assert_allclose(scan.prior.delta, [0.875, 0, -1.125], atol=1e-8)
    folded = inspector.scan("square", point={"theta": 0.0}, grid=[-1, 0, 1])
    assert not folded.transformed
    np.testing.assert_equal(folded.x, folded.grid)


def test_seeded_prior_and_correlated_block():
    inspector = Inspector(
        flatppl("""theta ~ Normal(0.0, 2.0)
twice = 2.0 * theta
y ~ MvNormal(mu = [theta, theta], cov = rowstack([[1.0, 0.3], [0.3, 1.0]]))
K = kernelof(y, theta)
obs = [1.0, 3.0]
L = likelihoodof(K, obs)
P = lawof(record(theta = theta))
post = bayesupdate(L, P)
"""),
        "post",
    )
    a = inspector.scan("theta", seed=3)
    b = inspector.scan("theta", seed=3)
    assert a.sample == "Prior"
    np.testing.assert_equal(a.values, b.values)
    assert len(a.ranked()) == 1
    assert a.ranked()[0].row is None
    with pytest.raises(ValueError, match="increasing"):
        inspector.scan("theta", point={"theta": 0.0}, grid=[1, 0])
