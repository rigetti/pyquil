from types import SimpleNamespace

import pytest

from pyquil.quantum_processor.transformers.qcs_isa_to_compiler_isa import (
    QCSISAParseError,
    qcs_isa_to_compiler_isa,
)


def _isa(node_ids: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        architecture=SimpleNamespace(
            nodes=[SimpleNamespace(node_id=0), SimpleNamespace(node_id=1)],
            edges=[SimpleNamespace(node_ids=[0, 1])],
        ),
        instructions=[
            SimpleNamespace(
                name="CZ",
                node_count=2,
                sites=[SimpleNamespace(node_ids=node_ids, characteristics=[])],
            )
        ],
        benchmarks=[],
    )


@pytest.mark.parametrize("node_ids", [[0, 1, 0], [0, 1, 1]])
def test_two_qubit_operation_rejects_extra_site_nodes(node_ids: list[int]) -> None:
    with pytest.raises(QCSISAParseError, match="node count 2, but site has 3 node_ids"):
        qcs_isa_to_compiler_isa(_isa(node_ids))


def test_two_qubit_operation_accepts_valid_site() -> None:
    compiler_isa = qcs_isa_to_compiler_isa(_isa([0, 1]))
    assert len(compiler_isa.edges) == 1
