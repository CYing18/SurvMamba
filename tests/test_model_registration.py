"""Regression test for pathway encoder parameter registration."""

from survmamba.model import SurvMamba


def test_pathway_encoders_are_registered_in_state_dict() -> None:
    model = SurvMamba(
        input_size=4,
        num_classes=2,
        num_pathway_in_function=[[2, 3], [4]],
        embed_dim=8,
        depth=1,
    )

    state_dict = model.state_dict()
    assert "pathway_linear_layers.0.0.1.weight" in state_dict
    assert "pathway_linear_layers.0.1.1.weight" in state_dict
    assert "pathway_linear_layers.1.0.1.weight" in state_dict
    assert "pathway_linear_layers.0.0.3.weight" in state_dict
    assert "pathway_linear_layers.0.1.3.weight" in state_dict
    assert "pathway_linear_layers.1.0.3.weight" in state_dict
