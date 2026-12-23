from unittest.mock import MagicMock, patch

import pytest

from scholarqa.rag.reranker.modal_engine import ModalReranker


class TestModalRerankerCredentials:
    """The Modal reranker is the default, so users without Modal credentials reach it."""

    @pytest.mark.parametrize(
        "env",
        [
            {},
            {"MODAL_TOKEN": "ak-test"},
            {"MODAL_TOKEN_SECRET": "as-test"},
            {"MODAL_TOKEN": "", "MODAL_TOKEN_SECRET": ""},
        ],
    )
    def test_missing_credentials_name_the_variables(self, monkeypatch, env):
        monkeypatch.delenv("MODAL_TOKEN", raising=False)
        monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)

        with patch("modal.Client.from_credentials"), patch(
            "modal.Function.from_name"
        ) as from_name:
            # What the Modal SDK raises on the first request without a token
            from_name.return_value.hydrate.side_effect = TypeError(
                "Invalid metadata value type, str expected: None"
            )
            reranker = ModalReranker(app_name="app", api_name="api")
            with pytest.raises(ValueError, match="MODAL_TOKEN and MODAL_TOKEN_SECRET"):
                reranker.get_scores("query", ["document"])

    def test_scores_returned_with_credentials(self, monkeypatch):
        monkeypatch.setenv("MODAL_TOKEN", "ak-test")
        monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test")
        fn = MagicMock()
        fn.remote.return_value = [0.5]

        with patch("modal.Client.from_credentials"), patch(
            "modal.Function.from_name", return_value=fn
        ):
            reranker = ModalReranker(app_name="app", api_name="api", gen_options={})
            assert reranker.get_scores("query", ["document"]) == [0.5]
