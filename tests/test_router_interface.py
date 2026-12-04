"""Tests that the app depends on the Router interface, not a specific router."""

from fastapi.testclient import TestClient

from inferx.app import app, get_router
from inferx.router import RouteDecision
from inferx.schemas import ChatCompletionRequest


class AlwaysLargeRouter:
    """A minimal router that inherits nothing: it only has a route() method."""

    def __init__(self) -> None:
        self.seen: list[ChatCompletionRequest] = []

    def route(self, request: ChatCompletionRequest) -> RouteDecision:
        self.seen.append(request)
        return RouteDecision(backend="mock-large", reason="requested")


def test_app_uses_whatever_router_it_is_given(client: TestClient) -> None:
    router = AlwaysLargeRouter()
    app.dependency_overrides[get_router] = lambda: router

    # A short prompt, which the length router would send to mock-small.
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert response.headers["X-InferX-Backend"] == "mock-large"
    assert len(router.seen) == 1
    assert router.seen[0].messages[0].content == "hi"
