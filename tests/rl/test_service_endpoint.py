"""Control-plane TLS must not turn HBox's plain HTTP task ports into HTTPS."""

import asyncio

import httpx
import pytest
from mini_agent import HarnessSpec

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import make_sandbox_client
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle, SandboxRuntimeConfig


@pytest.mark.parametrize(
    "platform,address,expected",
    [
        ("hbox", "100.98.1.2:9111", "http://100.98.1.2:9111"),
        ("dbox", "100.98.1.2:9111", "https://100.98.1.2:9111"),
        ("hbox", "https://task.example:9111", "https://task.example:9111"),
        ("hbox", "http://task.example:9111", "http://task.example:9111"),
        ("hbox", "control.example/brainbox/v1/proxy/9111", "https://control.example/brainbox/v1/proxy/9111"),
        ("hbox", "/brainbox/v1/proxy/9111", "https://control.example/brainbox/v1/proxy/9111"),
    ],
)
def test_service_address_keeps_business_and_control_protocols_separate(tmp_path, platform, address, expected):
    async def scenario():
        key = tmp_path / "key"
        key.write_text("external-key")
        client = make_sandbox_client(
            SandboxRuntimeConfig(
                platform=platform,
                endpoint="https://control.example/brainbox",
                project="test",
                credential_file=str(key),
                harness=HarnessSpec("mini_swe"),
            ),
            "service-test",
        )

        def platform_response(request):
            assert request.method == "GET"
            assert str(request.url).startswith("https://control.example/brainbox/v1/sandboxes/owned/endpoints/9111")
            assert request.headers["OPEN-SANDBOX-API-KEY"] == "external-key"
            assert request.url.params.get("project") == ("test" if platform == "hbox" else None)
            return httpx.Response(200, json={"endpoint": address})

        # Only the external platform HTTP transport is substituted. Resolution,
        # project selection and the public client call use the production path.
        await client.http.aclose()
        client.http = httpx.AsyncClient(
            transport=httpx.MockTransport(platform_response), headers={"OPEN-SANDBOX-API-KEY": "external-key"}
        )
        try:
            endpoint = await client.resolve_endpoint(ResourceHandle("task-server", "owned"), 9111, timeout=2)
            assert endpoint == expected
        finally:
            await client.aclose()

    asyncio.run(scenario())
