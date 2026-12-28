from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx

from .constants import RUNPOD_API_BASE_URL, RUNPOD_PROXY_TEMPLATE


class RunpodAPI:
    def __init__(self, api_key: str, timeout: float = 30.0) -> None:
        self._client = httpx.Client(
            base_url=RUNPOD_API_BASE_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "RunpodAPI":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request(self, method: str, path: str, *, expected_status: int = 200, **kwargs: Any) -> Any:
        response = self._client.request(method, path, **kwargs)
        if response.is_error:
            detail = response.text.strip()
            message = f"{response.status_code} error for {method} {path}"
            if detail:
                message = f"{message}: {detail}"
            raise httpx.HTTPStatusError(message, request=response.request, response=response)
        if response.status_code != expected_status:
            raise RuntimeError(f"Unexpected Runpod response for {method} {path}: {response.status_code}")
        if expected_status == 204:
            if response.content:
                raise RuntimeError("Runpod DELETE returned an unexpected response body; retain local state.")
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise RuntimeError(f"Runpod returned invalid JSON for {method} {path}") from exc

    @staticmethod
    def _pod(value: Any, expected_id: str | None = None) -> dict[str, Any]:
        if (not isinstance(value, dict)
                or not all(isinstance(value.get(key), str) and value[key].strip() for key in ("id", "name", "status"))
                or value["status"] not in {"PROVISIONING", "STARTING", "RUNNING", "EXITED", "ERROR", "TERMINATED"}
                or (expected_id is not None and value["id"] != expected_id)):
            raise RuntimeError("Runpod returned an invalid or mismatched Pod; retain local state.")
        return value

    def list_pods(self) -> list[dict[str, Any]]:
        pods: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        seen_cursors: set[str] = set()
        cursor: str | None = None
        while True:
            page = self._request("GET", "/pods", params={"cursor": cursor} if cursor else {})
            if not isinstance(page, dict) or not isinstance(page.get("pods"), list):
                raise RuntimeError("Runpod returned an invalid Pod list; inventory is incomplete.")
            pagination = page.get("pagination")
            if (not isinstance(pagination, dict) or type(pagination.get("hasNextPage")) is not bool
                    or "nextCursor" not in pagination):
                raise RuntimeError("Runpod returned invalid pagination; inventory is incomplete.")
            for item in page["pods"]:
                item = self._pod(item)
                if item["id"] in seen_ids:
                    raise RuntimeError("Runpod repeated a Pod in pagination; inventory is incomplete.")
                seen_ids.add(item["id"])
                pods.append(item)
            cursor = pagination["nextCursor"]
            if not pagination["hasNextPage"]:
                if cursor is not None:
                    raise RuntimeError("Runpod returned contradictory pagination; inventory is incomplete.")
                return pods
            if not isinstance(cursor, str) or not cursor.strip() or cursor in seen_cursors:
                raise RuntimeError("Runpod returned a missing or repeated cursor; inventory is incomplete.")
            seen_cursors.add(cursor)

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        return self._pod(self._request("GET", f"/pods/{pod_id}"), pod_id)

    def create_pod(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._pod(self._request("POST", "/pods", expected_status=201, json=payload))

    def stop_pod(self, pod_id: str) -> dict[str, Any]:
        return self._pod(self._request("POST", f"/pods/{pod_id}/action", json={"action": "stop"}), pod_id)

    def start_pod(self, pod_id: str) -> dict[str, Any]:
        return self._pod(self._request("POST", f"/pods/{pod_id}/action", json={"action": "start"}), pod_id)

    def delete_pod(self, pod_id: str) -> None:
        # A failed/ambiguous delete must propagate before commands clear local state.
        self._request("DELETE", f"/pods/{pod_id}", expected_status=204)

    def list_container_registry_auths(self) -> list[dict[str, Any]]:
        result = self._request("GET", "/registries")
        if not isinstance(result, dict) or not isinstance(result.get("registries"), list):
            raise RuntimeError("Runpod returned an invalid registry list.")
        return result["registries"]

    def get_container_registry_auth(self, auth_id: str) -> dict[str, Any]:
        result = self._request("GET", f"/registries/{auth_id}")
        if not isinstance(result, dict) or result.get("id") != auth_id:
            raise RuntimeError("Runpod returned an invalid or mismatched registry.")
        return result


def pod_matches_prefix(pod: dict[str, Any], prefix: str) -> bool:
    name = (pod.get("name") or "").strip()
    return bool(name) and name.startswith(prefix)


def pod_proxy_url(pod_id: str, port: int = 8000) -> str:
    return RUNPOD_PROXY_TEMPLATE.format(pod_id=pod_id, port=port)


def pod_state_snapshot(pod: dict[str, Any], proxy_port: int = 8000) -> dict[str, Any]:
    pod_id = pod["id"]
    return {
        "pod_id": pod_id,
        "name": pod.get("name"),
        "desired_status": pod.get("status"),
        "cost_per_hr": pod.get("cost"),
        "gpu_display_name": (pod.get("gpu") or {}).get("id"),
        "public_ip": (((pod.get("ssh") or {}).get("direct") or {}).get("host")),
        "proxy_base_url": pod_proxy_url(pod_id, port=proxy_port),
        "updated_at": datetime.now(UTC).isoformat(),
    }
