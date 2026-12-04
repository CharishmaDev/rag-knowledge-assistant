import os

import httpx


class APIError(RuntimeError):
    pass


def request(method: str, path: str, token: str, **kwargs):
    try:
        response = httpx.request(method, os.getenv("BACKEND_URL", "http://127.0.0.1:8010") + path,
                                 headers={"X-Session-Token": token}, timeout=300, **kwargs)
        if response.is_error:
            detail = response.json().get("detail")
            if isinstance(detail, list):
                detail = "; ".join(item.get("msg", "Invalid input") for item in detail)
            raise APIError(detail or f"API returned HTTP {response.status_code}.")
        if response.status_code != 204:
            return response.json()
    except httpx.RequestError as exc:
        raise APIError("The backend is unreachable or took too long to respond.") from exc
    except ValueError as exc:
        raise APIError("The backend returned an unreadable response.") from exc
