"""Wait for the local API and open the AutoClinic web demo."""

import time
import webbrowser
from urllib.error import URLError
from urllib.request import urlopen

API_HEALTH_URL = "http://127.0.0.1:8000/api/health"
WEB_URL = "http://127.0.0.1:5173"
STARTUP_TIMEOUT_SECONDS = 45


def main() -> None:
    """Wait for API readiness before opening the local frontend."""
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    last_error: URLError | None = None
    while time.monotonic() < deadline:
        try:
            with urlopen(API_HEALTH_URL, timeout=2) as response:
                if response.status == 200:
                    break
        except URLError as error:
            last_error = error
            time.sleep(1)
    else:
        raise RuntimeError(
            f"API did not become healthy at {API_HEALTH_URL}"
        ) from last_error

    print(f"API is healthy: {API_HEALTH_URL}")
    print(f"Web demo: {WEB_URL}")
    if not webbrowser.open(WEB_URL):
        print("No browser opened automatically; open the web demo URL above.")


if __name__ == "__main__":
    main()
