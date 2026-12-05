"""Phase 0 smoke test to verify the local environment and package imports."""

import mcp
import sandbox_mcp


def test_package_imports() -> None:
    """Confirm our package and the MCP SDK can both be imported."""
    assert sandbox_mcp.__version__ == "0.1.0"
    assert mcp is not None
