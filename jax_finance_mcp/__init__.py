"""
A read-only MCP server over the jax_finance and pv01_jax pricing and risk
kernels. The agent decides what to compute; the JAX code does the maths.

    python -m jax_finance_mcp        # stdio server

`service` holds the logic and has no MCP imports, so other front ends can
reuse it. Needs `pip install -e jax_pv01` and `pip install -e ".[mcp]"`.
See notes/mcp-layer-plan.md.
"""
