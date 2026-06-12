from mcp.server.fastmcp import FastMCP

mcp = FastMCP("计算器服务")


@mcp.tool()
def add(a: float, b: float) -> float:
    """两数相加"""
    return a + b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """两数相乘"""
    return a * b


if __name__ == "__main__":
    mcp.run()