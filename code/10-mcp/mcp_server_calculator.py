import asyncio
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("计算器服务", host="0.0.0.0", port=8080)


@mcp.tool()
def add(a: float, b: float) -> float:
    """两数相加"""
    return a + b


@mcp.tool()
def subtract(a: float, b: float) -> float:
    """两数相减"""
    return a - b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """两数相乘"""
    return a * b


@mcp.tool()
def divide(a: float, b: float) -> float:
    """两数相除"""
    if b == 0:
        raise ValueError("除数不能为0")
    return a / b


if __name__ == "__main__":
    mcp.run(transport="streamable-http")