from langchain_core.tools import tool


@tool
def calculator(a: float, b: float, op: str) -> str:
    """
    对两个数字进行四则运算计算
    :param a: 第一个运算数字，浮点类型
    :param b: 第二个运算数字，浮点类型
    :param op: 运算符，仅支持 +、-、*、/ 四种符号
    :return: 运算结果或异常提示
    """
    try:
        if op == "+":
            return str(a + b)
        elif op == "-":
            return str(a - b)
        elif op == "*":
            return str(a * b)
        elif op == "/":
            if b == 0:
                return "计算异常：除数不能为0"
            return str(a / b)
        else:
            return f"计算异常：不支持{op}运算符，仅支持+、-、*、/"
    except Exception as e:
        return f"计算执行失败：{str(e)}"


@tool
def get_weather(city: str) -> str:
    """
    查询指定城市的实时天气
    :param city: 城市中文名称，如：北京、上海、广州
    :return: 城市天气及温度信息
    """
    weather_map = {
        "北京": "晴朗，25℃，微风",
        "上海": "多云，23℃，东南风",
        "广州": "小雨，28℃，南风"
    }
    return weather_map.get(city, f"暂未查询到{city}的天气数据")


tools = [calculator, get_weather]