import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm import llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

parser = StrOutputParser()

joke_prompt = ChatPromptTemplate.from_template("讲一个关于{topic}的冷笑话")
poem_prompt = ChatPromptTemplate.from_template("写两句关于{topic}的诗")

# 1. 并行生成 joke / poem，同时保留原始 topic（assign 是 RunnablePassthrough 的常用写法）
content_chain = RunnablePassthrough.assign(
    joke=joke_prompt | llm | parser,
    poem=poem_prompt | llm | parser,
)

# 等价 dict 写法（topic 需单独取出字段，否则 RunnablePassthrough() 会透传整个 dict）：
# from operator import itemgetter
# content_chain = {
#     "joke": joke_prompt | llm | parser,
#     "poem": poem_prompt | llm | parser,
#     "topic": itemgetter("topic"),
# }

# 2. 顺序拼接内容 + 总结
summary_prompt = ChatPromptTemplate.from_messages(
    [("user", "主题：{topic}\n笑话：{joke}\n诗歌：{poem}\n请简单总结一下")]
)

# 完整复合链：并行 → 汇总 prompt → 模型 → 解析
full_chain = content_chain | summary_prompt | llm | parser

res = full_chain.invoke({"topic": "大海"})
print(res)
