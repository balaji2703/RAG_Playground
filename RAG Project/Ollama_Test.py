from openai import OpenAI
from langchain_openai import ChatOpenAI
import os
from langchain_openai import OpenAIEmbeddings

#os.environ["OPENAI_API_KEY"] = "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"
#client = OpenAI()

OPEN_API_KEY = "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"

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1,
                 api_key=OPEN_API_KEY,
                 max_tokens=50)
print(llm.invoke("How do I learn AI?").content)