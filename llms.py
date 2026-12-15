from langchain_openai import ChatOpenAI
import config as cf

def make_llm(model):
    return ChatOpenAI(model=model, api_key=cf.API_KEY, base_url=cf.BASE_URL)