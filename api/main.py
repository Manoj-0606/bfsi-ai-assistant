from fastapi import FastAPI
from core.assistant import assistant_response

app = FastAPI()


@app.get("/")
def home():
    return {"message": "BFSI AI Assistant Running"}


@app.get("/ask")
def ask(query: str):

    result = assistant_response(query)

    return {
        "query": query,
        "answer": result["answer"],
        "source": result["source"]
    }
