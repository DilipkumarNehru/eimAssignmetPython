print ('Start the program')
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import os
import openai
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer

openai.api_key = os.getenv("") # openai_api key required

app = FastAPI()

class PRDescription(BaseModel):
    description: str

def summarize_with_openai(text: str) -> str:
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that summarizes pull request descriptions."},
                {"role": "user", "content": f"Summarize the following PR description:\n{text}"}
            ],
            temperature=0.5,
            max_tokens=150
        )
        return response['choices'][0]['message']['content'].strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def summarize_with_sumy(text: str) -> str:
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = LsaSummarizer()
    summary = summarizer(parser.document, sentences_count=3)
    return " ".join(str(sentence) for sentence in summary)

@app.post("/summarize")
async def summarize(pr: PRDescription):
    if not pr.description.strip():
        raise HTTPException(status_code=400, detail="Description cannot be empty.")
    
    try:
        if openai.api_key:
            summary = summarize_with_openai(pr.description)
        else:
            summary = summarize_with_sumy(pr.description)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {str(e)}")
    
    return {"summary": summary}
print('End the program')