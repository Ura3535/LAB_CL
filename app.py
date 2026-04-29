from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from sentiment_analysis import SentimentPredictor

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = SentimentPredictor("./sentiment_model")

class TextInput(BaseModel):
    text: str

@app.post("/predict")
def predict_sentiment(data: TextInput):
    result = predictor.predict(data.text)
    return result

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)