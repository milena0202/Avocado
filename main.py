from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel

avocado_app = FastAPI()

model = joblib.load("modelA.pkl")
scaler = joblib.load("scaleA.pkl")

class AvocadoSchema(BaseModel):
    firmness: float
    hue: int
    saturation: int
    brightness: int
    color_category: str
    sound_db: int
    weight_g: int
    size_cm3: int

@avocado_app.post("/predict")
async def predict(schema: AvocadoSchema):
    avocado_dict = schema.model_dump()

    new_color = avocado_dict.pop("color_category")
    color_1_0 = [
        1 if new_color == "dark green" else 0,
        1 if new_color == "green" else 0,
        1 if new_color == "purple" else 0
    ]

    features = list(avocado_dict.values()) + color_1_0

    scaled = scaler.transform([features])
    pred = int(model.predict(scaled)[0])

    ripeness_labels = {
        0: 'hard',
        1: 'pre-conditioned',
        2: 'breaking',
        3: 'firm-ripe',
        4: 'ripe'
    }

    return {"predict": ripeness_labels.get(pred, "unknown")}

if __name__ == "__main__":
    uvicorn.run(avocado_app, host="127.0.0.1", port=8001)