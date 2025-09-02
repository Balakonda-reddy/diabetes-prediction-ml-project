# main.py - FastAPI with Optimized Text Classification (5 Selected Columns)
# 1. Load the optimized text classification model
# 2. Convert user input to text format (using only 5 columns)
# 3. Use the model to predict diabetes risk
# 4. Return detailed results

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import uvicorn

# Initialize FastAPI app
app = FastAPI(
    title="Diabetes Text Classification API (Optimized)",
    description="Uses 5 selected features for better accuracy"
)

# Global variables
model = None
tokenizer = None
device = None

# Input format - only 5 selected columns
class DiabetesInput(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    BMI: float
    Age: int
    
    class Config:
        schema_extra = {
            "example": {
                "Pregnancies": 2,
                "Glucose": 120,
                "BloodPressure": 80,
                "BMI": 25.5,
                "Age": 35
            }
        }

def convert_input_to_text_optimized(data: DiabetesInput):
    """Convert user input to optimized text format (5 columns only)"""
    text = f"Patient profile: {data.Age} years old"
    
    # Pregnancy information
    if data.Pregnancies > 0:
        text += f", had {data.Pregnancies} pregnancies"
    else:
        text += f", no pregnancies"
    
    # Core medical metrics
    text += f", glucose level {data.Glucose}"
    text += f", blood pressure {data.BloodPressure}"
    text += f", BMI {data.BMI:.1f}"
    
    # Add medical context for better understanding
    if data.Glucose > 140:
        text += " (high glucose)"
    elif data.Glucose > 100:
        text += " (elevated glucose)"
    elif data.Glucose < 70:
        text += " (low glucose)"
    
    if data.BMI > 30:
        text += " (obese)"
    elif data.BMI > 25:
        text += " (overweight)"
    elif data.BMI < 18.5:
        text += " (underweight)"
    
    if data.BloodPressure > 140:
        text += " (high blood pressure)"
    elif data.BloodPressure > 120:
        text += " (elevated blood pressure)"
    
    return text

def load_model():
    """Load the optimized trained model and tokenizer"""
    global model, tokenizer, device
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load the model package
    try:
        with open('diabetes_text_model_optimized.pkl', 'rb') as f:
            model_package = pickle.load(f)
    except FileNotFoundError:
        # Fallback to original model name
        with open('diabetes_text_model.pkl', 'rb') as f:
            model_package = pickle.load(f)
    
    # Extract model and tokenizer
    model = model_package['model']
    tokenizer = model_package['tokenizer']
    
    # Move model to device
    model.to(device)
    model.eval()
    
    print("✅ Optimized text classification model loaded successfully!")
    print(f"Model accuracy: {model_package['accuracy']:.2%}")
    
    # Show feature info if available
    if 'selected_columns' in model_package:
        print(f"Selected features: {model_package['selected_columns']}")
        print(f"Total features used: {model_package['total_features']}")

# Load model when app starts
@app.on_event("startup")
async def startup_event():
    load_model()

# Simple health check
@app.get("/")
async def read_root():
    return {
        "message": "Diabetes Text Classification API (Optimized) is running!",
        "model_loaded": model is not None,
        "approach": "Text Classification with 5 Selected Features",
        "features": ["Pregnancies", "Glucose", "BloodPressure", "BMI", "Age"]
    }

# Main prediction endpoint
@app.post("/predict")
async def predict(data: DiabetesInput):
    """Predict diabetes risk using optimized text classification"""
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    # Step 1: Convert input to optimized text
    text_input = convert_input_to_text_optimized(data)
    print(f"Generated text: {text_input}")
    
    # Step 2: Tokenize the text
    inputs = tokenizer(
        text_input,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    
    # Move to device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Step 3: Make prediction
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        
        # Get probabilities
        probabilities = torch.softmax(logits, dim=-1)
        probability = probabilities[0][1].item()  # Probability of diabetes
        
        # Get prediction
        prediction = torch.argmax(logits, dim=-1).item()
    
    # Step 4: Create risk assessment
    if probability > 0.8:
        risk_level = "High Risk"
    elif probability > 0.6:
        risk_level = "Moderate Risk"
    elif probability > 0.4:
        risk_level = "Low-Moderate Risk"
    else:
        risk_level = "Low Risk"
    
    # Step 5: Return detailed result
    return {
        "diabetic": bool(prediction),
        "probability": round(probability, 3),
        "risk_level": risk_level,
        "text_input": text_input,
        "input_data": {
            "Pregnancies": data.Pregnancies,
            "Glucose": data.Glucose,
            "BloodPressure": data.BloodPressure,
            "BMI": data.BMI,
            "Age": data.Age
        },
        "features_used": 5,
        "approach": "Text Classification with Selected Features"
    }

# Test endpoint with sample data
@app.get("/test")
async def test_prediction():
    """Test the API with sample data"""
    sample_data = DiabetesInput(
        Pregnancies=2,
        Glucose=120,
        BloodPressure=80,
        BMI=25.5,
        Age=35
    )
    
    result = await predict(sample_data)
    return {"message": "Test successful", "result": result}

# Test with high-risk patient
@app.get("/test-high-risk")
async def test_high_risk():
    """Test with high-risk patient data"""
    high_risk_data = DiabetesInput(
        Pregnancies=5,
        Glucose=180,
        BloodPressure=90,
        BMI=35.2,
        Age=45
    )
    
    result = await predict(high_risk_data)
    return {"message": "High-risk test successful", "result": result}

# Compare features endpoint
@app.get("/features")
async def get_features():
    """Get information about selected features"""
    return {
        "selected_features": ["Pregnancies", "Glucose", "BloodPressure", "BMI", "Age"],
        "total_features": 5,
        "excluded_features": ["SkinThickness", "Insulin", "DiabetesPedigreeFunction"],
        "reason": "Selected features have highest predictive power for diabetes",
        "benefits": [
            "Higher accuracy",
            "Less noise in training data",
            "Faster training and prediction",
            "Better generalization"
        ]
    }

# Run the application
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)