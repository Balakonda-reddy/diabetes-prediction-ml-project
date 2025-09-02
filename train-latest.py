# train.py - Text Classification with 5 Selected Columns (OPTIMIZED!)
# Focus on the 5 most predictive features for better accuracy
# 1. Load diabetes dataset
# 2. Use only 5 selected columns (Pregnancies, Glucose, BloodPressure, BMI, Age)
# 3. Convert to natural language sentences
# 4. Fine-tune DistilBERT for text classification
# 5. Save optimized model

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding
)
from torch.utils.data import Dataset
import pickle

class DiabetesTextDataset(Dataset):
    """Simple dataset class for text classification"""
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def convert_to_text_optimized(row):
    """Convert ONLY the 5 most predictive columns to natural language"""
    # Using only: Pregnancies, Glucose, BloodPressure, BMI, Age
    text = f"Patient profile: {row['Age']} years old"
    
    # Pregnancy information
    if row['Pregnancies'] > 0:
        text += f", had {row['Pregnancies']} pregnancies"
    else:
        text += f", no pregnancies"
    
    # Core medical metrics
    text += f", glucose level {row['Glucose']}"
    text += f", blood pressure {row['BloodPressure']}"
    text += f", BMI {row['BMI']:.1f}"
    
    # Add medical context for better understanding
    if row['Glucose'] > 140:
        text += " (high glucose)"
    elif row['Glucose'] > 100:
        text += " (elevated glucose)"
    elif row['Glucose'] < 70:
        text += " (low glucose)"
    
    if row['BMI'] > 30:
        text += " (obese)"
    elif row['BMI'] > 25:
        text += " (overweight)"
    elif row['BMI'] < 18.5:
        text += " (underweight)"
    
    if row['BloodPressure'] > 140:
        text += " (high blood pressure)"
    elif row['BloodPressure'] > 120:
        text += " (elevated blood pressure)"
    
    return text

def main():
    print("🚀 Starting Optimized Text Classification Training...")
    print("📊 Using only 5 selected columns for better accuracy!")
    
    # Step 1: Load dataset
    print("📊 Loading diabetes dataset...")
    url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
    df = pd.read_csv(url)
    print(f"✅ Dataset loaded: {df.shape[0]} samples")
    print("Original columns:", df.columns.tolist())
    
    # Step 2: Select only the 5 most important columns
    selected_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'BMI', 'Age', 'Outcome']
    df_selected = df[selected_columns].copy()
    
    print(f"🎯 Selected columns: {selected_columns[:-1]}")  # Exclude 'Outcome' from display
    print(f"📉 Reduced from {len(df.columns)} to {len(selected_columns)-1} features")
    
    # Step 3: Convert tabular data to text (using only selected columns)
    print("📝 Converting selected columns to text...")
    df_selected['text'] = df_selected.apply(convert_to_text_optimized, axis=1)
    
    # Show examples
    print("\n🔍 Sample text conversions:")
    for i in range(3):
        print(f"Text: {df_selected['text'].iloc[i]}")
        print(f"Label: {df_selected['Outcome'].iloc[i]} ({'Diabetic' if df_selected['Outcome'].iloc[i] else 'Not Diabetic'})")
        print("-" * 70)
    
    # Step 4: Prepare data
    texts = df_selected['text'].tolist()
    labels = df_selected['Outcome'].tolist()
    
    print(f"📈 Class distribution: {np.bincount(labels)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Step 5: Initialize tokenizer and model
    print("🤖 Loading pre-trained model...")
    model_name = "distilbert-base-uncased"  # Lightweight and fast
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,  # Binary classification
        id2label={0: "Not Diabetic", 1: "Diabetic"},
        label2id={"Not Diabetic": 0, "Diabetic": 1}
    )
    
    print(f"✅ Model loaded: {model_name}")
    
    # Step 6: Create datasets
    print("🔄 Creating datasets...")
    train_dataset = DiabetesTextDataset(X_train, y_train, tokenizer)
    test_dataset = DiabetesTextDataset(X_test, y_test, tokenizer)
    
    # Step 7: Set up training
    print("⚙️ Setting up training...")
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=20,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        learning_rate=2e-5,
        save_total_limit=2,
    )
    
    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Step 8: Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # Step 9: Train the model
    print("🎯 Starting training with optimized features...")
    trainer.train()
    
    # Step 10: Evaluate
    print("📊 Evaluating model...")
    predictions = trainer.predict(test_dataset)
    y_pred = np.argmax(predictions.predictions, axis=1)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Test Accuracy: {accuracy:.4f}")
    print("\n📈 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Diabetic", "Diabetic"]))
    
    # Step 11: Save everything
    print("💾 Saving optimized model...")
    
    # Save the complete package with feature info
    model_package = {
        'model': model,
        'tokenizer': tokenizer,
        'model_name': model_name,
        'accuracy': accuracy,
        'selected_columns': ['Pregnancies', 'Glucose', 'BloodPressure', 'BMI', 'Age'],
        'total_features': len(selected_columns) - 1,  # Exclude 'Outcome'
        'approach': 'Text Classification with 5 Selected Features'
    }
    
    # Save as pickle file
    with open('diabetes_text_model_optimized.pkl', 'wb') as f:
        pickle.dump(model_package, f)
    
    print("✅ Optimized model saved as 'diabetes_text_model_optimized.pkl'")
    print(f"🎯 Training completed with {accuracy:.2%} accuracy!")
    print(f"📊 Used {len(selected_columns)-1} selected features instead of all 8")
    print("🚀 Ready for FastAPI deployment!")

if __name__ == "__main__":
    main()