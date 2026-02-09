import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# 1. Configuration
MODEL_REPO = "staden17/medical-dialogue-summarizer"

# 2. Load Model & Tokenizer Manually
# This bypasses the 'Unknown task' error by loading the class directly
print(f"Loading model from {MODEL_REPO}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_REPO)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    # Fallback to CPU if GPU fails (though Spaces usually default to CPU)
    pass

def summarize_dialogue(text):
    try:
        # Prepare Input
        # Add the prefix if your model was trained with one (T5 standard)
        input_text = "summarize: " + text if "summarize:" not in text else text
        
        # Tokenize
        inputs = tokenizer(
            input_text, 
            max_length=512, 
            truncation=True, 
            return_tensors="pt"
        )
        
        # Generate Summary
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=150,     # Max length of the summary
            min_length=30,      # Min length of the summary
            num_beams=4,        # Use beam search for higher quality
            early_stopping=True
        )
        
        # Decode Output
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary
        
    except Exception as e:
        return f"Error generating summary: {str(e)}"

# 3. Create the Interface
iface = gr.Interface(
    fn=summarize_dialogue,
    inputs=gr.Textbox(lines=10, label="Paste Medical Dialogue", placeholder="Doctor: ... Patient: ..."),
    outputs=gr.Textbox(label="Clinical Summary"),
    title="🏥 Medical Dialogue Summarizer",
    description="A fine-tuned T5 model for summarizing doctor-patient conversations.",
    examples=[
        ["Doctor: Good morning, how are you? Patient: I have a headache and a fever. Doctor: How long? Patient: 2 days."],
        ["Doctor: Any pain in your chest? Patient: Yes, sharp pain on the left side."]
    ]
)

# 4. Launch
iface.launch()