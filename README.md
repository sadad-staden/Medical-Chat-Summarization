# Medical-Chat-Summarization
A Fine-Tuned T5 Model for Automated Clinical Summarization.

1. Project Overview: It is an NLP-powered application designed to reduce the administrative burden on healthcare professionals. It takes unstructured transcripts of doctor-patient conversations and automatically generates concise, professional clinical summaries (similar to SOAP notes).This solution utilizes Transfer Learning by fine-tuning Google's T5-Small (Text-to-Text Transfer Transformer) model. The model was trained to understand medical nuances, symptom descriptions, and diagnosis formulations, converting raw dialogue into abstractive summaries.🚀 Live Demo / Deployment Link(Replace the URL above with your actual Hugging Face Space link)2. Thought Process & Technical ApproachProblem StatementMedical conversations are verbose, repetitive, and unstructured. Manually summarizing them into electronic health records (EHR) is time-consuming and prone to burnout. The challenge was to build a model that could:Filter out "small talk."Extract key medical entities (symptoms, duration, medication).Rephrase the information into a formal medical tone.Solution ArchitectureI approached this as a Sequence-to-Sequence (Seq2Seq) problem.Model Selection: I chose T5-Small. T5 treats every NLP problem as a "text-to-text" task, making it natively suitable for abstractive summarization. The "small" variant (60M parameters) was selected to balance inference speed and memory constraints while still being capable of learning domain-specific syntax.Data Strategy: The dataset consisted of dialogue-summary pairs. I performed preprocessing to normalize text and implemented truncation strategies (max input: 512 tokens) to handle long conversations without losing critical context at the start of the dialogue.Complexity & ChallengesLibrary Compatibility: A major challenge arose from version conflicts between transformers, accelerate, and peft in the training environment.Resolution: I engineered a strict dependency chain in requirements.txt and implemented a custom loading script using AutoModelForSeq2SeqLM to bypass high-level pipeline failures.Inference Latency vs. Quality: Beam search significantly improves summary quality but slows down generation.Resolution: I optimized the inference parameters (num_beams=4, early_stopping=True) to strike a balance between medical accuracy and response time.Deployment Persistence: Standard notebook deployments (ngrok) terminate when the session ends.Resolution: I containerized the application using Docker/Hugging Face Spaces to ensure 24/7 availability via a permanent API endpoint.Libraries UsedHugging Face Transformers: Core model architecture and tokenization.Accelerate: Optimized training loop and mixed-precision (FP16) handling.Gradio: Built the interactive web interface and API gateway.PyTorch: The underlying deep learning framework.3. Setup InstructionsTo run this project locally, follow these steps:PrerequisitesPython 3.10+GitInstallationClone the Repository:Bashgit clone https://github.com/your-username/medical-summarizer.git
cd medical-summarizer
Install Dependencies:Bashpip install -r requirements.txt
Run the App:Bashpython app.py
The application will launch locally at http://127.0.0.1:7860.4. Fine-Tuning ProcessThe model was fine-tuned using the Seq2SeqTrainer API.Dataset: Medical Dialogue Dataset (Train/Test/Validation splits).Preprocessing:Inputs prefixed with "summarize: " (standard T5 format).Tokenization: T5TokenizerFast.Input Max Length: 512 tokens.Target Max Length: 256 tokens.Hyperparameters:Learning Rate: 5e-5Batch Size: 8Epochs: 3Weight Decay: 0.01Optimizer: AdamWThe training script automatically handled data collation and dynamic padding to maximize GPU efficiency.5. Evaluation ResultsThe model was evaluated on a held-out test set using ROUGE metrics, which measure the overlap between the generated summary and the doctor's hand-written reference.MetricBase Model (T5-Small)Fine-Tuned ModelImprovementROUGE-117.4651.67+34.21ROUGE-28.1931.06+22.87ROUGE-L12.2337.39+25.16Analysis:The fine-tuned model demonstrates a massive improvement over the baseline. Qualitative analysis confirms the model successfully learned to adopt the "SOAP note" style, correctly identifying symptoms and negations (e.g., "No fever") that the base model often ignored.6. API Usage GuideThis project exposes a permanent API via Hugging Face Spaces. You can interact with it using the gradio_client Python library.InstallationBashpip install gradio_client
Usage ExamplePythonfrom gradio_client import Client

# Initialize Client
client = Client("staden17/medical-summarizer")

# Define Input Dialogue
dialogue = """
Doctor: How are you feeling today?
Patient: I've had a sharp pain in my chest for 2 days and some shortness of breath.
Doctor: Do you smoke?
Patient: No, I have never smoked.
"""

# Get Summary
result = client.predict(
    text=dialogue,
    api_name="/summarize_dialogue"
)

print("Generated Summary:", result)
7. Deliverables & CollaboratorsRepository Structureapp.py: The inference server application (Gradio).requirements.txt: List of dependencies for deployment.aimscribe.ipynb: The Jupyter Notebook containing the full training and evaluation pipeline.README.md: Project documentation.CollaboratorsThe following users have been added as collaborators to this repository:sakibzaman021dataraptor
