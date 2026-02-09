# 🏥 Medical Chat Summarizer

**A Fine-Tuned T5 Model for Automated Clinical Summarization**

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/staden17/medical-summarizer)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

---

## 1. Project Overview
**Medical Chat Summarizer** is an NLP-powered application designed to reduce the administrative burden on healthcare professionals. It takes unstructured transcripts of doctor-patient conversations and automatically generates concise, professional clinical summaries (similar to SOAP notes).

This solution utilizes **Transfer Learning** by fine-tuning Google's **T5-Small (Text-to-Text Transfer Transformer)** model. The model was trained to understand medical nuances, symptom descriptions, and diagnosis formulations, converting raw dialogue into abstractive summaries.

**[🚀 Live Deployment Link](https://huggingface.co/spaces/staden17/medical-summarizer)**

---

## 2. Detailed Thought Process & Approach

### **Problem Statement**
Medical conversations are verbose, repetitive, and often contain irrelevant "small talk." Manually summarizing these into Electronic Health Records (EHR) is time-consuming and prone to burnout. The challenge was to build a model that could:
1.  Filter out irrelevant conversational fillers.
2.  Extract key medical entities (symptoms, duration, medication).
3.  Rephrase the information into a formal, objective medical tone.

### **Solution Architecture**
I approached this as a **Sequence-to-Sequence (Seq2Seq)** problem.
* **Model Selection:** I chose **T5-Small**. T5 treats every NLP problem as a "text-to-text" task, making it natively suitable for abstractive summarization. The "small" variant (60M parameters) was selected to balance inference speed and memory constraints while still being capable of learning domain-specific syntax.
* **Data Strategy:** The dataset consisted of dialogue-summary pairs. I performed preprocessing to normalize text and implemented truncation strategies (max input: 512 tokens) to handle long conversations without losing critical context at the start of the dialogue.

### **Complexities & Resolutions**
1.  **Library Compatibility:** A major challenge arose from version conflicts between `transformers`, `accelerate`, and `peft` in the training environment.
    * *Resolution:* I engineered a strict dependency chain in `requirements.txt` and implemented a custom loading script using `AutoModelForSeq2SeqLM` to bypass high-level pipeline failures.
2.  **Inference Latency vs. Quality:** Beam search significantly improves summary quality but slows down generation.
    * *Resolution:* I optimized the inference parameters (`num_beams=4`, `early_stopping=True`) to strike a balance between medical accuracy and response time.
3.  **Deployment Persistence:** Standard notebook deployments (like ngrok) terminate when the session ends.
    * *Resolution:* I containerized the application using **Hugging Face Spaces** to ensure 24/7 availability via a permanent API endpoint.

### **Libraries Used**
* **Hugging Face Transformers:** Core model architecture and tokenization.
* **Accelerate:** Optimized training loop and mixed-precision (FP16) handling.
* **Gradio:** Built the interactive web interface and API gateway.
* **PyTorch:** The underlying deep learning framework.

---

## 3. Setup Instructions

To run this project locally, follow these steps:

### **Prerequisites**
* Python 3.10+
* Git

### **Installation**
1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/your-username/medical-chat-summarizer.git](https://github.com/your-username/medical-chat-summarizer.git)
    cd medical-chat-summarizer
    ```

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the App:**
    ```bash
    python app.py
    ```
    The application will launch locally at `http://127.0.0.1:7860`.

---

## 4. Fine-Tuning Process

The model was fine-tuned using the `Seq2SeqTrainer` API.

* **Dataset:** Medical Dialogue Dataset (Train/Test/Validation splits).
* **Preprocessing:**
    * Inputs prefixed with `"summarize: "` (standard T5 format).
    * Tokenization: `T5TokenizerFast`.
    * Input Max Length: 512 tokens.
    * Target Max Length: 256 tokens.
* **Hyperparameters:**
    * **Learning Rate:** 5e-5
    * **Batch Size:** 8
    * **Epochs:** 3
    * **Weight Decay:** 0.01
    * **Optimizer:** AdamW

The training script automatically handled data collation and dynamic padding to maximize GPU efficiency.

---

## 5. Evaluation Results

The model was evaluated on a held-out test set using **ROUGE** metrics, which measure the overlap between the generated summary and the doctor's hand-written reference.

| Metric | Base Model (T5-Small) | **Fine-Tuned Model** | **Improvement** |
| :--- | :--- | :--- | :--- |
| **ROUGE-1** | 17.46 | **51.67** | +34.21 |
| **ROUGE-2** | 8.19 | **31.06** | +22.87 |
| **ROUGE-L** | 12.23 | **37.39** | +25.16 |

**Qualitative Analysis:**
The fine-tuned model demonstrates a massive improvement over the baseline. It successfully adopted the "SOAP note" style, correctly identifying symptoms and negations (e.g., "No fever") that the base model often ignored or hallucinated.

---

## 6. API Usage Guide

This project exposes a permanent API via Hugging Face Spaces. You can interact with it using the `gradio_client` Python library.

### **Installation**
```bash
pip install gradio_client
