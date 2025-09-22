"""
Abstractive Question Answering Web App

This script loads a fine-tuned t5-small model trained on the MS MARCO v2.1 dataset
and serves it as an interactive Gradio web app. Users can input questions and context
to get answers from the model.
"""

import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# Load your fine-tuned model
model_name = "NkTanyileke/t5-qa-finetuned"  # path to Hugging Face hub model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

qa_pipeline = pipeline("text2text-generation", model=model, tokenizer=tokenizer)

def answer_question(question, context):
    """ Function used to pass questions along with context to the model"""
    input_text = f"question: {question} context: {context}"
    answer = qa_pipeline(input_text, max_length=64, num_beams=4)[0]["generated_text"]
    return answer

# example questions & contexts
examples = [
    [
        "Who wrote Harry Potter?",
        "J.K. Rowling is a British author who wrote the Harry Potter series."
    ],
    [
        "What is the capital of France?",
        "France is a country in Western Europe. Its capital city is Paris."
    ],
    [
        "Who developed the theory of relativity?",
        "Albert Einstein was a German-born physicist who developed the theory of relativity."
    ]
]

# Gradio UI
interface = gr.Interface(
    fn=answer_question,
    inputs=[
        gr.Textbox(lines=2, placeholder="Enter your question here", label="Question"),
        gr.Textbox(lines=5, placeholder="Enter context/passage here", label="Context"),
    ],
    outputs=gr.Textbox(label="Answer"),
    title="Abstractive Question Answering",
    description="Ask questions based on a given context using a fine-tuned T5 model.",
    examples=examples
)

interface.launch()
