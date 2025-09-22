# Abstractive Question Answering with T5

This project implements an Abstractive Question Answering (QA) system that generates natural answers based on a given context or passage. Unlike extractive QA, which selects a span of text from the passage, this model generates answers in human-like language, making it more flexible and closer to real-world QA systems.

The model is fine-tuned on MS MARCO and supports a Gradio-based interactive web app for live demos.

## Project Overview
- Task: Fine-tuned T5 model for abstractive QA
- Dataset: MS MARCO v2.1
- Model: [T5-small](https://huggingface.co/t5-small) fine-tuned with Hugging Face `Seq2SeqTrainer`
- Deployment: [Live Gradio Demo on Hugging Face Spaces](https://huggingface.co/spaces/NkTanyileke/abstractive-qa-t5)


## Project Structure

qa-abstractive/

    scripts
        train.py
        preprocess.py

    app.py                          Gradio demo

    requirements.txt                dependencies

    README.md                       this file

    .gitignore                      ignores cache/checkpoints...


## Installation

1. Clone the repository:
```bash
git clone https://github.com/b-tanyileke/qa-abstractive.git
cd qa-abstractive
```

2. Create a Python environment (recommended):
```bash
conda create -n torch-env python=3.10
conda activate torch-env
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. You can fine-tune the t5-base model yourself using the training notebook

2. Launch the Gradio app:
```bash
python app.py
```
3. Interact with the QA model


## Demo

The model is deployed as a live Gradio app on Hugging Face Spaces:

Try the live demo [here](https://huggingface.co/spaces/NkTanyileke/imdb-sentiment-app)

Example Questions

Context:
"J.K. Rowling is a British author who wrote the Harry Potter series."

Question	                            Generated Answer
Who wrote Harry Potter?	                The Harry Potter series was written by J.K. Rowling.
What nationality is J.K. Rowling?	    J.K. Rowling is British.
