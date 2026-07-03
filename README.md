# AI-Driven NLP Project: Building a Language Model from Scratch
**ShadowFox AIML Internship — Advanced Task**
**Author:** Prethiksha V

## Overview
This project implements and analyzes a **character-level neural language model built entirely from scratch in NumPy** (no PyTorch/TensorFlow/transformers), benchmarked against a classical **n-gram statistical language model**. It fulfills the Advanced task's requirement to select, implement, and rigorously analyze a Language Model in a Jupyter notebook.

## Why build from scratch?
Rather than just calling a pretrained API, this project implements the full machine learning pipeline manually — character embeddings, a hidden layer, softmax output, and hand-derived backpropagation — to demonstrate a mechanistic understanding of how language models actually learn, not just how to call one.

## What's inside
- **Data preparation** — a self-authored synthetic corpus (~22K characters), avoiding any copyright/licensing concerns
- **Baseline model** — a smoothed 4-gram statistical language model
- **Neural model** — a Bengio-style feed-forward neural LM (embedding → hidden layer → softmax), trained with manual gradient descent
- **Evaluation** — validation perplexity comparison (Neural: 1.24 vs N-gram: 2.06)
- **Exploration** — text generation at multiple temperatures (0.5 / 1.0 / 1.5), showing the neural model degrades far more gracefully during free generation
- **Visualization** — training loss curve, perplexity comparison chart, PCA projection of learned character embeddings (showing emergent vowel/consonant/punctuation structure)
- **Research questions** — 4 questions exploring generalization, exposure bias, temperature effects, and emergent structure
- **Ethical considerations** — data provenance, bias, scale honesty, and misuse risks

## Key Findings
1. The neural model generalizes far better than the n-gram model under limited context, producing coherent long-form text even at higher temperatures.
2. The n-gram model's teacher-forced perplexity looks reasonable, but its free-running generation collapses into near-random text almost immediately — a clear demonstration of **exposure bias / compounding error**.
3. The neural model spontaneously learns linguistically meaningful structure (e.g. separating vowels, consonants, and punctuation in embedding space) purely from a next-character-prediction objective.

## Files
- `AI_Driven_NLP_Project.ipynb` — full notebook with code, explanations, and results

## Tech Stack
Python · NumPy · Matplotlib

