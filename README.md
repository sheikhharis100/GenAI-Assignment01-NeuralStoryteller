# Neural Storyteller: Image Captioning with Seq2Seq

Image captioning system that generates natural-language descriptions for photographs, built for Generative AI (AI4009), FAST-NUCES, Spring 2026.

## Overview

A pretrained ResNet-50 extracts a 2048-dimensional feature vector per image, which a custom Seq2Seq decoder (embedding layer + 2-layer LSTM) turns into a generated caption, trained end to end on the Flickr30k dataset (31,783 images, 158,914 captions).

## Architecture

- **Encoder:** Frozen ResNet-50 (ImageNet weights) -> Linear projection to a 512-dim hidden state -> BatchNorm -> Dropout
- **Decoder:** Word embeddings (512-dim) -> 2-layer LSTM (hidden size 512, dropout 0.3) -> Linear layer to a 39,510-word vocabulary
- **Vocabulary:** built with a frequency threshold of 5, covering 76.2% of the corpus's unique words
- **Inference:** greedy decoding from the `<start>` token until `<end>` or a max length of 20

## Results

Trained for 20 epochs, best validation loss 2.6743.

| Metric | Score |
|---|---|
| BLEU-1 | 0.6027 |
| BLEU-2 | 0.3917 |
| BLEU-3 | 0.2593 |
| BLEU-4 | 0.1684 |
| Token-level Precision | 0.4442 |
| Token-level Recall | 0.2512 |
| Token-level F1 | 0.3209 |

## Known Limitations / Future Work

- Only greedy decoding is implemented; beam search is not yet included.
- No interactive demo app (Gradio/Streamlit) has been built yet for this notebook.

## Stack

PyTorch, torchvision (ResNet-50), NLTK (BLEU scoring), scikit-learn (precision/recall/F1), Flickr30k dataset, trained on Kaggle (dual Tesla T4).

## Course Context

Generative AI (AI4009), FAST National University of Computer and Emerging Sciences, Spring 2026, Assignment 1.
