# POS Tagging with HMM, RNN, and Pretrained LLM (spaCy)

This project explores **Part-of-Speech (POS) tagging** using three
different approaches:

1.  **Hidden Markov Model (HMM)** -- a classic statistical sequence
    model\
2.  **Vanilla RNN (from scratch)** -- built manually in PyTorch with
    GloVe embeddings\
3.  **Pretrained LLM (spaCy)** -- state-of-the-art pretrained NLP model

It evaluates all three models on the **Brown Corpus** with **universal
POS tags**, compares their performance, visualizes confusion matrices,
and provides an **interactive Gradio demo**.

------------------------------------------------------------------------

## 📂 Project Structure

-   `final.py` -- main script containing the entire workflow\
-   **Modules inside the script**:
    -   Data loading & preprocessing (Brown Corpus, vocabulary)\
    -   HMM model (training + Viterbi decoding)\
    -   Vanilla RNN model (from scratch implementation with PyTorch)\
    -   Pretrained spaCy LLM tagging (mapped to universal tags)\
    -   Evaluation & metrics (accuracy, precision, recall, F1, confusion
        matrices)\
    -   Gradio-based interactive interface

------------------------------------------------------------------------

## ⚙️ Installation

Clone the repo and install dependencies:

``` bash
git clone https://github.com/yourusername/pos-tagging-hmm-rnn-llm.git
cd pos-tagging-hmm-rnn-llm
pip install -r requirements.txt
```

**Requirements include:** - Python 3.8+\
- `torch`\
- `nltk`\
- `spacy`\
- `scikit-learn`\
- `matplotlib`, `seaborn`\
- `gradio`\
- `tqdm`\
- `evaluate`, `seqeval`

Download **Brown Corpus**:

``` python
import nltk
nltk.download('brown')
nltk.download('universal_tagset')
```

Download **spaCy model**:

``` bash
python -m spacy download en_core_web_sm
```

Download **GloVe embeddings (100d)**:

``` bash
wget http://nlp.stanford.edu/data/glove.6B.zip
unzip glove.6B.zip
```

------------------------------------------------------------------------

## 🚀 Usage

Run the script:

``` bash
python copy_of_final.py
```

This will: 1. Train & evaluate the HMM model\
2. Train & evaluate the Vanilla RNN model (3 epochs)\
3. Evaluate spaCy's pretrained LLM on the test set\
4. Show classification reports and confusion matrices\
5. Launch a Gradio app for interactive POS tagging

------------------------------------------------------------------------

## 📊 Results

The script prints **Accuracy, Precision, Recall, F1** for each model on
the Brown test set.\
It also generates **confusion matrices** for HMM, RNN, and spaCy models.

Typical findings: - **HMM** performs surprisingly well on frequent tags\
- **RNN** achieves higher recall/F1 overall\
- **LLM (spaCy)** lags behind on this dataset due to tagset mismatch,
but works well interactively

------------------------------------------------------------------------

## 🖥️ Gradio Demo

An interactive GUI is included:

-   Enter any sentence\
-   Choose **HMM**, **RNN**, or **LLM (spaCy)**\
-   See predicted POS tags in a table

------------------------------------------------------------------------

## 🔍 Key Features

-   End-to-end comparison of **traditional ML vs neural vs pretrained
    LLM**\
-   HMM implementation with **Viterbi decoding**\
-   Vanilla RNN **implemented from scratch** (manual weight matrices)\
-   Integration of **pretrained GloVe embeddings**\
-   Unified evaluation with **classification reports & confusion
    matrices**\
-   Interactive **Gradio web app**

------------------------------------------------------------------------

## 📚 References

-   [Brown Corpus -- NLTK](https://www.nltk.org/book/ch02.html)\
-   [GloVe Embeddings](https://nlp.stanford.edu/projects/glove/)\
-   [spaCy Documentation](https://spacy.io/)

------------------------------------------------------------------------

