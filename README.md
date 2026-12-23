# BAYAN — Bilingual Citizen Feedback NLP System

A bilingual Arabic and English Natural Language Processing (NLP) system built for the **Natural Language Processing with Transformers** final project at **SDAIA Academy**. BAYAN transforms unstructured citizen feedback into structured, privacy-aware information using traditional machine learning and pretrained Transformer models.

---

## Problem Description

Analyzing large volumes of unstructured Arabic and English citizen feedback manually is slow, error-prone, and risks exposing sensitive personal data. **BAYAN** addresses this by transforming raw messages into structured, privacy-safe, and searchable outputs through a unified bilingual NLP pipeline combining traditional machine learning and pretrained Transformer models.

---

## Dataset and Models Used

- **Dataset:** The provided **Bayan** bilingual (Arabic and English) citizen feedback dataset (used strictly in accordance with project guidelines; no raw citizen data or restricted datasets are published in this repository).
- **Traditional ML Baselines:** `TfidfVectorizer` paired with `LinearSVC` (`TF-IDF + SVM`) for baseline topic and sentiment classification.
- **Pretrained Transformer Models:**
  - Multilingual sequence classification (`bert-base-multilingual-cased`) for topic and sentiment classification.
  - Named Entity Recognition (`Davlan/xlm-roberta-base-ner-hrl`) for extracting named entities.
  - Semantic search, re-ranking, and extractive question answering components as configured in the project notebook.

---

## Workflow / Architecture

The end-to-end system workflow processes incoming citizen feedback through sequential stages:

1. **Preprocessing & PII Masking:** Clean and normalize Arabic and English text, and mask personally identifiable information (PII).
2. **Topic Classification, Sentiment Analysis & NER:** Predict feedback topics and sentiment, and extract named entities.
3. **Semantic Search:** Retrieve similar cases using semantic representations.
4. **Re-ranking:** Refine and reorder retrieved candidate cases for higher relevance.
5. **Extractive Question Answering & Structured Output:** Extract relevant answers and return a structured response containing the processed fields.

---

## Results and Evaluation

Model performance is evaluated on the evaluation split using aggregate metrics recorded in the notebook:

| Task | Model | Accuracy | Macro F1 | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Topic Classification | `TF-IDF + SVM` (`TfidfVectorizer` + `LinearSVC`) | `0.805` | `0.804` | Baseline model |
| Topic Classification | `BERT` (`bert-base-multilingual-cased`) | `0.882` | `0.887` | Outperforms baseline |
| Sentiment Analysis | `TF-IDF + SVM` (`TfidfVectorizer` + `LinearSVC`) | `0.883` | `0.881` | Baseline model |
| Sentiment Analysis | `BERT` (`bert-base-multilingual-cased`) | `0.906` | `0.903` | Outperforms baseline |

### Additional Component Checks (Sample Outputs)
- **NER (`Davlan/xlm-roberta-base-ner-hrl`):** Detected `PER` (`Khaled`, score `~0.999`) and `LOC` (`Riyadh`, score `~1.000`) on a sample sentence (`Khaled visited Riyadh in December`), with a tokenizer fallback warning noted during inference.
- **Semantic Search & Re-ranking:** Re-ranking updated the top retrieved document IDs from `['B008293', 'B006876', 'B004452']` to `['B008371', 'B006897', 'B006876']`.
- **Extractive Question Answering:** Returned `None` on the sample test check (`Answer: None`).

---

## Technologies Used

- **Python**
- **Google Colab** (with GPU runtime)
- **PyTorch**, **Hugging Face `transformers` & `datasets`**, and **scikit-learn**
- **pandas** and **Git / GitHub**

---

## How to Run the Notebook

1. Clone or download this repository and open the completed notebook in **Google Colab**.
2. Enable a **GPU runtime** in Google Colab (`Runtime` -> `Change runtime type` -> select `GPU`).
3. Ensure the approved Bayan dataset is placed in the path expected by the notebook (without uploading restricted or raw sensitive data to GitHub).
4. Run all cells sequentially from top to bottom to reproduce preprocessing, training, evaluation, and sample outputs.

---

## Limitations and Future Improvements

- **Dialect & Metadata Coverage:** In the training split (`8,046` rows), the `dialect` column is `unknown` across all records (`GULF_LABEL: None`, `variant_path: None`), so a Gulf dialect-specific comparison was unavailable.
- **Component & Inference Edge Cases:** Extractive QA returned `None` on the sample check, NER emitted a tokenizer fallback warning (`Tokenizer does not support real words, using fallback heuristic`), and informal or code-switched text remains challenging.
- **Future Improvements:** Add explicit dialect annotations where available to evaluate dialect-aware fine-tuning, refine QA thresholding/prompts and NER tokenization handling, and expand evaluation across diverse Arabic and English examples.

---

## SDAIA Academy & Submission Notes

- **Program:** Natural Language Processing with Transformers — SDAIA Academy Final Project.
- **SDAIA Academy Repository / Resource Link:** `https://github.com/SDAIAAcademy`
- **Submission Checklist:**
  - Notebook completed with saved outputs for approved non-sensitive examples and aggregate metrics.
  - Notebook and `README.md` uploaded to GitHub, with the repository link submitted via the instructor's Google Form.
  - Short live/recorded demonstration prepared covering both **Arabic** and **English** feedback examples.
  - No raw citizen data, restricted datasets, or sensitive personal information published.
