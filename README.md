# 🔐 AI-Assisted Identification of Security Requirements in Software Specifications

*Attach or paste a Software Requirements Specification (SRS). Find the security requirements, see which CIA property each one protects, and get suggestions for the vague ones.*

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗_Transformers-RoBERTa--base-FFD21E)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Final_Year_Project-2026-success)

---

## 💡 The problem

Security requirements (SRs) are easy to miss. In an SRS they are mixed in with functional requirements, written vaguely, and often overlooked because developers lean toward functional features and may lack security knowledge. Reading a long SRS by hand to find them is slow and error-prone, and a missed SR can become a vulnerability in the shipped software.

On top of that, the data is **severely imbalanced**: SRs are a small minority of any SRS, and within security requirements, Confidentiality dominates Integrity and Availability. A naive classifier simply learns to ignore the rare classes.

This project builds an end-to-end assistant for that first review pass.

| Question | How it's answered |
|---|---|
| Is this requirement about security? | Fine-tuned **RoBERTa-base** |
| Which CIA property does it protect? | Second fine-tuned **RoBERTa-base** |
| Is it too vague to implement or test? | **Rule-based recommendation module** built on NIST, OWASP and GDPR guidance |

---

## ✨ Features

- 📄 **Two input methods**: paste text or upload one or more `.csv` / `.txt` files
- 🧹 **Preprocessing**: sentence splitting, abbreviation expansion (e.g. `TLS` → `transport layer security`) and a before/after cleaning view
- 🧠 **Two-phase classification**: Security vs Non-Security, then Confidentiality / Integrity / Availability for the security ones
- ⚖️ **Cost-sensitive learning**: inverse-frequency class weights in the loss function to handle imbalance
- 📊 **Visual analytics**: bar chart for SE and Non-SE, pie chart for CIA Triad
- 💡 **Recommendations**: at most one suggestion per security requirement, listing the security concept, the issue, the missing detail, the improvement and the reason
- ⬇️ **Exports**: classification results, summary report and recommendations as CSV or TXT
- 🔁 **Persistent session**: results stay on screen after downloads until you press *Clear Result*

---

## 🏗️ How it works

```
 SRS text  /  .csv  /  .txt
            │
            ▼
 ┌─────────────────────────────┐
 │ Preprocessing               │  split sentences · expand abbreviations
 └─────────────┬───────────────┘
               ▼
 ┌─────────────────────────────┐
 │ 1st RoBERTa-base            │  Security (SE)  vs  Non-Security (NS)
 └─────────────┬───────────────┘
               │ SE only (NS rows are labelled N/A)
               ▼
 ┌─────────────────────────────┐
 │ 2nd RoBERTa-base            │  Confidentiality | Integrity | Availability
 └─────────────┬───────────────┘
               ▼
 ┌─────────────────────────────┐
 │ Recommendation module       │  12 rules · 4-step check · scoring · best 1
 └─────────────┬───────────────┘
               ▼
   Table · charts · summary report · downloads
```

### The recommendation module

This part uses no machine learning. It is a predefined knowledge base of **12 rules** across the three CIA categories:

| Category | Rules |
|---|---|
| **Confidentiality** (5) | Password storage · Authentication · Authorisation · Encryption · Data privacy |
| **Integrity** (3) | Input validation · Audit logging · Data integrity |
| **Availability** (5) | Backup and recovery · Uptime target · Failover and redundancy · DoS protection · Maintenance and patching |

Each rule is tested against a requirement in four steps: **exclusion check → relevance check → missing-detail check → scoring**. Scores are:

```
score = (priority × 10) + (strong_matches × 5) + (group_matches × 4) + (missing_details × 3)
```

The highest-scoring rule wins, so every requirement gets at most one suggestion. Rules are based on NIST SP 800 publications, OWASP cheat sheets and GDPR Article 5 (see [References](#-references)).

---

## 📈 Results

Both models are evaluated on a stratified 80/20 held-out test set.

### 1. Security vs Non-Security

| Accuracy | Precision | Recall | F1-score |
|:---:|:---:|:---:|:---:|
| **90.15%** | 74.65% | **84.75%** | 79.38% |

| | Predicted NS | Predicted SE |
|---|:---:|:---:|
| **Actual NS** | 2023 | 183 |
| **Actual SE** | 97 | 539 |

The model catches **539 of 636** real security requirements. The 183 false alarms cost a reviewer a quick look, which is an acceptable trade for a high recall.

### 2. CIA Triad

| Macro Accuracy | Macro Precision | Macro Recall | Macro F1 |
|:---:|:---:|:---:|:---:|
| **93.40%** | 80.34% | 83.63% | **81.90%** |

| Class | Precision | Recall | F1 | Test support |
|---|:---:|:---:|:---:|:---:|
| Confidentiality | 96.99% | 95.37% | 96.17% | 540 |
| Integrity | 77.38% | 85.53% | 81.25% | 76 |
| Availability | 66.67% | 70.00% | 68.29% | 20 |

| | Pred C | Pred I | Pred A |
|---|:---:|:---:|:---:|
| **Actual C** | 515 | 18 | 7 |
| **Actual I** | 11 | 65 | 0 |
| **Actual A** | 5 | 1 | 14 |

Macro averaging is used on purpose: it weights all three classes equally, so weak performance on the rare Availability class cannot hide behind the dominant Confidentiality class. Inference is fast, at roughly 840 samples per second on a Colab T4.

---

## 🧠 Models

Hosted on the Hugging Face Hub and downloaded automatically by the app.

| Phase | Task | Model |
|---|---|---|
| I | Security / Non-Security | [`naa18/srs-security-classifier-phase1`](https://huggingface.co/naa18/srs-security-classifier-phase1) |
| II | Confidentiality / Integrity / Availability | [`naa18/srs-cia-classifier-phase2`](https://huggingface.co/naa18/srs-cia-classifier-phase2) |

### Datasets

Six public sources were combined (17,679 raw requirements), then de-duplicated to **15,196** (3,185 security, 12,011 non-security): *Software Requirements Extended*, PROMISE, `nfr.txt`, DOSSPRE, DONSPRE and PURE. After removing null, invalid and too-short rows, the training runs used:

| | Phase I | Phase II |
|---|---|---|
| Usable rows | 14,206 | 3,180 |
| Train / Test | 11,364 / 2,842 | 2,544 / 636 |
| Class balance | NS 77.6% · SE 22.4% (3.5 : 1) | C 85.0% · I 11.9% · A 3.1% |
| Class weights | SE 2.2335 · NS 0.6442 | C 0.3920 · I 2.7987 · A 10.8718 |

Weights follow `W_c = N_total / (N_classes × N_c)` and are applied inside the PyTorch cross-entropy loss, so mistakes on minority classes are penalised more heavily.

Phase II CIA labels were produced with keyword-mapping functions based on NIST and FIPS guidance. Requirements with no tag or keyword match default to Confidentiality, which is one reason that class dominates.

---

## 🚀 Live Demo

👉 **[Open the app](https://YOUR-APP-NAME.streamlit.app)** *(add your Streamlit Cloud link)*



**Using the app**

1. Paste requirements (one per line) or upload `.csv` / `.txt` files
2. Click **Start Identifying Requirements**
3. Review the preprocessing, classification table, charts and summary report
4. Click **Add Recommendations to Report** to see suggestions for the security requirements
5. Download what you need, or press **Clear Result** to start over

**Try it with**

```text
The system shall encrypt all stored passwords using AES-256.
The system shall display the dashboard within 2 seconds.
Only administrators shall be able to delete user accounts.
The system shall be available 99.9% of the time.
Users must be able to export reports as PDF.
```

---

## 🏋️ Train your own models

Training is written for **Google Colab (free T4 GPU)**. Phase I takes about 4 minutes.

```bash
pip install transformers datasets accelerate scikit-learn pandas torch

python training/train_phase1.py   # data/combined_binary_security_dataset.csv
python training/train_phase2.py   # data/combined_cia_triad_dataset.csv
```

| Setting | Phase I | Phase II |
|---|---|---|
| Base model | roberta-base | roberta-base |
| Epochs | 4 | 5 |
| Batch size | 32 | 32 |
| Learning rate | 2e-5 (AdamW, linear warmup and decay) | 2e-5 |
| Max sequence length | 128 | 128 |
| Loss | Weighted cross-entropy | Weighted cross-entropy |
| Selection metric | F1 on Security | Macro-F1 |

Each script runs seven stages: load data → stratified split → tokenise → class weights → load model → fine-tune → final evaluation and save. Per-epoch metrics and the confusion matrix are printed.

---


## 🛠️ Methodology and tech stack

Developed with a **Mini Agile** process in five sprints: dataset preparation → binary model → CIA model → Streamlit interface and recommendation module → evaluation.

| Layer | Tools |
|---|---|
| Models | RoBERTa-base, PyTorch, Hugging Face Transformers |
| Training | Hugging Face `Trainer` with a custom weighted-loss trainer, Google Colab |
| App | Streamlit, pandas, NumPy, Matplotlib |
| Hosting | Hugging Face Hub (models), Streamlit Community Cloud (app) |

---

## ⚠️ Limitations

- **Availability is the weakest class** (F1 68.29%), as only 20 test examples exist. Metrics on it are noisy.
- **CIA labels are keyword-derived**, with Confidentiality as the default, so some labels may reflect the labelling rules rather than expert judgement.
- **SE vs Non-SE precision is 74.65%**: about one in four flagged requirements is a false alarm.
- Validation loss rose slightly after epoch 2 in Phase I, a mild sign of overfitting, though classification metrics kept improving.
- Recommendations are rule-based keyword matches, so they have no domain awareness. Treat them as prompts for an analyst, not as final wording.
- RoBERTa reads up to 512 tokens per sentence, and longer sentences are truncated.

## 🔭 Future work

- Expert-labelled CIA data, especially for Integrity and Availability
- Wider security taxonomies beyond CIA
- PDF and DOCX SRS ingestion
- Testing on real industrial SRS documents

---

## 📚 References

**Standards and guidance** used for the recommendation rules and CIA labelling: NIST SP 800-12r1, 800-34r1, 800-40r4, 800-52r2, 800-61r2, 800-63B, 800-92 and 800-162 · FIPS 140-3, 180-4 and 198-1 · OWASP Input Validation Cheat Sheet and Denial of Service Cheat Sheet · ISO/IEC 27001, 22301 and 20000-1 · GDPR Article 5 · IEEE Std 610.12-1990 (abbreviation glossary)


---

## 🎓 About

Final Year Project by **Ainaa Arissa**, *B.CS, UTAR, 2026*.
Supervisor: Ms. Syazwani binti Yahya

📫 Questions or feedback? Open an issue or connect on [LinkedIn](https://linkedin.com/in/YOUR-PROFILE).

## 📄 License

This project is licensed under the MIT License.

Feel free to use, modify, and distribute it.

---

> ⭐ If this helped you, give the repo a star! :)


