<div align="center">
  <img src="images/banner.jpg" alt="British Airways Customer Review Analysis Banner" width="100%"/>
</div>

<br/>

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![TextBlob](https://img.shields.io/badge/TextBlob-NLP-4B8BBE?style=for-the-badge&logo=python&logoColor=white)
![Gensim](https://img.shields.io/badge/Gensim-LDA-blue?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)

<h3>End-to-end NLP pipeline: scraping → cleaning → sentiment analysis → topic modelling on real British Airways passenger reviews</h3>

[**Explore the Notebook »**](British_Airways.ipynb) &nbsp;·&nbsp; [**View Visualizations**](#-visualizations) &nbsp;·&nbsp; [**Results**](#-results)

</div>

---

## 📌 Table of Contents

- [About the Project](#-about-the-project)
- [Dataset](#-dataset)
- [Pipeline Overview](#-pipeline-overview)
- [Visualizations](#-visualizations)
- [Sentiment Analysis](#-sentiment-analysis)
- [Topic Modelling](#-topic-modelling)
- [Results](#-results)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Project Structure](#-project-structure)
- [Contributing](#-contributing)
- [License](#-license)

---

## ✈️ About the Project

This project automates the collection and analysis of **100 verified British Airways passenger reviews** from [AirlineQuality.com](https://www.airlinequality.com/airline-reviews/british-airways/), running a complete NLP pipeline to surface what customers are really saying.

**Key highlights:**
- 🕷️ Multi-page web scraping with **rate-limiting** across 10 pages
- 🧹 Full data cleaning — null checks, deduplication, index reset
- 🧠 **TextBlob** polarity-based sentiment classification
- 🗂️ **LDA Topic Modelling** (Gensim) to extract 5 latent themes
- 📊 Sentiment distribution visualised with seaborn

---

## 📦 Dataset

| Field | Details |
|---|---|
| **Source** | [AirlineQuality.com](https://www.airlinequality.com/airline-reviews/british-airways/) |
| **Reviews Scraped** | 100 |
| **Pages Scraped** | 10 (10 reviews/page) |
| **Date Range** | August 2024 – May 2025 |
| **Target** | `sentiment_label` (Positive / Neutral / Negative) |

<details>
<summary><b>📋 Field Descriptions (click to expand)</b></summary>

<br/>

| Field | Type | Description |
|---|---|---|
| `date` | String | Publication date of the review (`YYYY-MM-DD`) |
| `rating` | Integer | Overall score out of 10 |
| `title` | String | Review headline / summary |
| `body` | String | Full review text |
| `stats` | Dict | Structured sub-ratings (seat comfort, cabin staff, etc.) |
| `sentiment` | Float | TextBlob polarity score (−1 to +1) *(engineered)* |
| `sentiment_label` | String | Classified label: Positive / Neutral / Negative *(engineered)* |

</details>

---

## 🔄 Pipeline Overview

```
┌──────────────────────────────────────────────────────────────┐
│                        DATA SOURCE                           │
│              AirlineQuality.com — British Airways            │
│              10 pages · 10 reviews/page · 100 total          │
└────────────────────────┬─────────────────────────────────────┘
                         │
             ┌───────────▼──────────┐
             │    Web Scraping      │
             │  requests + BS4      │
             │  date, rating, body  │  ✅ 100 reviews
             └───────────┬──────────┘
                         │
             ┌───────────▼──────────┐
             │    Data Storage      │
             │  Save to CSV         │
             │  british_airways_    │
             │  reviews.csv         │
             └───────────┬──────────┘
                         │
             ┌───────────▼──────────┐
             │    Data Cleaning     │
             │  Null check → 0      │
             │  Deduplication       │
             │  100 clean rows      │  ✅ ready
             └───────────┬──────────┘
                         │
             ┌───────────▼──────────┐
             │  Sentiment Analysis  │
             │  TextBlob polarity   │
             │  > 0.1  → Positive   │
             │  < -0.1 → Negative   │
             │  else   → Neutral    │  ✅ labelled
             └───────────┬──────────┘
                         │
             ┌───────────▼──────────┐
             │   Topic Modelling    │
             │  Gensim LDA          │
             │  5 latent topics     │
             │  passes=10           │  ✅ insights
             └──────────────────────┘
```

---

## 📊 Visualizations

### Sentiment Distribution

> The majority of reviews fall into the **Neutral** category (~48%), followed by **Positive** (~33%) and **Negative** (~19%). This highlights that while many passengers had mixed experiences, a significant portion expressed clear dissatisfaction.

<div align="center">
  <img src="images/plot_0.png" alt="Sentiment Distribution of British Airways Reviews" width="75%"/>
</div>

---

## 🧠 Sentiment Analysis

Polarity scores are computed on the full review body text using **TextBlob**:

```python
df_clean['sentiment'] = df_clean['body'].apply(
    lambda text: TextBlob(text).sentiment.polarity
)
```

Sentiment is then classified with the following thresholds:

| Polarity Score | Label |
|:---:|---|
| > 0.1 | ✅ Positive |
| < −0.1 | ❌ Negative |
| −0.1 to 0.1 | ➖ Neutral |

---

## 🗂️ Topic Modelling

An **LDA (Latent Dirichlet Allocation)** model is trained via **Gensim** to uncover 5 latent themes in the review corpus:

```python
lda_model = gensim.models.LdaModel(
    corpus, num_topics=5, id2word=dictionary, passes=10
)
```

### Extracted Topics

| Topic | Top Keywords | Likely Theme |
|:---:|---|---|
| 0 | service, seat, on, in, of, and | General Experience |
| 1 | service, seat, type, economy, cabin | Economy Class |
| 2 | seat, service, food, they, in, type | Food & Comfort |
| 3 | service, flight, seat, we, for, of | Flight Operations |
| 4 | service, to, and, was, of, in | Customer Service |

---

## 🏆 Results

<div align="center">

| Metric | Value |
|:---:|:---:|
| **Total Reviews Analysed** | **100** |
| **Positive Reviews** | **~33%** |
| **Neutral Reviews** | **~48%** |
| **Negative Reviews** | **~19%** |
| **LDA Topics Discovered** | **5** |
| **Null Values After Cleaning** | **0** |

</div>

> **Key Takeaway** — Recurring themes of **seat comfort**, **cabin service**, **food quality**, and **delays** dominate passenger sentiment, with Economy Class being the primary driver of negative reviews.

---

## 🛠️ Tech Stack

<div align="center">

| Library | Version | Purpose |
|---|---|---|
| `Python` | 3.12 | Core language |
| `requests` | Latest | HTTP page fetching |
| `BeautifulSoup4` | Latest | HTML parsing |
| `pandas` | 2.x | Data manipulation |
| `csv` | stdlib | CSV export |
| `TextBlob` | Latest | Sentiment polarity scoring |
| `Gensim` | Latest | LDA Topic Modelling |
| `matplotlib` | 3.x | Plotting |
| `seaborn` | 0.x | Statistical visualisation |

</div>

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- Jupyter Notebook or Google Colab

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/OmkarPujeri/british-airways-review-analysis.git
cd british-airways-review-analysis

# 2. Install dependencies
pip install requests beautifulsoup4 pandas textblob gensim matplotlib seaborn jupyter

# 3. Download TextBlob corpora (first-time only)
python -m textblob.download_corpora

# 4. Launch the notebook
jupyter notebook British_Airways.ipynb
```

> 💡 **Google Colab users** — the file paths default to `/content/` for Colab compatibility. Just run all cells.

---

## 📁 Project Structure

```
Birtish Airways/
│
├── 📓 British_Airways.ipynb      # Main scraping & NLP notebook
│
├── 📂 images/
│   ├── banner.jpg                # Project banner
│   └── plot_0.png                # Sentiment distribution chart
│
├── 📄 .gitignore
└── 📄 README.md
```

> ⚠️ The generated CSV (`british_airways_reviews.csv`) is excluded via `.gitignore`. Run the scraper cells to regenerate it.

---

## 🤝 Contributing

Contributions are what make the open-source community such an amazing place. Any contributions are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

<div align="center">
  <sub>Built with ❤️ by <a href="https://github.com/OmkarPujeri">Omkar Pujeri</a></sub>
</div>
