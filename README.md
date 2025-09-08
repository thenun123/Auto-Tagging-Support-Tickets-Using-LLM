# Customer Support Ticket Classification 🌐

This comprehensive project demonstrates the classification of customer support tickets from the **Twitter Customer Support dataset** into predefined categories using advanced natural language processing techniques. We explore three distinct approaches: **zero-shot learning**, **few-shot learning**, and **fine-tuning** a pre-trained language model (GPT-2). The goal is to automate the tagging of support tickets for efficient routing and management in customer service operations. 📊 The project includes data preprocessing, prompt engineering, model evaluation with multi-label metrics, and a comparative analysis of the methods. 🚀

## Table of Contents
- [Overview](#overview) ℹ️
- [Dataset](#dataset) 📋
- [Preprocessing](#preprocessing) 🛠️
- [Categories](#categories) 🏷️
- [Methodology](#methodology) 🔍
  - [Zero-Shot Learning](#zero-shot-learning) ⚡
  - [Few-Shot Learning](#few-shot-learning) 📚
  - [Fine-Tuning](#fine-tuning) 🎯
- [Evaluation](#evaluation) 📈
- [Results](#results) 🏆
  - [Metrics Comparison](#metrics-comparison) 📊
  - [Sample Predictions](#sample-predictions) 👀
- [Usage](#usage) 🖱️
- [Requirements](#requirements) 📦
- [How to Run](#how-to-run) ▶️
- [Limitations and Future Work](#limitations-and-future-work) ⚠️
- [License](#license) 📜

## Overview
Customer support teams often handle high volumes of inquiries via social media platforms like Twitter. Manual categorization can be time-consuming and error-prone. This project automates the process by classifying tweets into relevant support categories using large language models (LLMs). We use a subset of the dataset for training and evaluation, focusing on multi-label classification where tickets may belong to multiple categories. The approaches are evaluated on precision, recall, and F1-score, revealing insights into the trade-offs between no-training (zero/few-shot) and resource-intensive fine-tuning methods. 🌟

Key innovations include:
- Custom prompt engineering for zero-shot and few-shot scenarios.
- Fine-tuning GPT-2 on domain-specific data.
- Comprehensive metric calculation for multi-label tagging.

## Dataset
- **Source**: [Kaggle - Twitter Customer Support](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) (downloaded via KaggleHub).
- **Size**: Original dataset contains over 3 million tweets; we use a sampled subset of 1,000 for processing and 500 for fine-tuning.
- **Content**: Tweets directed at company support handles, including customer queries and responses. Columns include `tweet_id`, `author_id`, `inbound`, `created_at`, `text`, etc.
- **Challenges**: Noisy social media text with URLs, mentions, and abbreviations. 📋
- **Sampling**: Random sampling ensures diversity; evaluation uses held-out sets to avoid data leakage.

Example raw tweet: "@company My internet is down again! Help!"

## Preprocessing
Text cleaning is crucial for effective model performance:
- **Missing Values**: Fill empty `text` with empty strings.
- **Lowercasing**: Convert all text to lowercase for consistency.
- **URL Removal**: Regex to strip `http\S+|www\S+|https\S+`.
- **Mentions and Hashtags**: Remove `@\w+` and `\#\w+`.
- **Special Characters**: Retain only alphanumeric and spaces via `[^a-zA-Z0-9\s]`.
- **Whitespace Normalization**: Collapse multiple spaces and trim.
- **Output**: New column `cleaned_text` for processed data. 🛠️

Sample cleaned texts (from examination):
- "whats that egg website people talk about"
- "why"
- "we can assist you we recommend updating to ios 1111 if you havent had the chance to do so you can also dm us with the following link for futher support"
- "thats better than having an unstable connection that drops every 520 mins"

This step reduces noise and prepares text for LLM input.

## Categories
Based on domain analysis of sample texts, we defined 7 support categories for multi-label tagging (tickets can have 1-3 tags):
- **Billing and Payments** 💳: Issues related to charges, refunds, subscriptions.
- **Technical Support** 🔧: Device, software, or connectivity problems.
- **Service Issues/Outages** ⚠️: Network downtime, service disruptions.
- **Account Management** 👤: Login, profile, or account changes.
- **General Inquiry** ❓: Questions about policies or general info.
- **Product Information** 📦: Queries on features, availability.
- **Feedback and Suggestions** 💡: Complaints, praises, improvement ideas. 🏷️

These categories cover common support scenarios observed in the dataset.

## Methodology
### Zero-Shot Learning ⚡
- **Approach**: Direct prompting of a pre-trained LLM with category list and ticket text. No examples provided.
- **Prompt Template**: "Classify the following customer support ticket into one or more of these categories: [list]. Provide the top 3 most probable tags.\n\nTicket: [text]\n\nCategories: [list]\nTop 3 Tags:"
- **Advantages**: No training data needed; leverages LLM's general knowledge.
- **Sample Size**: 100 tickets for evaluation.

### Few-Shot Learning 📚
- **Approach**: Enhanced zero-shot with 1-3 examples per category, selected from labeled samples.
- **Example Construction**: For each category, sample tickets with manual tags and include in prompt.
- **Prompt Template**: Includes "Here are some examples:" section with formatted ticket-tag pairs, followed by the target ticket.
- **Advantages**: Provides context for output format and relevance, improving accuracy without full training.
- **Sample Size**: 100 tickets for evaluation; examples from 1,000-sampled data.

### Fine-Tuning 🎯
- **Model**: GPT-2 (base) from Hugging Face Transformers.
- **Dataset Preparation**: 500 samples formatted as "Ticket: [cleaned_text]\nTags: [comma-separated tags]".
- **Custom Dataset Class**: Handles tokenization with max_length=128; labels shifted for causal LM.
- **Training Args**: 1 epoch, batch_size=8, learning rate default, output to `./fine_tuned_model`.
- **Inference**: Generate up to 50 new tokens with beam search (num_beams=5), extract tags post-generation.
- **Device**: GPU if available (CUDA).
- **Advantages**: Adapts model to domain; potential for highest precision on similar data.
- **Challenges**: Resource-intensive; overfitting risk on small dataset.

Manual tags for training/evaluation are simulated randomly from categories for demonstration (in production, use human labeling).

## Evaluation
- **Setup**: 100 held-out samples per method; multi-label binary indicators for metrics.
- **Metrics**:
  - **Precision**: Fraction of predicted tags that are correct (weighted average).
  - **Recall**: Fraction of true tags captured in predictions (weighted average).
  - **F1-Score**: Harmonic mean of precision and recall (primary metric).
- **Function**: Custom `calculate_metrics` using scikit-learn, considering top 3 predictions.
- **Zero-Division**: Handled as 0. 📈

## Results
### Metrics Comparison 📊
| Method       | Precision | Recall  | F1-Score |
|--------------|-----------|---------|----------|
| Zero-Shot   | 0.2715   | 0.4105 | 0.3237  |
| Few-Shot    | 0.2773   | 0.4293 | 0.3356  |
| Fine-Tuned  | 0.2992   | 0.1699 | 0.2054  |

- **Best Method**: Few-shot leads with F1=0.3356, balancing precision and recall.
- **Insights**:
  - Few-shot excels in recall (captures more true tags) due to examples guiding relevance.
  - Fine-tuned has highest precision but lowest recall, possibly from overfitting or generation issues.
  - Zero-shot performs adequately but lags in both metrics.
- **Interpretation**: Few-shot is practical for quick deployment; fine-tuning may improve with more data. 🏆

### Sample Predictions 👀
From few-shot evaluation (best method):
- Original: "@257365 Oh no! Sorry to see this Carly, please..." → Predicted: ['Billing and Payments', 'Technical Support']
- Original: "@168711 Oops. Shoot us a DM with your email..." → Predicted: ['Account Management']
- Original: "@TMobileHelp @115913 Credit available on my ac..." → Predicted: ['Service Issues/Outages']

These demonstrate tag relevance to ticket content.

## Usage
1. **Download Dataset**: Automatically via KaggleHub.
2. **Preprocess**: Run cleaning script on `twcs.csv`.
3. **Generate Prompts**: Create zero/few-shot prompts.
4. **Evaluate**: Compute metrics on samples.
5. **Fine-Tune**: Train GPT-2 and predict on eval set.
6. **Load Model**: `AutoModelForCausalLM.from_pretrained("./fine_tuned_model")` for reuse. 🖱️

## Requirements
Install via pip:
```bash
pip install kagglehub pandas numpy scikit-learn re transformers torch datasets
```
- **Hardware**: GPU recommended for fine-tuning.
- **Libraries**: Transformers for LLMs; scikit-learn for metrics. 📦

## How to Run
1. **Clone Repository**:
   ```bash
   git clone <repository-url>
   cd <repository-directory>
   ```
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Download and Process Data**:
   ```bash
   python download_and_preprocess.py
   ```
4. **Run Evaluations**:
   ```bash
   python evaluate_zero_shot.py
   python evaluate_few_shot.py
   python fine_tune_and_evaluate.py
   ```
5. **View Results**: Check console output for metrics and samples. ▶️

## Limitations and Future Work ⚠️
- **Dummy Labels**: Manual tags are simulated; real project needs annotated data.
- **Model Size**: GPT-2 is small; larger models (e.g., Llama) could improve results.
- **Multi-Label Complexity**: Top-3 limit may miss nuances.
- **Future**: Integrate human-in-loop labeling, test on full dataset, add more categories, deploy as API.

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details. 📜
