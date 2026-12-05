# 🎬 MoodMeter — RNN-Based Sentiment Analysis

> **Every review tells a story.**

MoodMeter is a Deep Learning-based sentiment analysis application that uses a **Simple Recurrent Neural Network (Simple RNN)** to classify movie reviews as Positive or Negative.

Inspired by the charm of vintage Indian cinema, MoodMeter combines a traditional movie-theatre aesthetic with a machine learning model to analyze the sentiment behind movie reviews.

## 🎞️ Application Preview

<!-- Add your application screenshot here -->
![MoodMeter Application](assets/homepage.png)

## ✨ Features

- **Sentiment Classification:** Classifies movie reviews into Positive or Negative categories.
- **Deep Learning Model:** Uses an Embedding Layer and Simple RNN architecture.
- **Text Preprocessing:** Converts raw text into numerical sequences using tokenization and padding.
- **Prediction Score:** Displays the model's predicted probability of positive sentiment.
- **Vintage Cinema UI:** A retro Bollywood-inspired interface built with Streamlit.
- **Real-Time Prediction:** Accepts user reviews and generates sentiment predictions.

## 🧠 Model Architecture

MoodMeter uses a Simple Recurrent Neural Network trained on the IMDB Movie Reviews Dataset.

The architecture consists of:

```text
Input Movie Review
        |
        ↓
Text Preprocessing
        |
        ↓
Embedding Layer
(Vocabulary Size: 10,000
 Embedding Dimension: 128)
        |
        ↓
Simple RNN
(128 Units, ReLU Activation)
        |
        ↓
Dense Layer
(1 Neuron)
        |
        ↓
Sigmoid Activation
        |
        ↓
Positive / Negative
```

### Model Configuration

| Component | Configuration |
|---|---|
| Dataset | IMDB Movie Reviews |
| Vocabulary Size | 10,000 |
| Maximum Sequence Length | 500 |
| Embedding Dimension | 128 |
| RNN Layer | SimpleRNN |
| RNN Units | 128 |
| RNN Activation | ReLU |
| Output Layer | Dense (1 neuron) |
| Output Activation | Sigmoid |
| Loss Function | Binary Crossentropy |
| Optimizer | Adam |
| Regularization | Early Stopping |

## 📊 Model Performance

The trained model was evaluated on the IMDB test dataset containing 25,000 reviews.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | **83.88%** |
| Precision | 83.90% |
| Recall | 83.86% |
| F1-Score | 83.88% |

The model achieved an accuracy of **83.88%** on unseen test reviews.

## 🛠️ Technologies Used

- **Python** — Programming language
- **TensorFlow / Keras** — Deep Learning and model development
- **NumPy** — Numerical computations
- **Scikit-learn** — Model evaluation
- **Matplotlib / Seaborn** — Data visualization
- **Streamlit** — Web application development

## 📂 Project Structure

```text
MoodMeter/
│
├── app.py
├── rnn_imdb.h5
├── requirements.txt
├── README.md
├── .gitignore
│
├── notebooks/
│   ├── embedding.ipynb
│   ├── rnn.ipynb
│   └── prediction.ipynb
│
└── assets/
    ├── homepage.png
    └── prediction.png
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

```bash
cd MoodMeter
```

### 2. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Ensure the Trained Model Is Available

Place `rnn_imdb.h5` in the root directory alongside `app.py`.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## 🔍 How It Works

1. The user enters a movie review through the Streamlit interface.
2. The text is converted into lowercase tokens.
3. Words are mapped to their corresponding integer indices.
4. Unknown words are handled using the IMDB unknown-token convention.
5. The sequence is padded to a fixed length of 500.
6. The trained Embedding and Simple RNN layers process the sequence.
7. The sigmoid output generates a probability.
8. The application classifies the review as Positive or Negative using a threshold of 0.5.

## 🚀 Future Improvements

- Experiment with LSTM and GRU architectures.
- Improve text preprocessing and tokenization.
- Investigate training instability and optimize model performance.
- Add prediction history and sample reviews.
- Improve the application's interactive features.

## 👨‍💻 Author

**Samarth Nalkar**

Electrical Engineering Undergraduate | Machine Learning & Deep Learning Enthusiast

---

*Some stories stay with us forever. 🎬*