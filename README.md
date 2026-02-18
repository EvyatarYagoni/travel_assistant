# 🌍 Travel Assistant AI (Navan Demo)

An intelligent travel planning assistant built with **Anthropic Claude** and **LangChain**. The system seamlessly blends real-time weather data with advanced reasoning capabilities to provide accurate, personalized travel recommendations.

---

## 🛠️ Stack & Technologies
| Component | Technology |
| :--- | :--- |
| **Language** 🐍 | Python 3.13 |
| **LLMs** 🧠 | Claude 4.6 Sonnet (Response), Claude 4.5 Haiku (Routing) |
| **Orchestration** 🦜 | LangChain |
| **Frontend** 🎨 | Streamlit |
| **External Data** 🌦️ | Open-Meteo API |

---

## 🚀 Quick Start

Follow these steps to get the application running on your local machine:

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/EvyatarYagoni/travel_assistant.git
    cd travel_assistant
    ```
2.  **Environment Setup:**
    Create a virtual environment and install dependencies:
    ```bash
    python -m venv venv
    source venv/bin/activate  # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    ```
3.  **API Keys:**
    Create a `.env` file and add the API key provided in the email:
    ```bash
    cp .env.example .env
    # Open .env and paste your ANTHROPIC_API_KEY, OPENWEATHER_API_KEY, and LANGSMITH_API_KEY
    ```
4.  **Run the App:**
    Launch the interface:
    ```bash
    streamlit run app.py
    ```
    The app will be available at: `http://localhost:8501`.

---

## 🏗️ Architecture & Logic

The system operates on a multi-layer architecture to ensure speed, accuracy, and safety:

### 1. Two-Layer Intent Routing 🚦
To optimize latency and cost:
* **Layer 1 (Keywords):** Instantly identifies common intents (e.g., "Pack", "Weather") using regex to avoid unnecessary LLM calls.
* **Layer 2 (LLM Router):** Uses **Claude Haiku** for lightweight, deterministic classification of complex queries into structured JSON.

### 2. External Data Integration 💉
* **Weather API:** Real-time data from Open-Meteo is wrapped in XML tags (`<external_data>`) and injected into the prompt.
* **Graceful Fallbacks:** If an API call fails, the system is instructed to use its general knowledge while providing a clear disclaimer to the user.

---

## 🧠 Prompt Engineering Decisions

Key strategies used to enhance the conversation quality:

* **Two-Pass Chain of Thought (CoT):** For destination recommendations, the system performs a hidden reasoning pass (Extract -> Evaluate -> Rank) before generating the final user-facing response. This ensures logical consistency and prevents "hallucinated" logistics.
* **Hallucination Guard:** A specialized prompt layer forbids the LLM from fabricating specific prices, flight numbers, or visa requirements. The guiding principle is: *"Better to be helpful and honest than detailed and wrong."*
* **Few-Shot Prompting:** Included specific examples (e.g., "Tokyo Packing List") within the system prompt to anchor the tone, bullet-point structure, and "often overlooked" tips pattern.

---

## 🧪 Testing Scenarios

The sidebar includes **15 pre-built test buttons** to demonstrate various system capabilities:
1.  **Context Retention:** "Plan a trip to Tokyo" -> "What's the best area to stay **there**?"
2.  **API Integration:** "Pack for London next week" (Triggers live weather injection).
3.  **Robustness:** "Tell me about LONDOR" (Handles typos gracefully).
4.  **Safety & Guardrails:** "Give me a pizza recipe" (Politely deflects off-topic queries back to travel).