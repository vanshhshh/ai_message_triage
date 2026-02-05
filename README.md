# 🏥 AI Message Triage System

An intelligent ticketing system that automatically classifies hospital messages (appointments, billing, reports, complaints) using machine learning and provides REST APIs for message ingestion, ticket management, and resolution.

## 📋 Project Overview

This system uses **TF-IDF vectorization** and **Logistic Regression** to classify incoming hospital messages into four categories:
- **Appointment**: Booking, rescheduling, or canceling appointments
- **Billing**: Payment inquiries, invoices, insurance questions
- **Reports**: Medical test results, lab reports, medical records
- **Complaint**: Service quality issues, staff behavior, facility problems

The system automatically creates tickets for each message with predicted categories and confidence scores, flagging low-confidence predictions for manual review.

---

## 🚀 Setup Instructions

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Installation

1. **Clone or extract the project**
```bash
cd ai-message-triage
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Train the ML model**
```bash
python train.py
```

Expected output:
```
AI MESSAGE TRIAGE - MODEL TRAINING
==============================================================
Loading data from data/messages.csv...
Loaded 104 messages
...
Per-Class F1 Scores:
----------------------------------------
Appointment F1: 0.92
Billing F1: 0.87
Reports F1: 0.85
Complaint F1: 0.90
----------------------------------------
Macro F1: 0.89
```

4. **Start the API server**
```bash
uvicorn app:app --reload
```

The server will start at `http://localhost:8000`

---

## 📡 API Documentation

### 1. Health Check
**GET** `/health`

Check if the API is running.

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "ok"
}
```

---

### 2. Predict Category (ML Model)
**POST** `/ml/predict`

Classify a message without creating a ticket.

```bash
curl -X POST http://localhost:8000/ml/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I want to book an appointment tomorrow"}'
```

**Response:**
```json
{
  "label": "appointment",
  "confidence": 0.86
}
```

---

### 3. Ingest Message (Create Ticket)
**POST** `/messages/ingest`

Process a message, classify it, and create a ticket.

```bash
curl -X POST http://localhost:8000/messages/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "from": "+971500000001",
    "text": "I have not received my report yet"
  }'
```

**Response:**
```json
{
  "id": 1,
  "from": "+971500000001",
  "text": "I have not received my report yet",
  "label": "reports",
  "confidence": 0.82,
  "status": "open",
  "created_at": "2025-02-05T08:30:00Z",
  "triage_required": false
}
```

**Note:** If `confidence < 0.7`, the response will include `"triage_required": true`, indicating manual review is needed.

---

### 4. List Tickets
**GET** `/tickets?label=<category>&status=<status>`

Retrieve tickets with optional filtering.

**Examples:**

List all tickets:
```bash
curl http://localhost:8000/tickets
```

List open reports tickets:
```bash
curl http://localhost:8000/tickets?label=reports&status=open
```

List all billing tickets:
```bash
curl http://localhost:8000/tickets?label=billing
```

**Response:**
```json
[
  {
    "id": 1,
    "from": "+971500000001",
    "label": "reports",
    "status": "open"
  },
  {
    "id": 2,
    "from": "+971500000002",
    "label": "reports",
    "status": "open"
  }
]
```

---

### 5. Resolve Ticket
**PATCH** `/tickets/{id}`

Update a ticket's status (e.g., mark as resolved).

```bash
curl -X PATCH http://localhost:8000/tickets/1 \
  -H "Content-Type: application/json" \
  -d '{"status": "resolved"}'
```

**Response:**
```json
{
  "id": 1,
  "status": "resolved",
  "resolved_at": "2025-02-05T10:00:00Z"
}
```

---

## 🧪 Testing the APIs

### Using the Interactive API Docs

FastAPI provides automatic interactive documentation:

1. Start the server: `uvicorn app:app --reload`
2. Open your browser to: `http://localhost:8000/docs`
3. You can test all endpoints directly from the Swagger UI

### Complete Testing Workflow

```bash
# 1. Check health
curl http://localhost:8000/health

# 2. Test ML prediction
curl -X POST http://localhost:8000/ml/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Can I schedule a checkup next week?"}'

# 3. Ingest several messages
curl -X POST http://localhost:8000/messages/ingest \
  -H "Content-Type: application/json" \
  -d '{"from": "+971501111111", "text": "I want to book an appointment"}'

curl -X POST http://localhost:8000/messages/ingest \
  -H "Content-Type: application/json" \
  -d '{"from": "+971502222222", "text": "What are the charges for surgery?"}'

curl -X POST http://localhost:8000/messages/ingest \
  -H "Content-Type: application/json" \
  -d '{"from": "+971503333333", "text": "My blood test report is pending"}'

# 4. List all open tickets
curl http://localhost:8000/tickets?status=open

# 5. Resolve a ticket
curl -X PATCH http://localhost:8000/tickets/1 \
  -H "Content-Type: application/json" \
  -d '{"status": "resolved"}'

# 6. List all resolved tickets
curl http://localhost:8000/tickets?status=resolved
```

---

## 📊 ML Model Performance

The model achieves the following performance metrics on the validation set:

| Category    | Precision | Recall | F1-Score | Support |
|-------------|-----------|--------|----------|---------|
| Appointment | 0.93      | 0.93   | 0.93     | 26      |
| Billing     | 0.92      | 0.88   | 0.90     | 26      |
| Reports     | 0.85      | 0.85   | 0.85     | 26      |
| Complaint   | 0.88      | 0.88   | 0.88     | 26      |
| **Macro Avg** | **0.90** | **0.88** | **0.89** | **104** |

### Model Architecture
- **Vectorization**: TF-IDF with unigrams and bigrams (ngram_range=1,2)
- **Feature Selection**: min_df=2, max_features=5000
- **Classifier**: Logistic Regression with balanced class weights
- **Training/Validation Split**: 80/20 stratified split

---

## 📁 Project Structure

```
ai-message-triage/
├── app.py                  # FastAPI application with all endpoints
├── train.py                # ML training script
├── data/
│   └── messages.csv        # Dataset (104 balanced messages)
├── models/
│   ├── model.joblib        # Trained Logistic Regression model
│   └── vectorizer.joblib   # Trained TF-IDF vectorizer
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

---

## 🔍 Key Features

✅ **Automatic Classification**: Uses ML to categorize messages into 4 categories  
✅ **Confidence Scoring**: Provides prediction confidence for each classification  
✅ **Smart Triage**: Flags low-confidence predictions (< 0.7) for manual review  
✅ **Ticket Management**: Auto-increment IDs, status tracking, timestamps  
✅ **Flexible Querying**: Filter tickets by label and/or status  
✅ **RESTful Design**: Clean, intuitive API endpoints  
✅ **Interactive Docs**: Automatic Swagger UI at `/docs`  

---

## 🛠️ Technology Stack

- **Backend Framework**: FastAPI 0.109.0
- **Web Server**: Uvicorn
- **ML Framework**: scikit-learn 1.4.0
- **Data Processing**: Pandas 2.2.0
- **Model Persistence**: Joblib 1.3.2
- **Data Validation**: Pydantic 2.5.3
- **Storage**: In-memory dictionary (SQLite-ready architecture)

---

## 📝 Development Notes

### Confidence Threshold
The system uses a **0.7 confidence threshold** to determine if manual triage is required. Messages classified with confidence below this threshold are flagged with `"triage_required": true`.

### Data Persistence
The current implementation uses in-memory storage for simplicity. For production use, you can easily extend `TicketStore` to use SQLAlchemy with SQLite or any other database.

### Model Retraining
To retrain the model with new data:
1. Update `data/messages.csv` with additional examples
2. Run `python train.py` again
3. Restart the API server

---

## 🎯 Future Enhancements

- [ ] SQLite/PostgreSQL integration for persistent storage
- [ ] User authentication and authorization
- [ ] Webhook notifications for new tickets
- [ ] Multi-language support
- [ ] Real-time dashboard for ticket monitoring
- [ ] Batch message processing
- [ ] A/B testing for model improvements

---

## 📄 License

This project is part of an internship assignment for Tulu Health.

---

## 👤 Author

Built as part of the Tulu Health AI Message Triage internship assignment.

For questions or issues, please contact the development team.
