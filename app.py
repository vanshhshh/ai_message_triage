"""
FastAPI Application for AI Message Triage System
Provides REST APIs for message classification and ticket management
"""

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List
from datetime import datetime
import joblib
from pathlib import Path
import uvicorn


# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class PredictRequest(BaseModel):
    text: str = Field(..., description="Message text to classify")


class PredictResponse(BaseModel):
    label: str = Field(..., description="Predicted category")
    confidence: float = Field(..., description="Prediction confidence score")


class IngestRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    
    from_: str = Field(..., alias="from", description="Sender phone/email")
    text: str = Field(..., description="Message text")


class IngestResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    
    id: int
    from_: str = Field(..., alias="from")
    text: str
    label: str
    confidence: float
    status: str
    created_at: str
    triage_required: bool


class TicketSummary(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    
    id: int
    from_: str = Field(..., alias="from")
    label: str
    status: str


class ResolveRequest(BaseModel):
    status: str = Field(..., description="New status (e.g., 'resolved')")


class ResolveResponse(BaseModel):
    id: int
    status: str
    resolved_at: str


# ============================================================================
# TICKET STORAGE (In-memory with auto-increment ID)
# ============================================================================

class TicketStore:
    """Simple in-memory ticket storage with auto-incrementing IDs."""
    
    def __init__(self):
        self.tickets = {}
        self.next_id = 1
    
    def create_ticket(self, from_: str, text: str, label: str, confidence: float) -> dict:
        """Create a new ticket and return it."""
        ticket_id = self.next_id
        self.next_id += 1
        
        ticket = {
            "id": ticket_id,
            "from": from_,
            "text": text,
            "label": label,
            "confidence": confidence,
            "status": "open",
            "created_at": datetime.utcnow().isoformat() + "Z",
            "resolved_at": None
        }
        
        self.tickets[ticket_id] = ticket
        return ticket
    
    def get_ticket(self, ticket_id: int) -> Optional[dict]:
        """Get a ticket by ID."""
        return self.tickets.get(ticket_id)
    
    def update_ticket_status(self, ticket_id: int, status: str) -> Optional[dict]:
        """Update ticket status and set resolved_at if status is 'resolved'."""
        ticket = self.tickets.get(ticket_id)
        if ticket:
            ticket["status"] = status
            if status == "resolved":
                ticket["resolved_at"] = datetime.utcnow().isoformat() + "Z"
            return ticket
        return None
    
    def list_tickets(self, label: Optional[str] = None, status: Optional[str] = None) -> List[dict]:
        """List tickets with optional filtering by label and status."""
        tickets = list(self.tickets.values())
        
        if label:
            tickets = [t for t in tickets if t["label"] == label]
        
        if status:
            tickets = [t for t in tickets if t["status"] == status]
        
        return tickets


# ============================================================================
# ML MODEL LOADER
# ============================================================================

class MLModel:
    """Wrapper for ML model and vectorizer."""
    
    def __init__(self, model_dir: str = "models"):
        self.model_path = Path(model_dir)
        self.vectorizer = None
        self.model = None
        self.load_models()
    
    def load_models(self):
        """Load the trained vectorizer and model from disk."""
        vectorizer_path = self.model_path / "vectorizer.joblib"
        model_path = self.model_path / "model.joblib"
        
        if not vectorizer_path.exists() or not model_path.exists():
            raise FileNotFoundError(
                "Model files not found. Please run 'python train.py' first."
            )
        
        print(f"Loading vectorizer from {vectorizer_path}")
        self.vectorizer = joblib.load(vectorizer_path)
        
        print(f"Loading model from {model_path}")
        self.model = joblib.load(model_path)
        
        print("Models loaded successfully!")
    
    def predict(self, text: str) -> tuple[str, float]:
        """
        Predict the label and confidence for a given text.
        Returns: (label, confidence)
        """
        # Transform text using vectorizer
        text_tfidf = self.vectorizer.transform([text])
        
        # Get prediction
        label = self.model.predict(text_tfidf)[0]
        
        # Get confidence (probability of predicted class)
        probabilities = self.model.predict_proba(text_tfidf)[0]
        confidence = float(max(probabilities))
        
        return label, confidence


# ============================================================================
# FASTAPI APP INITIALIZATION
# ============================================================================

app = FastAPI(
    title="AI Message Triage System",
    description="Automatically classify hospital messages and manage tickets",
    version="1.0.0"
)

# Initialize global instances
ticket_store = TicketStore()
ml_model = None  # Will be loaded on startup


@app.on_event("startup")
async def startup_event():
    """Load ML models when the application starts."""
    global ml_model
    try:
        ml_model = MLModel()
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
        print("Some endpoints will not work until models are trained.")


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/ml/predict", response_model=PredictResponse)
async def predict_category(request: PredictRequest):
    """
    Predict the category of a message using the ML model.
    
    Returns the predicted label and confidence score.
    """
    if ml_model is None:
        raise HTTPException(
            status_code=503,
            detail="ML models not loaded. Please run 'python train.py' first."
        )
    
    label, confidence = ml_model.predict(request.text)
    
    return PredictResponse(
        label=label,
        confidence=confidence
    )


@app.post("/messages/ingest", response_model=IngestResponse)
async def ingest_message(request: IngestRequest):
    """
    Ingest a new message, classify it, and create a ticket.
    
    The message is automatically classified using the ML model.
    If confidence is below 0.7, triage_required is set to True.
    """
    if ml_model is None:
        raise HTTPException(
            status_code=503,
            detail="ML models not loaded. Please run 'python train.py' first."
        )
    
    # Predict label and confidence
    label, confidence = ml_model.predict(request.text)
    
    # Create ticket
    ticket = ticket_store.create_ticket(
        from_=request.from_,
        text=request.text,
        label=label,
        confidence=confidence
    )
    
    # Check if manual triage is required
    triage_required = confidence < 0.7
    
    return IngestResponse(
        id=ticket["id"],
        from_=ticket["from"],
        text=ticket["text"],
        label=ticket["label"],
        confidence=ticket["confidence"],
        status=ticket["status"],
        created_at=ticket["created_at"],
        triage_required=triage_required
    )


@app.get("/tickets", response_model=List[TicketSummary])
async def list_tickets(
    label: Optional[str] = Query(None, description="Filter by label"),
    status: Optional[str] = Query(None, description="Filter by status")
):
    """
    List all tickets with optional filtering.
    
    Query parameters:
    - label: Filter by category (appointment, billing, reports, complaint)
    - status: Filter by status (open, resolved, etc.)
    """
    tickets = ticket_store.list_tickets(label=label, status=status)
    
    return [
        TicketSummary(
            id=t["id"],
            from_=t["from"],
            label=t["label"],
            status=t["status"]
        )
        for t in tickets
    ]


@app.patch("/tickets/{ticket_id}", response_model=ResolveResponse)
async def resolve_ticket(ticket_id: int, request: ResolveRequest):
    """
    Update the status of a ticket.
    
    When status is set to 'resolved', the resolved_at timestamp is automatically set.
    """
    ticket = ticket_store.update_ticket_status(ticket_id, request.status)
    
    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail=f"Ticket with ID {ticket_id} not found"
        )
    
    return ResolveResponse(
        id=ticket["id"],
        status=ticket["status"],
        resolved_at=ticket["resolved_at"] or ""
    )


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )