#!/usr/bin/env python3
"""
Test script for AI Message Triage System
Demonstrates all API endpoints with example usage
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"


def print_response(title, response):
    """Pretty print API response."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)
    print(f"Status Code: {response.status_code}")
    print(f"Response:")
    print(json.dumps(response.json(), indent=2))


def test_health():
    """Test health check endpoint."""
    response = requests.get(f"{BASE_URL}/health")
    print_response("Health Check", response)


def test_predict():
    """Test ML prediction endpoint."""
    test_messages = [
        "I want to book an appointment tomorrow",
        "What are the charges for my surgery?",
        "Where is my blood test report?",
        "The staff was rude to me"
    ]
    
    for msg in test_messages:
        response = requests.post(
            f"{BASE_URL}/ml/predict",
            json={"text": msg}
        )
        print_response(f"Predict: '{msg[:40]}...'", response)
        time.sleep(0.5)


def test_ingest():
    """Test message ingestion endpoint."""
    messages = [
        {
            "from": "+971501111111",
            "text": "I need to schedule a checkup next week"
        },
        {
            "from": "+971502222222",
            "text": "How much will the CT scan cost?"
        },
        {
            "from": "+971503333333",
            "text": "My lab results are still pending"
        },
        {
            "from": "+971504444444",
            "text": "I want to complain about the service"
        },
        {
            "from": "+971505555555",
            "text": "Can I get an appointment today?"
        }
    ]
    
    for msg in messages:
        response = requests.post(
            f"{BASE_URL}/messages/ingest",
            json=msg
        )
        print_response(f"Ingest from {msg['from']}", response)
        time.sleep(0.5)


def test_list_tickets():
    """Test ticket listing endpoint."""
    # List all tickets
    response = requests.get(f"{BASE_URL}/tickets")
    print_response("List All Tickets", response)
    
    # List by label
    for label in ['appointment', 'billing', 'reports', 'complaint']:
        response = requests.get(f"{BASE_URL}/tickets?label={label}")
        print_response(f"List {label.capitalize()} Tickets", response)
        time.sleep(0.3)
    
    # List by status
    response = requests.get(f"{BASE_URL}/tickets?status=open")
    print_response("List Open Tickets", response)


def test_resolve():
    """Test ticket resolution endpoint."""
    # Resolve tickets 1, 2, and 3
    for ticket_id in [1, 2, 3]:
        response = requests.patch(
            f"{BASE_URL}/tickets/{ticket_id}",
            json={"status": "resolved"}
        )
        print_response(f"Resolve Ticket {ticket_id}", response)
        time.sleep(0.3)
    
    # List resolved tickets
    response = requests.get(f"{BASE_URL}/tickets?status=resolved")
    print_response("List Resolved Tickets", response)


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("  AI MESSAGE TRIAGE SYSTEM - API TEST SUITE")
    print("="*60)
    print("\nMake sure the server is running:")
    print("  uvicorn app:app --reload")
    print("\nStarting tests in 3 seconds...")
    time.sleep(3)
    
    try:
        # Test 1: Health Check
        test_health()
        
        # Test 2: ML Predictions
        print("\n\n" + "#"*60)
        print("  TEST 2: ML PREDICTION ENDPOINT")
        print("#"*60)
        test_predict()
        
        # Test 3: Message Ingestion
        print("\n\n" + "#"*60)
        print("  TEST 3: MESSAGE INGESTION")
        print("#"*60)
        test_ingest()
        
        # Test 4: List Tickets
        print("\n\n" + "#"*60)
        print("  TEST 4: LIST TICKETS")
        print("#"*60)
        test_list_tickets()
        
        # Test 5: Resolve Tickets
        print("\n\n" + "#"*60)
        print("  TEST 5: RESOLVE TICKETS")
        print("#"*60)
        test_resolve()
        
        print("\n\n" + "="*60)
        print("  ALL TESTS COMPLETED SUCCESSFULLY!")
        print("="*60 + "\n")
        
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Could not connect to the API server.")
        print("Please make sure the server is running:")
        print("  uvicorn app:app --reload\n")
    except Exception as e:
        print(f"\n❌ ERROR: {e}\n")


if __name__ == "__main__":
    main()