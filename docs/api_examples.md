# API Request and Response Examples

These examples were captured by executing the application with FastAPI TestClient.

The order data comes from the project's synthetic cleaned dataset.

## /predict-risk

**HTTP status:** 200
**Measured duration:** Not recorded in this refreshed response. See `performance_benchmark.md` for benchmark measurements.

**Request**
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

**Response**
```json
{
  "status": "success",
  "prediction": {
    "refund_risk_probability": 0.746194,
    "risk_level": "HIGH",
    "high_risk": true,
    "decision_threshold": 0.5,
    "model_version": "v2",
    "model_name": "XGBoost Tuned",
    "order_id": "ORD001627"
  }
}
```

## /triage

**HTTP status:** 200
**Measured duration:** 2.46 ms

**Request**
```json
{
  "ticket_text": "My UPI refund has not arrived after seven days."
}
```

**Response**
```json
{
  "status": "success",
  "classification": {
    "category": "refund_status",
    "confidence": 0.729,
    "probabilities": {
      "app_or_account": 0.0492,
      "food_quality": 0.0363,
      "late_delivery": 0.1105,
      "payment_failure": 0.0577,
      "refund_status": 0.729,
      "wrong_or_missing_item": 0.0174
    }
  }
}
```

## /ask

**HTTP status:** 200
**Measured duration:** 3163.15 ms

**Request**
```json
{
  "query": "How long does a UPI refund take after approval?"
}
```

**Response**
```json
{
  "status": "success",
  "policy_answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "sufficient": true,
  "top1_score": 0.65224,
  "policy_reference": "P02"
}
```

## Invalid request examples

### /predict-risk — HTTP 422

**Request**
```json
{
  "order_id": "ORD001627",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

**Response**
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD001627",
        "order_date": "2026-03-16",
        "order_hour": 22,
        "city": "Mumbai",
        "city_tier": "Metro",
        "cuisine_category": "Biryani",
        "membership_level": "Silver",
        "payment_mode": "UPI",
        "weather": "Clear",
        "items_count": 4,
        "order_value_inr": 864,
        "delivery_distance_km": 3.0,
        "promised_eta_min": 33,
        "actual_delivery_min": 57,
        "restaurant_rating": 3.4,
        "customer_age": 29.0,
        "customer_tenure_days": 654,
        "orders_last_90d": 4,
        "avg_order_value_inr": 766,
        "is_high_value_order": true
      }
    }
  ]
}
```

### /predict-risk — HTTP 422

**Request**
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true,
  "refund_requested": 0
}
```

**Response**
```json
{
  "detail": [
    {
      "type": "extra_forbidden",
      "loc": [
        "body",
        "refund_requested"
      ],
      "msg": "Extra inputs are not permitted",
      "input": 0
    }
  ]
}
```

### /triage — HTTP 422

**Request**
```json
{
  "ticket_text": "   "
}
```

**Response**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "Value error, ticket_text cannot be blank.",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

### /ask — HTTP 422

**Request**
```json
{
  "query": "   "
}
```

**Response**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "query"
      ],
      "msg": "Value error, query cannot be blank.",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```
