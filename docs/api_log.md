# Part F - API Request and Performance Evidence

## Server command

The server was started locally in a separate terminal using:

\`\`\`bash
uvicorn app:app --host 127.0.0.1 --port 8000
\`\`\`

The following request/response pairs and durations were captured by \`src/capture_api_evidence.py\` against the running localhost server. Request bodies are shown here for the assignment; the application request log continues to store metadata only.

## /predict-risk

### Request 1 - HTTP 200 - 41.06 ms

**Request JSON**

\`\`\`json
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
\`\`\`

**Response JSON**

\`\`\`json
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
\`\`\`

### Request 2 - HTTP 200 - 28.15 ms

**Request JSON**

\`\`\`json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
\`\`\`

**Response JSON**

\`\`\`json
{
  "status": "success",
  "prediction": {
    "refund_risk_probability": 0.289579,
    "risk_level": "NORMAL",
    "high_risk": false,
    "decision_threshold": 0.5,
    "model_version": "v2",
    "model_name": "XGBoost Tuned",
    "order_id": "ORD001259"
  }
}
\`\`\`

### Request 3 - HTTP 422 - 2.03 ms

**Request JSON**

\`\`\`json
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
\`\`\`

**Response JSON**

\`\`\`json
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
\`\`\`

## /triage

### Request 1 - HTTP 200 - 5.46 ms

**Request JSON**

\`\`\`json
{
  "ticket_text": "My refund has not arrived after seven days."
}
\`\`\`

**Response JSON**

\`\`\`json
{
  "status": "success",
  "classification": {
    "category": "refund_status",
    "confidence": 0.894,
    "probabilities": {
      "app_or_account": 0.0215,
      "food_quality": 0.0171,
      "late_delivery": 0.0516,
      "payment_failure": 0.0096,
      "refund_status": 0.894,
      "wrong_or_missing_item": 0.0062
    }
  }
}
\`\`\`

### Request 2 - HTTP 200 - 2.74 ms

**Request JSON**

\`\`\`json
{
  "ticket_text": "The app freezes whenever I open the cart."
}
\`\`\`

**Response JSON**

\`\`\`json
{
  "status": "success",
  "classification": {
    "category": "app_or_account",
    "confidence": 0.9691,
    "probabilities": {
      "app_or_account": 0.9691,
      "food_quality": 0.0139,
      "late_delivery": 0.0028,
      "payment_failure": 0.0023,
      "refund_status": 0.0046,
      "wrong_or_missing_item": 0.0072
    }
  }
}
\`\`\`

### Request 3 - HTTP 422 - 1.78 ms

**Request JSON**

\`\`\`json
{
  "ticket_text": "   "
}
\`\`\`

**Response JSON**

\`\`\`json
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
\`\`\`

## /ask

### Request 1 - HTTP 200 - 1343.51 ms

**Request JSON**

\`\`\`json
{
  "message": "How long does a UPI refund take after approval?",
  "session_id": "evidence-upi"
}
\`\`\`

**Response JSON**

\`\`\`json
{
  "status": "success",
  "session_id": "evidence-upi",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "Identify the customer's request and any known order context.",
      "action": "PERCEIVE",
      "action_input": {
        "message": "How long does a UPI refund take after approval?"
      },
      "observation": {
        "order_id": null,
        "order_reference": false,
        "delay_intent": false,
        "risk_intent": false,
        "ticket_category": "refund_status",
        "malformed_order_id": false,
        "extracted_facts": {}
      }
    },
    {
      "thought": "Choose the smallest relevant tool plan for this request.",
      "action": "REASON",
      "action_input": {
        "message": "How long does a UPI refund take after approval?",
        "order_id": null
      },
      "observation": {
        "plan": [
          {
            "tool": "search_policy",
            "input": {
              "query": "How long does a UPI refund take after approval?"
            }
          }
        ],
        "explanation": "Selected tools according to the customer request."
      }
    },
    {
      "thought": "Execute search_policy to obtain relevant customer-care information.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a UPI refund take after approval?"
      },
      "observation": {
        "status": "success",
        "tool": "search_policy",
        "data": {
          "query": "How long does a UPI refund take after approval?",
          "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
          "top1_score": 0.65224,
          "sufficient": true,
          "policy_reference": "P02"
        }
      }
    },
    {
      "thought": "Review the tool observations and provide a grounded response.",
      "action": "OBSERVE",
      "action_input": {
        "tool_names": [
          "search_policy"
        ]
      },
      "observation": {
        "response": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
      }
    }
  ]
}
\`\`\`

### Request 2 - HTTP 200 - 56.28 ms

**Request JSON**

\`\`\`json
{
  "message": "Can I use two promo codes?",
  "session_id": "evidence-promo"
}
\`\`\`

**Response JSON**

\`\`\`json
{
  "status": "success",
  "session_id": "evidence-promo",
  "answer": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]",
  "trace": [
    {
      "thought": "Identify the customer's request and any known order context.",
      "action": "PERCEIVE",
      "action_input": {
        "message": "Can I use two promo codes?"
      },
      "observation": {
        "order_id": null,
        "order_reference": false,
        "delay_intent": false,
        "risk_intent": false,
        "ticket_category": "app_or_account",
        "malformed_order_id": false,
        "extracted_facts": {}
      }
    },
    {
      "thought": "Choose the smallest relevant tool plan for this request.",
      "action": "REASON",
      "action_input": {
        "message": "Can I use two promo codes?",
        "order_id": null
      },
      "observation": {
        "plan": [
          {
            "tool": "search_policy",
            "input": {
              "query": "Can I use two promo codes?"
            }
          }
        ],
        "explanation": "Selected tools according to the customer request."
      }
    },
    {
      "thought": "Execute search_policy to obtain relevant customer-care information.",
      "action": "search_policy",
      "action_input": {
        "query": "Can I use two promo codes?"
      },
      "observation": {
        "status": "success",
        "tool": "search_policy",
        "data": {
          "query": "Can I use two promo codes?",
          "answer": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]",
          "top1_score": 0.660147,
          "sufficient": true,
          "policy_reference": "P08"
        }
      }
    },
    {
      "thought": "Review the tool observations and provide a grounded response.",
      "action": "OBSERVE",
      "action_input": {
        "tool_names": [
          "search_policy"
        ]
      },
      "observation": {
        "response": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]"
      }
    }
  ]
}
\`\`\`

### Request 3 - HTTP 422 - 2.29 ms

**Request JSON**

\`\`\`json
{
  "message": "   ",
  "session_id": "evidence-invalid"
}
\`\`\`

**Response JSON**

\`\`\`json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "message"
      ],
      "msg": "Value error, message cannot be blank.",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
\`\`\`

## Batch versus real-time prediction

| Mode | Calls / records | Total or average time (ms) | Per-order time (ms) |
|---|---:|---:|---:|
| Real-time predict_one | 100 calls | 26.034 average | 26.034 average |
| Batch predict_batch | 4000 orders | 102755.496 total | 25.689 |

The batch inference function checks the first 20 in-memory probabilities against independent predict_one calls with an absolute tolerance of 1e-9 before it writes the output CSV.

- Batch mode: use for nightly scans that rank all unreviewed orders for proactive care outreach.
- Batch mode: use for bulk reconciliation after a delivery or payment incident because many orders are evaluated together.
- Real-time predict_one: use when a care agent opens one order during a live conversation and needs an immediate risk estimate.
- Real-time predict_one: use for an individual incoming order where waiting for the next batch would delay human review.

Batch output: \`data/processed/batch_predictions_4000.csv\`.


## API Request Log

Operational request metadata is appended below by the FastAPI middleware; request bodies are deliberately excluded from this operational log.

| UTC timestamp | Request ID | Method | Path | Status | Duration (ms) |
|---|---|---|---|---:|---:|
