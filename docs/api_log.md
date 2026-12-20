# Part F - API Request and Performance Evidence

## Server command

The server was started locally in a separate terminal using:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

The following request/response pairs and durations were captured by `src/capture_api_evidence.py` against the running localhost server. Request bodies are shown here for the assignment; the application request log continues to store metadata only.

## API Request Log

Operational request metadata is appended below by the FastAPI middleware; request bodies are deliberately excluded from this operational log.

| UTC timestamp | Request ID | Method | Path | Status | Duration (ms) |
|---|---|---|---|---:|---:|
| 2026-12-20T17:28:51+00:00 | 448180fa-07a3-45ed-861f-1073389c6eb2 | GET | /health | 200 | 3.95 |
| 2026-12-20T17:28:51+00:00 | fe7ae28b-993b-4096-9ae8-cc7e1b77bdfd | POST | /predict-risk | 200 | 43.13 |
| 2026-12-20T17:28:51+00:00 | 530c9d75-87af-4d0a-be2d-892eacdeaa5d | POST | /predict-risk | 200 | 28.26 |
| 2026-12-20T17:28:51+00:00 | 4c28b63d-1c9f-4551-b917-7036a9da7e00 | POST | /predict-risk | 422 | 2.18 |
| 2026-12-20T17:28:51+00:00 | 38d2cb41-8d7d-417a-95f3-d1e2ff50f761 | POST | /triage | 200 | 5.79 |
| 2026-12-20T17:28:51+00:00 | f8f8dc08-e3fe-4923-8460-b58c77e1d702 | POST | /triage | 200 | 2.95 |
| 2026-12-20T17:28:51+00:00 | 7040b8ee-cb99-47ed-8dd7-558f85a8b361 | POST | /triage | 422 | 1.80 |
| 2026-12-20T17:28:53+00:00 | 2529ddc3-1bd6-4352-b51d-399d0eb30838 | POST | /ask | 200 | 1400.38 |
| 2026-12-20T17:28:53+00:00 | 3efafd7b-4036-4655-a5b7-1f0c6db39d2e | POST | /ask | 200 | 59.15 |
| 2026-12-20T17:28:53+00:00 | 0af65364-8c21-4702-acd7-38dc91fe9e6f | POST | /ask | 422 | 2.57 |

## /predict-risk

### Request 1 - HTTP 200 - 43.13 ms

**Request JSON**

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

**Response JSON**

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

### Request 2 - HTTP 200 - 28.26 ms

**Request JSON**

```json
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
```

**Response JSON**

```json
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
```

### Request 3 - HTTP 422 - 2.18 ms

**Request JSON**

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

**Response JSON**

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

## /triage

### Request 1 - HTTP 200 - 5.79 ms

**Request JSON**

```json
{
  "ticket_text": "My refund has not arrived after seven days."
}
```

**Response JSON**

```json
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
```

### Request 2 - HTTP 200 - 2.95 ms

**Request JSON**

```json
{
  "ticket_text": "The app freezes whenever I open the cart."
}
```

**Response JSON**

```json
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
```

### Request 3 - HTTP 422 - 1.80 ms

**Request JSON**

```json
{
  "ticket_text": "   "
}
```

**Response JSON**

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

## /ask

### Request 1 - HTTP 200 - 1400.38 ms

**Request JSON**

```json
{
  "message": "How long does a UPI refund take after approval?",
  "session_id": "evidence-upi"
}
```

**Response JSON**

```json
{
  "status": "success",
  "session_id": "evidence-upi",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] [P02]",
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
          "top1_score": 0.694983,
          "sufficient": true,
          "policy_reference": "P02",
          "top_results": [
            {
              "chunk_id": "SECTION_P02",
              "policy_id": "P02",
              "policy_ids": [
                "P02"
              ],
              "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
              "score": 0.694983
            },
            {
              "chunk_id": "SECTION_P05",
              "policy_id": "P05",
              "policy_ids": [
                "P05"
              ],
              "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
              "score": 0.382941
            },
            {
              "chunk_id": "SECTION_P01",
              "policy_id": "P01",
              "policy_ids": [
                "P01"
              ],
              "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
              "score": 0.380162
            }
          ]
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
        "response": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] [P02]"
      }
    }
  ]
}
```

### Request 2 - HTTP 200 - 59.15 ms

**Request JSON**

```json
{
  "message": "Can I use two promo codes?",
  "session_id": "evidence-promo"
}
```

**Response JSON**

```json
{
  "status": "success",
  "session_id": "evidence-promo",
  "answer": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] [P08]",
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
          "top1_score": 0.654813,
          "sufficient": true,
          "policy_reference": "P08",
          "top_results": [
            {
              "chunk_id": "SECTION_P08",
              "policy_id": "P08",
              "policy_ids": [
                "P08"
              ],
              "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.",
              "score": 0.654813
            },
            {
              "chunk_id": "SECTION_P06",
              "policy_id": "P06",
              "policy_ids": [
                "P06"
              ],
              "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.",
              "score": 0.286476
            },
            {
              "chunk_id": "SECTION_P09",
              "policy_id": "P09",
              "policy_ids": [
                "P09"
              ],
              "text": "## P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.",
              "score": 0.263001
            }
          ]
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
        "response": "Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] [P08]"
      }
    }
  ]
}
```

### Request 3 - HTTP 422 - 2.57 ms

**Request JSON**

```json
{
  "message": "   ",
  "session_id": "evidence-invalid"
}
```

**Response JSON**

```json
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
```

## Batch versus real-time prediction

| Mode | Calls / records | Total or average time (ms) | Per-order time (ms) |
|---|---:|---:|---:|
| Real-time predict_one | 100 calls | 27.105 average | 27.105 average |
| Batch predict_batch | 4000 orders | 107108.892 total | 26.777 |

The batch inference function checks the first 20 in-memory probabilities against independent predict_one calls with an absolute tolerance of 1e-9 before it writes the output CSV.

- Batch mode: use for nightly scans that rank all unreviewed orders for proactive care outreach.
- Batch mode: use for bulk reconciliation after a delivery or payment incident because many orders are evaluated together.
- Real-time predict_one: use when a care agent opens one order during a live conversation and needs an immediate risk estimate.
- Real-time predict_one: use for an individual incoming order where waiting for the next batch would delay human review.

Batch output: `data/processed/batch_predictions_4000.csv`.
