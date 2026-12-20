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
| 2026-12-20T17:58:39+00:00 | 220a6233-8afe-4788-a650-62c5437a433d | GET | /health | 200 | 4.39 |
| 2026-12-20T17:58:39+00:00 | ee04a285-3022-4760-a23f-7d15c9c50222 | POST | /predict-risk | 200 | 36.24 |
| 2026-12-20T17:58:39+00:00 | 52ded3db-4155-49ef-85aa-f934d661504d | POST | /predict-risk | 200 | 24.66 |
| 2026-12-20T17:58:39+00:00 | d564ccfb-d583-4f12-9c7e-1cbf3741d51c | POST | /predict-risk | 422 | 2.68 |
| 2026-12-20T17:58:39+00:00 | 022add9f-e3a6-4722-bc31-6fbd62ea4cba | POST | /triage | 200 | 6.34 |
| 2026-12-20T17:58:39+00:00 | 8c8ee2e5-0251-4b1c-aee3-0b96ed19e4e4 | POST | /triage | 200 | 3.68 |
| 2026-12-20T17:58:39+00:00 | d4b4e44f-732b-476d-8140-b38bf58f0401 | POST | /triage | 422 | 2.39 |
| 2026-12-20T17:58:41+00:00 | 3bcaf14d-d7d9-4be9-b406-426a032a8280 | POST | /ask | 200 | 1613.95 |
| 2026-12-20T17:58:41+00:00 | 17f1eed5-1a41-4609-baa2-3702c35baa76 | POST | /ask | 200 | 47.16 |
| 2026-12-20T17:58:41+00:00 | 45f0672f-7052-4407-8e76-5de0072d16cd | POST | /ask | 422 | 2.40 |

## /predict-risk

### Request 1 - HTTP 200 - 36.24 ms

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

### Request 2 - HTTP 200 - 24.66 ms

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

### Request 3 - HTTP 422 - 2.68 ms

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

### Request 1 - HTTP 200 - 6.34 ms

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

### Request 2 - HTTP 200 - 3.68 ms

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

### Request 3 - HTTP 422 - 2.39 ms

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

### Request 1 - HTTP 200 - 1613.95 ms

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

### Request 2 - HTTP 200 - 47.16 ms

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

### Request 3 - HTTP 422 - 2.40 ms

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
| Real-time predict_one | 100 calls | 20.867 average | 20.867 average |
| Batch predict_batch | 4000 orders | 82144.510 total | 20.536 |

The batch inference function checks the first 20 in-memory probabilities against independent predict_one calls with an absolute tolerance of 1e-9 before it writes the output CSV.

- Batch mode: use for nightly scans that rank all unreviewed orders for proactive care outreach.
- Batch mode: use for bulk reconciliation after a delivery or payment incident because many orders are evaluated together.
- Real-time predict_one: use when a care agent opens one order during a live conversation and needs an immediate risk estimate.
- Real-time predict_one: use for an individual incoming order where waiting for the next batch would delay human review.

Batch output: `data/processed/batch_predictions_4000.csv`.
