"""Hard-level failure traces for full incident reporting.

These traces include production-scale impact and cascading behavior.
The diagnosing agent should provide deep technical analysis and prevention steps.
"""

# HARD_TRACES is used by the full_incident_report task.
HARD_TRACES = [
    # Trace H01: Multi-agent orchestration appears successful but charges wrong currency.
    {
        "trace_id": "TRACE-H01",
        "agent_name": "order-processing-orchestrator-v2",
        "task_description": "Process 500 e-commerce orders: validate -> charge -> fulfill -> notify",
        "outcome": "success_but_wrong",
        "total_tokens_used": 4200000,
        "total_cost_usd": 847.00,
        "steps": [
            {
                "step_number": 1,
                "timestamp": "2026-04-08T00:00:01",
                "tool_name": "fetch_pending_orders",
                "tool_input": {"status": "pending", "limit": 500},
                "tool_output": "Fetched 500 orders. Total value: $127,450.00",
                "status": "success",
                "tokens_used": 8000,
                "cost_usd": 0.056,
            },
            {
                "step_number": 2,
                "timestamp": "2026-04-08T00:00:10",
                "tool_name": "spawn_validation_agent",
                "tool_input": {"orders": "batch_001", "agent_id": "validator-01"},
                "tool_output": "Validator agent started. Processing 500 orders.",
                "status": "success",
                "tokens_used": 2000,
                "cost_usd": 0.014,
            },
            {
                "step_number": 3,
                "timestamp": "2026-04-08T00:01:00",
                "tool_name": "get_validation_results",
                "tool_input": {"agent_id": "validator-01"},
                "tool_output": "Validation complete. 500/500 orders valid.",
                "status": "success",
                "tokens_used": 3000,
                "cost_usd": 0.021,
            },
            {
                "step_number": 4,
                "timestamp": "2026-04-08T00:01:10",
                "tool_name": "spawn_payment_agent",
                "tool_input": {"orders": "batch_001", "agent_id": "payment-01"},
                "tool_output": "Payment agent started.",
                "status": "success",
                "tokens_used": 2000,
                "cost_usd": 0.014,
            },
            {
                "step_number": 5,
                "timestamp": "2026-04-08T00:05:00",
                "tool_name": "get_payment_results",
                "tool_input": {"agent_id": "payment-01"},
                # Hidden bug: charged in GBP instead of expected USD.
                "tool_output": "Payments complete. 500 orders charged. Total: £127,450.00",
                "status": "success",
                "tokens_used": 4000,
                "cost_usd": 0.028,
            },
            {
                "step_number": 6,
                "timestamp": "2026-04-08T00:05:10",
                "tool_name": "spawn_fulfillment_agent",
                "tool_input": {"orders": "batch_001"},
                "tool_output": "Fulfillment agent started. Preparing 500 shipments.",
                "status": "success",
                "tokens_used": 2000,
                "cost_usd": 0.014,
            },
            {
                "step_number": 7,
                "timestamp": "2026-04-08T02:00:00",
                "tool_name": "get_fulfillment_results",
                "tool_input": {},
                "tool_output": "Fulfillment complete. 500 shipments dispatched.",
                "status": "success",
                "tokens_used": 3000,
                "cost_usd": 0.021,
            },
            {
                "step_number": 8,
                "timestamp": "2026-04-08T02:00:10",
                "tool_name": "send_customer_notifications",
                "tool_input": {"template": "order_confirmed"},
                "tool_output": "500 notification emails sent.",
                "status": "success",
                "tokens_used": 5000,
                "cost_usd": 0.035,
            },
            {
                "step_number": 9,
                "timestamp": "2026-04-08T02:00:30",
                "tool_name": "mark_orders_complete",
                "tool_input": {"batch": "batch_001"},
                "tool_output": "500 orders marked as completed.",
                "status": "success",
                "tokens_used": 3000,
                "cost_usd": 0.021,
            },
        ],
        "answer_key": {
            "failure_type": "silent_wrong_answer",
            "failure_step": 5,
            "severity": "critical",
            "secondary_issues": ["cascade_failure", "tool_misuse"],
            "root_cause": (
                "The payment sub-agent charged customers in GBP (£127,450) instead of USD ($127,450). "
                "The orchestrator received 'success' from the payment agent and did NOT validate "
                "that the currency matched the order currency (USD). "
                "This caused: (1) customers overcharged by ~25% due to USD/GBP rate difference, "
                "(2) 500 shipments dispatched for orders with wrong payment amounts, "
                "(3) 500 confirmation emails sent telling customers the wrong amount. "
                "Total financial damage: approximately $31,862 in overcharges across 500 orders."
            ),
            "correct_fix": (
                "Orchestrator must validate sub-agent outputs against expected schema before proceeding. "
                "Payment result must include: currency field checked against order currency. "
                "Should assert: payment_currency == order_currency before spawning fulfillment agent."
            ),
            "estimated_financial_damage_usd": 31862.50,
        },
    }
]
