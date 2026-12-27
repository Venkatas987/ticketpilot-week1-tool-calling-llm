# TicketPilot — Week 1: AI-Powered Order Status Assistant

**SkillMe AI Engineer Internship — Week 1 Milestone**  
**GitHub Repository:** [https://github.com/Venkatas987/ticketpilot-week1-tool-calling-llm](https://github.com/Venkatas987/ticketpilot-week1-tool-calling-llm)

TicketPilot is a Python + Google Gemini API Order Status Assistant that demonstrates **genuine LLM function/tool calling**. Instead of guessing shipping updates, Gemini decides when to call a real Python function (`lookup_order_status`), requests execution with structured JSON arguments, receives the function's output, and generates a grounded natural-language answer.

> **Disclaimer:** All order records in `tools.py` are fictional demonstration data. There are no real customer orders, live shipping integrations, or production deployments in this Week 1 project.

---

## 1. Problem Statement

Standard chatbots rely only on their training data and cannot safely answer database-backed questions like *"Where is my order A123?"*—if forced to reply without tools, they risk hallucinating fake tracking information.

## 2. Project Objectives

- Connect securely to Google's Gemini API using the official `google-genai` SDK.
- Declare a structured JSON tool schema for `lookup_order_status(order_id: str) -> dict`.
- Demonstrate genuine model-initiated tool calling (never hardcoding or mocking tool execution).
- Return honest `"Order not found"` answers for unknown orders.
- Answer general greetings naturally **without** unnecessary tool calls.
- Protect API keys using environment variables, `.gitignore`, and secret-safe error formatting.

## 3. Technologies Used

- **Python 3.10+** (verified on Python `3.12.5`)
- **Google Gen AI Python SDK** (`google-genai >= 1.0.0`, verified on `3.0.0`)
- **Gemini Model:** `gemini-3.5-flash-lite` (supports native function calling)
- **python-dotenv** (`>= 1.0.0`, loaded with `override=False`)
- **JSON Schema** (`types.FunctionDeclaration` with `parameters_json_schema`)
- **Git & GitHub**

## 4. Architecture & Workflow

```mermaid
flowchart TD
    A["Customer Query"] --> B["config.py loads API key & model"]
    B --> C["main.py sends query + FunctionDeclaration to Gemini"]
    C --> D{"Did Gemini return a function_call?"}
    D -->|"No (general question)"| E["Return direct natural-language reply"]
    D -->|"Yes (lookup_order_status)"| F["Log raw tool call (name + JSON args)"]
    F --> G["Python executes tools.lookup_order_status(order_id)"]
    G --> H["Log structured dict result"]
    H --> I["Send FunctionResponse (role='user') back to Gemini"]
    I --> J["Gemini generates grounded final response"]
```

## 5. Function-Calling Explanation

A **tool call** (function call) is a structured request returned by an LLM specifying:
1. **Function name** — e.g., `lookup_order_status`
2. **Arguments** — e.g., `{"order_id": "A123"}`

The LLM **does not run Python directly**. `main.py` inspects the model's request, executes the matching local Python function, and returns the structured JSON result in `types.Content(role="user", parts=[types.Part.from_function_response(...)])` so Gemini can generate an accurate final reply.

## 6. Python Tool Explanation

Defined in `tools.py` with the exact signature:

```python
lookup_order_status(order_id: str) -> dict
```

- Searches `ORDER_DATABASE`, a fictional demonstration dictionary of **6 fake orders** (`A123`–`F303`) covering distinct statuses (`Shipped`, `Out for Delivery`, `Processing`, `Delivered`, `Delayed`, `Cancelled`).
- Normalizes casing and whitespace (`"  c789  "` → `"C789"`).
- Returns `{"found": True, "order": {...}}` when found.
- Returns `{"found": False, "error": "Order not found", ...}` when missing.
- Safely handles empty, whitespace-only, or non-string inputs with `{"found": False, "error": "Invalid order ID", ...}`.

## 7. Project Structure

```text
ticketpilot-week1/
├── main.py              # Gemini client, tool declaration, tool-calling loop & --self-test
├── tools.py             # 6 fictional orders + lookup_order_status(order_id: str) -> dict
├── config.py            # load_dotenv(override=False) & secret-safe config validation
├── .env.example         # Safe placeholder template (committed)
├── .gitignore           # Blocks .env, .env.*, __pycache__/, and virtual environments
├── requirements.txt     # google-genai, python-dotenv
├── README.md            # Complete project documentation
└── docs/
    └── screenshots/     # 5 evidence PNGs from live stdout and real disk layout
        ├── 01-project-structure.png
        ├── 02-gemini-tool-calling.png
        ├── 03-python-tool-execution.png
        ├── 04-unknown-order-handling.png
        └── 05-no-unnecessary-tool-call.png
```

## 8. Installation Instructions

```bash
git clone https://github.com/Venkatas987/ticketpilot-week1-tool-calling-llm.git
cd ticketpilot-week1-tool-calling-llm
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

## 9. Gemini API Key Setup

1. Generate a free API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Set `GEMINI_API_KEY` in your system environment **or** copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
   and replace `paste_your_gemini_api_key_here` with your real key.
3. Optional: set `GEMINI_MODEL` to override the default (`gemini-3.5-flash-lite`).

*Note:* `config.py` uses `load_dotenv(dotenv_path=PROJECT_ENV_PATH, override=False)`, so an existing system `GEMINI_API_KEY` environment variable is never overwritten.

## 10. Execution Instructions

Run the 4 built-in live Gemini demo queries:

```bash
python main.py
```

Pass a custom query:

```bash
python main.py "Where is my order A123?"
```

Run the reproducible offline self-test suite (no API key or network required):

```bash
python main.py --self-test
```

## 11. Example Outputs

### Known Order (`A123`)
```text
[STAGE 1 - CUSTOMER QUERY] Where is my order A123?
[STAGE 2 - GEMINI REQUEST] Sending conversation to 'gemini-3.5-flash-lite' (step 1)...
[STAGE 3 - RAW TOOL CALL] name='lookup_order_status', args={"order_id": "A123"}
[STAGE 4 - PYTHON TOOL RESULT] {
  "found": true,
  "order": {
    "order_id": "A123",
    "customer_name": "Rahul",
    "product": "Laptop",
    "status": "Shipped",
    "estimated_delivery": "30 December 2026"
  }
}
[STAGE 2 - GEMINI REQUEST] Sending conversation to 'gemini-3.5-flash-lite' (step 2)...
[STAGE 5 - FINAL RESPONSE]
Hello Rahul! Your order for the **Laptop** (Order ID: A123) has been **Shipped** and is estimated to be delivered by **30 December 2026**. Let me know if you need help with anything else!
```

### Unknown Order (`XYZ999`)
```text
[STAGE 1 - CUSTOMER QUERY] Where is order XYZ999?
[STAGE 3 - RAW TOOL CALL] name='lookup_order_status', args={"order_id": "XYZ999"}
[STAGE 4 - PYTHON TOOL RESULT] {
  "found": false,
  "error": "Order not found",
  "order_id": "XYZ999",
  "message": "Order 'XYZ999' was not found in the system."
}
[STAGE 5 - FINAL RESPONSE]
I couldn't find an order with the ID **XYZ999** in our system. Could you please double-check your order ID and let me know?
```

### General Greeting (`Hello, how are you?`)
```text
[STAGE 1 - CUSTOMER QUERY] Hello, how are you?
[STAGE 3 - TOOL DECISION] No tool call needed; answering directly.
[STAGE 5 - FINAL RESPONSE]
Hello! I'm doing well, thank you for asking. How can I help you today?
```

## 12. Test Results

- **Offline Self-Tests (`python main.py --self-test`):** **13 passed, 0 failed** (valid IDs `A123`/`B456`, normalization `'  c789  '`, unknown ID `XYZ999`, empty/whitespace/non-string IDs, secret-masked `401`/`429`/`404`/connection/runtime errors, and isolated failing-client path).
- **Live Gemini Tests (`python main.py`):** **4/4 passed** (`A123`, `B456`, `XYZ999`, and `Hello, how are you?`).

## 13. Security Practices

- API keys are loaded strictly from environment variables / local `.env` with `override=False`.
- `.env` is excluded in `.gitignore`; only `.env.example` (placeholder text) is committed.
- `format_safe_error()` strips raw exception details and request headers so secrets are never printed.
- Tool arguments are validated inside `lookup_order_status()` before lookup.
- All order data is 100% synthetic demonstration data.

## 14. Screenshots

### 1. Project Structure & Security Layout
![Project Structure](docs/screenshots/01-project-structure.png)

### 2. Gemini Function Calling (`A123`)
![Gemini Function Calling](docs/screenshots/02-gemini-tool-calling.png)

### 3. Python Tool Execution & Grounded Response (`A123`)
![Python Tool Execution](docs/screenshots/03-python-tool-execution.png)

### 4. Unknown Order Handling (`XYZ999`)
![Unknown Order Handling](docs/screenshots/04-unknown-order-handling.png)

### 5. Intelligent Tool Selection (No Unnecessary Tool Call)
![No Unnecessary Tool Call](docs/screenshots/05-no-unnecessary-tool-call.png)

## 15. Future Improvements

- Week 2: Multi-tool triage agent (`lookup_customer`, `create_ticket`, `check_refund_policy`).
- Week 3: RAG over policy documents for grounded support replies.
- Week 4: FastAPI wrapper, automated evaluation suite, and input/output guardrails.
