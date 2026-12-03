# AI QA Assistant

AI QA Assistant is designed to help software testers turn project requirements into actionable test cases. In a chat-style workflow, testers can ask about acceptance criteria, generate and refine test scenarios, and request sample data for manual or automated testing.

## Planned capabilities

| Capability | What it does |
| --- | --- |
| Requirements Q&A | Uses retrieval-augmented generation (RAG) to ground answers in software requirements specifications and feature documents. |
| Test case generation | Produces structured test cases with preconditions, steps, and expected results. |
| Conversation memory | Carries forward prior requests and generated cases so testers can refine them in follow-up messages. |
| Test data generation | Generates sample email addresses, passwords, and phone numbers. The design supports tool integration through the Model Context Protocol (MCP). |
| Test case review | Suggests improvements to existing cases, such as clearer expected results or additional negative scenarios. |
| Input and output guardrails | Checks that requests are safe and relevant to QA, then validates response structure and quality before returning results. |

## Architecture

LangGraph is configured for workflow orchestration, and LangChain dependencies support model and retrieval integration. The proposed workflow checks the incoming request, loads conversation context, and routes the request to requirements retrieval, test case generation or review, or test data tools. An output guardrail validates the result before it is returned to the tester.

## Repository status

The assistant runs locally through LangGraph Studio or as a command-line demo. It reads the sample login requirements and loads the test-data tools from the local MCP server.

| Path | Contents |
| --- | --- |
| [`documents/login-requirements.txt`](documents/login-requirements.txt) | Sample login requirements used by the assistant. |
| [`langgraph.json`](langgraph.json) | Registers the `qa-assistant` graph and loads the local `.env` file. |
| [`tsconfig.mcp.json`](tsconfig.mcp.json) | TypeScript configuration for MCP server sources. |
| [`package.json`](package.json) | Node.js dependencies for LangChain, LangGraph, Google Generative AI, Ollama, and MCP integration. |

## Run locally

Install dependencies with `npm ci`, set `GOOGLE_API_KEY` in `.env`, and start Ollama with the `nomic-embed-text` model available (`ollama pull nomic-embed-text`).

From the project root, run `npx langgraphjs dev` and select **qa-assistant** in Studio. To run the command-line demo instead, use `node --import tsx src/qa-assistant.ts`.

## Example prompts

| Prompt | Expected behavior |
| --- | --- |
| What are the login acceptance criteria? | Answers from the sample login requirements. |
| Generate four login test cases. | Returns four structured cases based on the requirements. |
| Make the previous cases negative only. | Revises the earlier cases using conversation context. |
| Generate a test email address and password. | Returns sample credentials for testing. |
| Review these login test cases. | Identifies coverage gaps and suggests improvements. |
| Write a poem. | Declines the request as outside the QA scope. |
