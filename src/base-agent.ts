import "dotenv/config";
import { Annotation, END, MessagesAnnotation, START, StateGraph } from "@langchain/langgraph";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { HumanMessage, SystemMessage } from "@langchain/core/messages";

// Model
const model = new ChatGoogleGenerativeAI({
    model: "google-genai:gemini-flash-lite-latest",
    //temperature: 0.2,
    //masTokens: 1500,
});

// QA Assistant System Prompt
const systemPrompt = new SystemMessage(
    `You are an AI QA assistant for software testers.
    Your job is to help with:
    - understanding requirements and acceptance criteria
    - writing test cases
    - generate test data
    - explaining testing concepts and best practices
    
    Rules:
    1. Be clear and concise in your answers.
    2. Use simple language and avoid jargon.
    3. When generating test cases, include:
        - Title
        - Type (Positive, Negative, Edge Case, etc)
        - Steps
        - Expected Result
    4. Do not invent requirements if they are not provided.
    5. Stay focused on QA and Test Automation.
    `
);

// Agent Node
async function qaAssistantNode(state: typeof MessagesAnnotation.State) {
    console.log("QA Assistant Node: Generating response...");

    const response = await model.invoke([systemPrompt, ...state.messages]);

    return {
        messages: [response]
    }
};

// State Graph
const workflow = new StateGraph(MessagesAnnotation)
    .addNode("qa_assistant", qaAssistantNode)
    .addEdge(START, "qa_assistant")
    .addEdge("qa_assistant", END)
const graph = workflow.compile();

// Run the workflow
async function runOne(question: string) {
    console.log("User Question:", question);
    
    const result = await graph.invoke({
        messages: [new HumanMessage(question)]
    });

    const finalMessage = result.messages.at(-1);
    console.log("QA Assistant Response:", finalMessage?.content);
}

async function main() {
    console.log("Starting QA Assistant...");

    // Example questions to test
    const questions = [
        "What is Smoke testing and when should it be performed?",
        "Write a test case for a login feature with valid credentials.",
        "What should I test for password validation in a web application?",
        "Explain the concept of boundary value analysis in testing."
    ];

    for(const question of questions) {
        await runOne(question);
    }

}main().catch(console.error);