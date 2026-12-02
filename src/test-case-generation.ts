import "dotenv/config";
import { Document } from "@langchain/core/documents";
import { Annotation, END, START, StateGraph } from "@langchain/langgraph";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { OllamaEmbeddings } from "@langchain/ollama";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import * as fs from "node:fs";

// Shared State
const assistantState = Annotation.Root({
    request: Annotation<string>,
    requirementsContext: Annotation<string>,
    testCases: Annotation<string>,
    finalOutput: Annotation<string>,
    next: Annotation<string>
});

// Model
const model = new ChatGoogleGenerativeAI({
    model: "google-genai:gemini-flash-lite-latest",
    //temperature: 0.2,
    //masTokens: 1500,
});

// Retriever
async function createRetriever() {
    const fileContent = fs.readFileSync("./documents/login-requirements.txt", "utf-8");

    const documents = [
        new Document({
            pageContent: fileContent,
            metadata: { source: "login-requirements.txt" },
        }),
    ];

    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 400,
        chunkOverlap: 60
    });

    const splits = await splitter.splitDocuments(documents);

    const embeddings = new OllamaEmbeddings({
        model: "nomic-embed-text",
    });

    const vectorStore = await MemoryVectorStore.fromDocuments(splits, embeddings);
    return vectorStore.asRetriever({ k: 3 });
}

// Retrieve Requirements Node
async function retrieveNode(state: typeof assistantState.State) {
    console.log("Retrieve Agent: Fetching requirements...");

    const retriever = await createRetriever();
    const docs = await retriever.invoke(state.request);

    const context = docs.map((doc, i) => `Chunk ${i + 1}:\n${doc.pageContent}`).join("\n\n");

    return {
        requirementsContext: context,
        next: "generator_agent"
    }
}

// Test Case Generator Node
async function generatorNode(state: typeof assistantState.State) {
    console.log("Generator Agent: Creating structured test cases...");

    const prompt = `
    You are an AI QA Assistant; a test case generator for software testers.
    
    User Request: ${state.request}
    
    Requirements context: ${state.requirementsContext}
    
    Generate four test cases based only on the requirements context.
    If something is not in the context, do not invent it.
    
    Each test case MUST include these exact headings:
    - Title:
    - Type:
    - Preconditions:
    - Steps:
    - Expected Result:
    - Priority:
    `;

    const response = await model.invoke(prompt);
    const content = typeof response.content === "string" ? response.content : JSON.stringify(response.content);

    return {
        testCases: content,
        finalOutput: content,
        next: "end"
    };
}

// Router
function routeNext(state: typeof assistantState.State) {
    if(state.next === "generator_agent") return "generator_agent";
    return END;
}

// Build Graph
const workflow = new StateGraph(assistantState)
    .addNode("retrieve_agent", retrieveNode)
    .addNode("generator_agent", generatorNode)
    .addEdge(START, "retrieve_agent")
    .addConditionalEdges("retrieve_agent", routeNext, {
        generator_agent: "generator_agent",
        [END]: END,
    })
    .addEdge("generator_agent", END);

const graph = workflow.compile();

async function main() {
    console.log("Test Case Generation Workflow\n");

    const result = await graph.invoke({
        request: "Generate login test cases including positive, negative, and boundary scenarios.",
        requirementsContext: "",
        testCases: "",
        finalOutput: "",
        next: ""
    });

    console.log("\n============ REQUIREMENTS CONTEXT ============");
    console.log(result.requirementsContext);

    console.log("\n============ GENERATED TEST CASES ============");
    console.log(result.finalOutput || result.testCases);
}
main().catch(console.error)