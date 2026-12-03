import "dotenv/config";
import * as fs from "fs";
import { Document } from "@langchain/core/documents";
import { StateGraph, END, START, MessagesAnnotation } from "@langchain/langgraph";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { ChatOllama, OllamaEmbeddings } from "@langchain/ollama";
import { MultiServerMCPClient } from "@langchain/mcp-adapters";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { z } from "zod";
import { AIMessage, HumanMessage, SystemMessage } from "langchain";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import path from "path";
import { Metadata } from "pdf-parse";
import { create } from "domain";


// RAG Retriever
async function createRetriever() {
    const fileContent = fs.readFileSync("./documents/login-requirements.txt", "utf-8");

    const document = [
        new Document({
            pageContent: fileContent,
            metadata: { source: "login-requirements.txt" },
        }),
    ]
    
    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 400, 
        chunkOverlap: 60, 
    });

    const chunks = await splitter.splitDocuments(document);
    console.log(`Document split into ${chunks.length} chunks`);

    // Create embeddings for the chunks
    const embeddings = new OllamaEmbeddings({
        model: "nomic-embed-text",
    });

    // store the embeddings in memory
    const vectorStore = await MemoryVectorStore.fromDocuments(chunks, embeddings);

    return vectorStore.asRetriever({ k: 3 });
}

/**
 * Entry point
 * Builds the retriver once, starts the MCP server and loads
 * its tools, binds those tools to the model, assembles a two-node
 * LangGraph and finally asks a fixed list of demo questions before
 * shutting down the MCP client
 */
async function main() {
    console.log("RAG + MCP");

    // Prepare the retriever
    const retriever = await createRetriever();
    console.log("Requirements retriever ready");

    // Connect to QA Utils MCP Server
    const client = new MultiServerMCPClient({
        qaUtils: {
            transport: "stdio",
            command: process.execPath,
            args: ["--import", "tsx", path.resolve("./mcp-servers/qa-utils-server.ts")]
        },
    });

    const tools = await client.getTools();
    console.log("MCP Tools loaded:");
    tools.forEach((tool, i) => console.log(`${i + 1}. ${tool.name}`));

    // Model with MCP tools
    const model = new ChatGoogleGenerativeAI({
        model: "google-genai:gemini-flash-lite-latest",
        temperature: 0,
    }).bindTools(tools);

    const toolNode = new ToolNode(tools);

    async function qaAssistantNode(state: typeof MessagesAnnotation.State) {
        const lastUserMessage = [...state.messages]
            .reverse()
            .find((message) => message.getType() === "human");
        
        const question = typeof lastUserMessage?.content === "string" ? lastUserMessage.content : "Explain the login requirements";
        const docs = await retriever.invoke(question);
        const context = docs.map((doc, i) => `Chunk ${i + 1}:\n${doc.pageContent}`).join("\n\n");

        const systemPrompt = new SystemMessage(`
            You are an AI QA Assistant for software testers.
            You can:
            - answer requirement questions using retrieved context
            - generate test cases from requirements
            - generate test data using MCP tools
            
            When answering requirement questions, use ONLY this context:
            ${context}
            
            If the answer is not in the context say:
            "I dont have enough information in the requirements document.
            
            When the user asks for test data, use MCP tools:
            - generate_test_email
            - generate_test_password
            - generate_mobile_number
            Use the tool arguments when the user specifies a quantity, email prefix, password length, symbol preference, or phone format.
            
            When the user asks for test cases, generate structured cases with:
            - Title
            - Type
            - Steps
            - Expected Result
            - Test Data
            
            Be practical and concise.
            `);
        
        const response = await model.invoke([systemPrompt, ... state.messages]);
        return { messages: [response] };
    }

    // Router
    function shouldContinue(state: typeof MessagesAnnotation.State) {
        const lastMessage = state.messages.at(-1) as AIMessage;

        if(lastMessage.tool_calls && lastMessage.tool_calls.length > 0) {
            return "tools";
        }
        return END;
    }

    // Build Graph
    const workflow = new StateGraph(MessagesAnnotation)
        .addNode("qa_assistant", qaAssistantNode)
        .addNode("tools", toolNode)
        .addEdge(START, "qa_assistant")
        .addConditionalEdges("qa_assistant", shouldContinue, {
            tools: "tools",
            [END]: END,
        })
        .addEdge("tools", "qa_assistant");
    
    const graph = workflow.compile();

    // Demo Questions
    const questions = [
        "What happens after 3 failed login attempts?",
        "Generate 2 login test cases based on the requirements",
        "Generate a test email for the registration testing",
        "Generate a strong password and a mobile number",
        "Generate 2 login test cases and also give test email and password"
    ];

    for(const question of questions) {
        console.log("=".repeat(70));
        console.log("Q:", question);
        console.log("=".repeat(70));

        const result = await graph.invoke({
            messages: [new HumanMessage(question)],
        });

        console.log("\nA:", result.messages.at(-1)?.content);
    }

    await client.close()
}
main().catch(console.error)
