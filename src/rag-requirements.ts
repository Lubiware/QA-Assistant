import "dotenv/config";
import { StateGraph, END, START, MessagesAnnotation } from "@langchain/langgraph";
import { ChatOllama, OllamaEmbeddings } from "@langchain/ollama";
import { HumanMessage, SystemMessage } from "langchain";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";

// Create Retriever from PDF docuement
async function createRetriever() {
    const loader = new PDFLoader("./documents/ShopSphere_SRS_v1.0.pdf", {
        splitPages: true,
    });

    const documents = await loader.load();
    console.log(`PDF Document Loaded successfully(${documents.length} pages)`);

    // split the document into chunks
    const textSplitter = new RecursiveCharacterTextSplitter({
        chunkSize: 800, 
        chunkOverlap: 150, 
    });

    const chunks = await textSplitter.splitDocuments(documents);
    console.log(`Document split into ${chunks.length} chunks`);

    // Create embeddings for the chunks
    const embeddings = new OllamaEmbeddings({
        model: "nomic-embed-text",
        baseUrl: "http://localhost:11434",
    });

    // store the embeddings in memory
    const vectorStore = await MemoryVectorStore.fromDocuments(chunks, embeddings);

    // return a retriever that can be used to retrieve relevant chunks
    const retriever = vectorStore.asRetriever({
        k: 2, 
    });
    return retriever;
}

// Model
const model = new ChatGoogleGenerativeAI({
    model: "google-genai:gemini-flash-lite-latest",
    //temperature: 0.2,
    //masTokens: 1500,
});

// QA Assistant with RAG
async function qaAssistantNode(state: typeof MessagesAnnotation.State) {
    console.log("QA Assistant Node: Generating response...");

    const retriever = await createRetriever();
    const lastUserMessage = state.messages.at(-1);

    const question = typeof lastUserMessage?.content === "string" ? lastUserMessage.content : "Explain the login requirements";
    const docs = await retriever.invoke(question);
    const context = docs.map((doc, i) => `Chunk ${i+1}:\n${doc.pageContent}`).join("\n\n")

    const systemPrompt = new SystemMessage(`
        You are an AI assistent for software testers.
        Answer questions using only the provided context from the ShopSphere SRS document.
        If the answer is not in the context, say:
        "I dont have enough information to answer that question based on the provided context."
        Be clear and structured in your answers. Use simple language and avoid jargon.
        
        Context: ${context}
        `);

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
    console.log("Starting QA Assistant RAG for Requirements...");

    // Example questions to test
    const questions = [
        "What is ShopSphere and what type of platform is it?",
        "What major capabilities are included in the scope of ShopSphere?",
        "What is out of scope for release 1.0?",
        "What is the password policy defined in the authentication requirements?",
        "Does the system support Google Login?" // Out of Scope
    ];

    for(const question of questions) {
        await runOne(question);
    }

}main().catch(console.error);