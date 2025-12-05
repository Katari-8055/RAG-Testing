import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf"
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { OpenAIEmbeddings } from "@langchain/openai";
import { PineconeStore } from "@langchain/pinecone";
import { Pinecone as PineconeClient } from "@pinecone-database/pinecone";


const embeddings = new OpenAIEmbeddings({
    model: "text-embedding-3-small",
    apiKey: process.env.OPENAI_API_KEY,
});

const pinecone = new PineconeClient({apiKey: process.env.PINECONE_API_KEY});


const pineconeIndex = pinecone.Index("rag-index");

const vectorStore = await PineconeStore.fromExistingIndex(
    embeddings,
    {
        pineconeIndex,
        maxConcurrency: 5,
    }
);


export async function indexTheDocument(filePath) {
    const loader = new PDFLoader(filePath, { splitPages: false });
    const docs = await loader.load();

    const textSplitter = new RecursiveCharacterTextSplitter({ chunkSize: 3000,
  chunkOverlap: 500 });
    const texts = await textSplitter.createDocuments([docs[0].pageContent]);

    console.log("📄 Chunks:", texts.length);

    await vectorStore.addDocuments(texts);

    console.log("🚀 Successfully stored in Pinecone!");
}