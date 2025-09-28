import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain_core.documents import Document

# New imports for image processing and multimodal model
from pdf2image import convert_from_path
from PIL import Image
import io
import google.generativeai as genai

# 1. Load environment variables
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

if not google_api_key:
    print("Error: GOOGLE_API_KEY not found in .env file or environment variables.")
    print("Please set GOOGLE_API_KEY='YOUR_GEMINI_API_KEY_HERE' in your .env file.")
    exit()

# Configure the Google Generative AI client for multimodal operations
genai.configure(api_key=google_api_key)

# Define paths and collection name
# Update this list with your actual PDF filenames
PDF_PATHS = [
    "resume.pdf",
    "document_with_tables.pdf", # Placeholder for a PDF with tables
    "document_with_images.pdf"  # Placeholder for a PDF with images
]
CHROMA_DB_DIRECTORY = "chroma_db_multimodal" # A new directory for multimodal content
COLLECTION_NAME = "my_multimodal_docs"

# Global instance for the vision model to avoid re-initializing
vision_model = genai.GenerativeModel("gemini-pro-vision")

def load_and_split_pdf_text(pdf_path: str) -> list[Document]:
    """
    Loads a PDF document, extracts its text, and splits it into smaller chunks.
    This function primarily handles the textual content.
    """
    print(f"Loading text from {pdf_path}...")
    try:
        loader = PyPDFLoader(pdf_path)
        pages = loader.load_and_split()
        print(f"Loaded {len(pages)} pages of text from the PDF.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            add_start_index=True,
        )
        chunks = text_splitter.split_documents(pages)
        print(f"Split PDF text into {len(chunks)} text chunks.")
        return chunks
    except FileNotFoundError:
        print(f"Error: PDF file not found at {pdf_path}")
        return []
    except Exception as e:
        print(f"An error occurred while loading or splitting text from {pdf_path}: {e}")
        return []

def describe_pdf_page_with_vision(pdf_path: str, page_num: int) -> str:
    """
    Converts a specific PDF page to an image and uses Gemini Vision to describe it.
    """
    try:
        # Convert the specific page to an image
        images = convert_from_path(pdf_path, first_page=page_num, last_page=page_num, dpi=200)
        if not images:
            return ""

        img_byte_arr = io.BytesIO()
        images[0].save(img_byte_arr, format='JPEG')
        img_bytes = img_byte_arr.getvalue()

        # Create a Generative Part for the image
        img_part = {
            'mime_type': 'image/jpeg',
            'data': img_bytes
        }

        # Use Gemini Vision to describe the image
        prompt_parts = [
            img_part,
            f"Describe the contents of page {page_num} of this document, focusing on any key text, figures, or tables. Summarize important visual information concisely."
        ]
        
        # Adjust for vision model's invoke
        response = vision_model.generate_content(prompt_parts)
        
        return response.text.strip()
    except Exception as e:
        print(f"Warning: Could not describe image for {pdf_path} page {page_num}: {e}")
        return f"Image description for page {page_num} failed due to: {e}"

def process_pdf_multimodally(pdf_path: str) -> list[Document]:
    """
    Processes a PDF, extracting both text chunks and generating descriptions for its pages
    using a multimodal vision model.
    """
    all_chunks = []

    # 1. Get text chunks
    text_chunks = load_and_split_pdf_text(pdf_path)
    all_chunks.extend(text_chunks)

    # 2. Generate descriptions for each page as an image
    print(f"Generating image descriptions for pages in {pdf_path}...")
    try:
        # Get total number of pages to iterate
        total_pages = convert_from_path(pdf_path, first_page=1, last_page=1, grayscale=True)[0].n_frames

        for page_num in range(1, total_pages + 1):
            description = describe_pdf_page_with_vision(pdf_path, page_num)
            if description and not description.startswith("Image description for page"): # Skip if description failed
                # Create a new Document for the image description
                # Include metadata to link it back to the original PDF and page
                img_doc = Document(
                    page_content=f"Description of page {page_num} of {os.path.basename(pdf_path)}:\n{description}",
                    metadata={"source": pdf_path, "page": page_num, "content_type": "image_description"}
                )
                all_chunks.append(img_doc)
                print(f"  - Described page {page_num}")
            else:
                print(f"  - Skipped description for page {page_num} (empty or failed).")

    except Exception as e:
        print(f"Warning: Could not process images for {pdf_path} due to: {e}")

    print(f"Finished multimodal processing for {pdf_path}. Total chunks: {len(all_chunks)}")
    return all_chunks


def get_embedding_function():
    """
    Initializes and returns the Google Generative AI embedding function.
    """
    print("Initializing Google Generative AI embedding function...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=google_api_key)
    return embeddings

def create_or_get_chroma_db(chunks: list[Document], db_directory: str, collection_name: str, embeddings) -> Chroma:
    """
    Creates a new Chroma DB from text chunks or loads an existing one.
    """
    print(f"\nAttempting to load or create Chroma DB at {db_directory}...")

    # Check if the database directory already exists
    # If it exists AND contains files, attempt to load. Otherwise, create new.
    if os.path.exists(db_directory) and os.listdir(db_directory):
        print("Existing Chroma DB found. Loading it...")
        # Ensure the collection exists before loading
        try:
            db = Chroma(persist_directory=db_directory, embedding_function=embeddings, collection_name=collection_name)
            # You might want to add new documents if this is an incremental update,
            # but for simplicity, we'll assume a fresh create if no documents.
            print("Chroma DB loaded successfully.")
            return db
        except Exception as e:
            print(f"Error loading existing Chroma DB, creating new one: {e}")
            pass # Fall through to creating a new DB

    print("No existing Chroma DB found or failed to load. Creating a new one...")
    db = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=db_directory,
        collection_name=collection_name
    )
    db.persist()
    print("New Chroma DB created and persisted successfully.")
    return db

def main():
    """
    Main function to process multiple PDFs multimodally and store them in Chroma DB.
    """
    all_processed_chunks = []

    # Process each PDF file
    for pdf_path in PDF_PATHS:
        # Check if PDF file exists before processing
        if os.path.exists(pdf_path):
            current_pdf_chunks = process_pdf_multimodally(pdf_path)
            all_processed_chunks.extend(current_pdf_chunks)
        else:
            print(f"Warning: PDF file not found: {pdf_path}. Skipping.")

    if not all_processed_chunks:
        print("No valid PDF content processed. Exiting.")
        exit()

    # 2. Get the embedding function (used for both creation and querying)
    embeddings = get_embedding_function()

    # 3. Create or get the Chroma DB with all processed chunks
    vector_db = create_or_get_chroma_db(all_processed_chunks, CHROMA_DB_DIRECTORY, COLLECTION_NAME, embeddings)

    # Verify by performing a small similarity search across all documents
    print("\nPerforming a sample similarity search to verify storage...")
    query = "What skills are needed for a software engineer role and what kind of projects are mentioned?"
    results = vector_db.similarity_search(query, k=5)

    print(f"Top results for query '{query}':")
    for i, doc in enumerate(results):
        source_info = f"Source: {os.path.basename(doc.metadata.get('source', 'N/A'))}"
        page_info = f"Page: {doc.metadata.get('page', 'N/A')}"
        content_type = f"Type: {doc.metadata.get('content_type', 'text')}"
        print(f"\n--- Result {i+1} ({source_info}, {page_info}, {content_type}) ---")
        print(doc.page_content)

    print("\nMultimodal PDF processing and storage in Chroma DB complete!")
    print(f"Your vector database is located at: {CHROMA_DB_DIRECTORY}")


if __name__ == "__main__":
    main()