from pdf_to_vectordb import ingest_file_to_chroma
from query_vectordb import ask_question


def main():
    while True:
        print("\n1. Ingest PDF/DOCX")
        print("2. Ask Question")
        print("3. Exit")
        choice = input("Choose (1/2/3): ")

        if choice == "1":
            file_path = input("Enter full path of the PDF or DOCX file: ").strip()
            try:
                ingest_file_to_chroma(file_path)
            except Exception as e:
                print(f"❌ Error: {e}")

        elif choice == "2":
            query = input("Enter your question: ")
            ask_question(query)

        elif choice == "3":
            print("👋 Exiting.")
            break

        else:
            print("Invalid choice. Try again.")


if __name__ == "__main__":
    main()
