from langchain_docling.loader import DoclingLoader

FILE_PATH = "https://arxiv.org/pdf/2408.09869"


def main():
    loader = DoclingLoader(file_path=FILE_PATH)
    documents = loader.load()

    print(f"Loaded {len(documents)} documents.")


if __name__ == "__main__":
    main()
