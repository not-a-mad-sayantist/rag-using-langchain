from loaders.csv_loader import CSVLoader


def main():
    employees = CSVLoader("employees.csv")
    docs = employees.load()
    print("Loaded Documents:", docs)


if __name__ == "__main__":
    main()
