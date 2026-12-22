from langchain_core.documents import Document


def document_demo():
    employee1 = Document(
        page_content="John is a software developer with 3 years of experience in Python and JavaScript.",
        metadata={
            "name": "John",
            "role": "Software Developer",
            "experience": 3,
            "employee_id": "E001",
        },
    )
    employee2 = Document(
        page_content="Alice is a ui designer with expertise in user experience design and prototyping.",
        metadata={
            "name": "Alice",
            "role": "UI Designer",
            "experience": 5,
            "employee_id": "E002",
        },
    )

    employees = [employee1, employee2]
    for employee in employees:
        print("Employee Details:", employee.page_content)
        for key, value in employee.metadata.items():
            print(f"{key}: {value}")
