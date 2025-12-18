import sys

try:
    from pypdf import PdfReader
    reader = PdfReader("extra_credit_assignment.pdf")
    with open("assignment.txt", "w") as f:
        for page in reader.pages:
            f.write(page.extract_text())
            f.write("\n")
    print("Success with pypdf")
except ImportError:
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader("extra_credit_assignment.pdf")
        with open("assignment.txt", "w") as f:
            for page in reader.pages:
                f.write(page.extract_text())
                f.write("\n")
        print("Success with PyPDF2")
    except ImportError:
        print("No PDF library found")
except Exception as e:
    print(f"Error: {e}")
