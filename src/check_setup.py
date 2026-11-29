import sys

def main():
    print("Python:", sys.version.split()[0])
    try:
        import pandas
        import numpy
        import sklearn
        import streamlit
    except ImportError as exc:
        print(f"Missing package: {exc}")
        raise SystemExit(1)
    print("pandas:", pandas.__version__)
    print("numpy:", numpy.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("streamlit:", streamlit.__version__)
    print("Environment check passed.")

if __name__ == "__main__":
    main()
