import importlib
packages = ['tensorflow', 'streamlit', 'cv2', 'numpy', 'PIL', 'pyttsx3', 'fpdf']
for pkg in packages:
    try:
        module = importlib.import_module(pkg)
        print(pkg, 'OK')
    except Exception as e:
        print(pkg, 'ERR', type(e).__name__, e)
