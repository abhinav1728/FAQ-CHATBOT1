# Install Tesseract OCR for Windows

## Step 1: Download Tesseract
1. Go to: https://github.com/UB-Mannheim/tesseract/wiki
2. Download the Windows installer (tesseract-ocr-w64-setup-5.3.3.20231005.exe or latest)
3. Run the installer as Administrator

## Step 2: Install Tesseract
1. Choose installation directory (default: C:\Program Files\Tesseract-OCR)
2. Make sure to select "Additional language data" if you need other languages
3. Complete the installation

## Step 3: Add to System PATH
1. Open System Properties > Environment Variables
2. Add to PATH: C:\Program Files\Tesseract-OCR
3. Or run this command in PowerShell as Admin:
   ```
   $env:PATH += ";C:\Program Files\Tesseract-OCR"
   ```

## Step 4: Test Installation
Run in command prompt:
```
tesseract --version
```

## Alternative: Quick Install with Chocolatey
If you have Chocolatey installed:
```
choco install tesseract
```

## Alternative: Quick Install with Scoop
If you have Scoop installed:
```
scoop install tesseract
```

After installation, restart your terminal and try running the PDF processor again.
