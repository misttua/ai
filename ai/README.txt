POKETWO AI SERVER - QUICK START

1. Unzip your trained artifacts.zip into the artifacts/ folder so it contains:
   - artifacts/labels.json
   - artifacts/poketwo_model.onnx
   - artifacts/poketwo_model.onnx.data

2. Install dependencies:
   pip install -r requirements-server.txt

3. Start the server:
   python server.py

4. In your lemon bot config.js:
   aiCatch: true,
   aiHostname: "http://YOUR_SERVER_IP:8000",
   aiLicenseKey: "my-secret-poketwo-key-123",
   aiMinConfidence: 65,
