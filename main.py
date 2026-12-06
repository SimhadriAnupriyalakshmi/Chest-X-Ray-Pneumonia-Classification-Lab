
from flask import Flask, render_template, request, jsonify
from pathlib import Path

app = Flask(__name__)

# =====================================
# APPLICATION CONFIGURATION
# =====================================

app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Create upload directory automatically
Path(app.config["UPLOAD_FOLDER"]).mkdir(
    parents=True,
    exist_ok=True
)

# =====================================
# 1. HOME DASHBOARD
# =====================================

@app.route("/")
def home():
    return render_template("index.html")

# =====================================
# 2. PERCEPTRON - AND / OR GATES
# =====================================

@app.route("/perceptron", methods=["GET", "POST"])
def perceptron():

    result = None
    gate = "AND"
    a = 0
    b = 0

    if request.method == "POST":
        try:
            gate = request.form.get("gate", "AND").upper()
            a = int(request.form.get("a", 0))
            b = int(request.form.get("b", 0))

            if gate not in ("AND", "OR"):
                raise ValueError("Invalid gate")

            if a not in (0, 1) or b not in (0, 1):
                raise ValueError("Inputs must be 0 or 1")

            if gate == "AND":
                result = a & b
            else:
                result = a | b

        except (ValueError, TypeError):
            result = None

    return render_template(
        "models/perceptron.html",
        result=result,
        gate=gate,
        a=a,
        b=b
    )

# =====================================
# 3. MULTILAYER PERCEPTRON - XOR GATE
# =====================================

@app.route("/mlp", methods=["GET", "POST"])
def mlp():

    result = None
    a = 0
    b = 0

    if request.method == "POST":
        try:
            a = int(request.form.get("a", 0))
            b = int(request.form.get("b", 0))

            if a not in (0, 1) or b not in (0, 1):
                raise ValueError("Inputs must be 0 or 1")

            result = a ^ b

        except (ValueError, TypeError):
            result = None

    return render_template(
        "models/mlp.html",
        result=result,
        a=a,
        b=b
    )

# =====================================
# 4. CNN MODELS
# =====================================

@app.route("/cnn")
def cnn():
    return render_template("models/cnn.html")

# =====================================
# 5. MODEL ANALYTICS
# =====================================

@app.route("/analytics")
def analytics():
    return render_template("analytics.html")

# =====================================
# 6. AI IMAGE PREDICTION
# =====================================

@app.route("/prediction", methods=["GET", "POST"])
def prediction():

    message = None

    if request.method == "POST":
        message = (
            "Image prediction is not connected yet. "
            "The trained model will be integrated in the next step."
        )

    return render_template(
        "prediction.html",
        message=message
    )

# =====================================
# 7. HEALTH CHECK
# =====================================

@app.route("/health")
def health():
    return jsonify({
        "status": "success",
        "message": "Chest X-Ray Classification Lab is running!"
    })

# =====================================
# 8. FILE SIZE ERROR HANDLER
# =====================================

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "status": "error",
        "message": "File is too large. Maximum size is 10 MB."
    }), 413

# =====================================
# RUN FLASK APPLICATION
# =====================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )