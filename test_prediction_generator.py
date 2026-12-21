
from ml_engine.prediction_generator import (
    generate_prediction_code
)

# Generate Python prediction script
code = generate_prediction_code()

# Save generated script
with open(
    "generated_prediction.py",
    "w",
    encoding="utf-8"
) as file:

    file.write(code)

# Verify generated code syntax
compile(
    code,
    "generated_prediction.py",
    "exec"
)

print("Prediction code generated successfully!")
print("Python syntax validation successful!")
