import os
from onnxruntime.quantization import quantize_dynamic, QuantType

# =========================
# FOLDERS
# =========================

input_folder = "models"
output_folder = "quantized_models"

os.makedirs(output_folder, exist_ok=True)

print("\nStarting ONNX quantization...\n")

# =========================
# FIND ALL ONNX FILES
# =========================

onnx_files = [
    f for f in os.listdir(input_folder)
    if f.endswith(".onnx")
]

print(f"Found {len(onnx_files)} ONNX models.\n")

# =========================
# QUANTIZE MODELS
# =========================

for file in onnx_files:

    input_path = os.path.join(input_folder, file)

    output_file = file.replace(".onnx", "_quant.onnx")
    output_path = os.path.join(output_folder, output_file)

    print(f"Quantizing {file}...")

    quantize_dynamic(
        input_path,
        output_path,
        weight_type=QuantType.QInt8
    )

print("\n===================================")
print("ALL MODELS QUANTIZED SUCCESSFULLY")
print("===================================")

print(f"\nQuantized models saved in: {output_folder}")