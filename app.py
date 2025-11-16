from flask import Flask, request, send_file, render_template, jsonify, session, redirect, url_for
from werkzeug.utils import secure_filename
import os
import zipfile
import io
import re
import uuid
import shutil
import json
import docx2txt
from PyPDF2 import PdfReader

app = Flask(__name__)
app.secret_key = 'your-very-secret-key-change-in-production'  # 🔒 CHANGE IN PRODUCTION!

TEMP_DIR = "temp_llm_builds"
UPLOAD_TEMP_DIR = "temp_uploads"

ALLOWED_EXTENSIONS = {".txt", ".pdf", ".jsonl", ".json", ".csv", ".docx"}

os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(UPLOAD_TEMP_DIR, exist_ok=True)

MODEL_MAP = {
    "Mistral 7B": "mistralai/Mistral-7B-v0.1",
    "TinyLlama 1.1B": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "gpt-neo-1.3B": "EleutherAI/gpt-neo-1.3B",
    "StableLM 2 1.6B": "stabilityai/stablelm-2-1_6b",
    "Pythia 1.4B": "EleutherAI/pythia-1.4b",
    "Llama 3.2-1B": "meta-llama/Llama-3.2-1B",
    "BLING-1B": "llmware/bling-1b-0.1",
    "MobiLlama-1B": "MBZUAI/MobiLlama-1B",
    "SmolLM2-1.7B": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "Pleias-RAG-1B": "PleIAs/Pleias-RAG-1B",
    "Mistral 7B (4-bit)": "unsloth/Mistral-7B-bnb-4bit",
    "TinyLlama 1.1B (4-bit)": "PrunaAI/TinyLlama-1.1B-Chat-v1.0-bnb-4bit",
    "gpt-neo-1.3B (4-bit)": "PrunaAI/EleutherAI-gpt-neo-1.3B-bnb-4bit-smashed",
    "StableLM 2 1.6B (4-bit)": "PrunaAI/stabilityai-stablelm-2-1_6b-bnb-4bit",
    "Pythia 1.4B (4-bit)": "PrunaAI/EleutherAI-pythia-1.4b-bnb-4bit",
    "Llama 3.2-1B (4-bit)": "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
    "SmolLM2-1.7B (4-bit)": "unsloth/SmolLM2-1.7B-4bit",
    "MobiLlama-1B (4-bit)": "MBZUAI/MobiLlama-1B",
    "Mistral 7B (8-bit)": "mistralai/Mistral-7B-v0.1",
    "TinyLlama 1.1B (8-bit)": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "gpt-neo-1.3B (8-bit)": "EleutherAI/gpt-neo-1.3B",
    "StableLM 2 1.6B (8-bit)": "stabilityai/stablelm-2-1_6b",
    "Pythia 1.4B (8-bit)": "EleutherAI/pythia-1.4b",
    "Llama 3.2-1B (8-bit)": "meta-llama/Llama-3.2-1B",
    "SmolLM2-1.7B (8-bit)": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "MobiLlama-1B (8-bit)": "MBZUAI/MobiLlama-1B",
}

def allowed_file(filename):
    return any(filename.lower().endswith(ext) for ext in ALLOWED_EXTENSIONS)

def convert_docx_to_text(docx_path, output_path):
    try:
        text = docx2txt.process(docx_path)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text)
        return True
    except Exception as e:
        app.logger.error(f"DOCX conversion failed: {str(e)}")
        return False

def convert_pdf_to_text(pdf_path, output_path):
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text)
        return True
    except Exception as e:
        app.logger.error(f"PDF conversion failed: {str(e)}")
        return False

@app.route('/')
def index():
    return render_template("index.html", base_models=MODEL_MAP.keys())

@app.route('/LLM')
def llm_info():
    return render_template("llm_info.html")

@app.route('/blog')
def blog():
    return render_template("blogpost.html")

# REMOVED: /pay, /callback, /payment-success routes

@app.route('/generate-zip', methods=['POST'])
def generate_zip():
    # Get form data directly — no payment check
    llm_name = request.form.get('llm_name', '').strip()
    base_model = request.form.get('base_model', '').strip()
    training_files = request.files.getlist('training_files')

    if not llm_name or not base_model:
        return jsonify({"error": "Model name and base model are required."}), 400

    if base_model not in MODEL_MAP:
        return jsonify({"error": f"Unknown base model '{base_model}'."}), 400

    if not training_files or all(f.filename == '' for f in training_files):
        return jsonify({"error": "At least one training file is required."}), 400

    temp_upload_id = str(uuid.uuid4())
    upload_dir = os.path.join(UPLOAD_TEMP_DIR, temp_upload_id)
    os.makedirs(upload_dir, exist_ok=True)

    saved_files = []
    for f in training_files:
        if f.filename and allowed_file(f.filename):
            filename = secure_filename(f.filename)
            filepath = os.path.join(upload_dir, filename)
            f.save(filepath)
            saved_files.append(filename)

    if not saved_files:
        return jsonify({"error": "No valid training files uploaded."}), 400

    # Proceed directly to ZIP generation (no payment verification)
    try:
        safe_zip_name = re.sub(r'[^a-zA-Z0-9\-_]', '_', llm_name)
        if not safe_zip_name:
            return jsonify({"error": "Invalid LLM name."}), 400

        repo_id = MODEL_MAP[base_model]
        load_in_4bit = "(4-bit)" in base_model
        load_in_8bit = "(8-bit)" in base_model

        unique_id = str(uuid.uuid4())[:8]
        llm_folder = os.path.join(TEMP_DIR, f"{safe_zip_name}_{unique_id}")
        data_folder = os.path.join(llm_folder, "data")
        os.makedirs(data_folder, exist_ok=True)

        for filename in saved_files:
            src = os.path.join(upload_dir, filename)
            dst = os.path.join(data_folder, filename)
            shutil.copy2(src, dst)

        all_files = [f for f in os.listdir(data_folder) if os.path.isfile(os.path.join(data_folder, f))]
        for filename in all_files:
            filepath = os.path.join(data_folder, filename)
            name_lower = filename.lower()
            if name_lower.endswith('.docx'):
                txt_path = os.path.join(data_folder, filename.replace('.docx', '.txt'))
                if convert_docx_to_text(filepath, txt_path):
                    os.remove(filepath)
            elif name_lower.endswith('.pdf'):
                txt_path = os.path.join(data_folder, filename.replace('.pdf', '.txt'))
                if convert_pdf_to_text(filepath, txt_path):
                    os.remove(filepath)

        quant_config = ""
        if load_in_4bit:
            quant_config = """
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,"""
        elif load_in_8bit:
            quant_config = """
    load_in_8bit=True,"""

        finetune_code = f'''import os
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import load_dataset, concatenate_datasets
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import json

BASE_MODEL_REPO = "{repo_id}"
DATA_DIR = Path("data")
OUTPUT_DIR = Path("lora_adapter")

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Using device: {{'CUDA' if torch.cuda.is_available() else 'CPU'}}")

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_REPO,{quant_config}
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)
if {load_in_4bit or load_in_8bit}:
    model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_REPO)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token else '[PAD]'

data_files = [str(p) for p in DATA_DIR.iterdir() if p.is_file()]
if not data_files:
    raise FileNotFoundError("No data files found in 'data' directory.")

print(f"Found data files: {{data_files}}")
all_datasets = []

for file_path in data_files:
    ext = Path(file_path).suffix.lower()
    try:
        if ext == '.jsonl':
            ds = load_dataset("json", data_files=file_path, split="train")
        elif ext == '.json':
            ds = load_dataset("json", data_files=file_path, split="train")
        elif ext == '.csv':
            ds = load_dataset("csv", data_files=file_path, split="train")
        elif ext == '.txt':
            ds = load_dataset("text", data_files=file_path, split="train")
        else:
            print(f"Skipping unsupported file: {{file_path}}")
            continue

        def extract_text(example):
            if isinstance(example, str):
                return {{"text": example}}
            if "text" in example:
                return {{"text": str(example["text"])}}
            if "content" in example:
                return {{"text": str(example["content"])}}
            if "prompt" in example and "completion" in example:
                return {{"text": f"{{example['prompt']}} {{example['completion']}}"}}
            if "input" in example and "output" in example:
                return {{"text": f"{{example['input']}} {{example['output']}}"}}
            for k, v in example.items():
                if isinstance(v, str):
                    return {{"text": v}}
            return {{"text": json.dumps(example)}}

        ds = ds.map(extract_text, remove_columns=ds.column_names)
        all_datasets.append(ds)
        print(f"Loaded {{len(ds)}} samples from {{file_path}}")
    except Exception as e:
        print(f"Failed to load {{file_path}}: {{e}}")

if not all_datasets:
    raise ValueError("No valid datasets could be loaded.")

final_dataset = concatenate_datasets(all_datasets) if len(all_datasets) > 1 else all_datasets[0]

def tokenize_fn(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)

tokenized_dataset = final_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    save_steps=500,
    save_total_limit=2,
    logging_steps=100,
    fp16=torch.cuda.is_available(),
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

if __name__ == "__main__":
    print(f"🚀 Fine-tuning {{BASE_MODEL_REPO}} with LoRA...")
    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("✅ LoRA adapter saved to 'lora_adapter' folder.")
'''
        with open(os.path.join(llm_folder, "finetune.py"), "w", encoding="utf-8") as f:
            f.write(finetune_code.strip())

        app_code = f'''import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "{repo_id}"
ADAPTER_PATH = "lora_adapter"

if not os.path.exists(ADAPTER_PATH):
    raise FileNotFoundError(f"LoRA adapter not found at {{ADAPTER_PATH}}. Run finetune.py first!")

print("🦙 Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,{quant_config}
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

print("🔗 Applying LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

if torch.cuda.is_available():
    model = model.cuda()

print("💬 Model ready! Type 'quit' to exit.")
while True:
    user_input = input("\\nYou: ")
    if user_input.lower() in {{'quit', 'exit'}}:
        break
        
    inputs = tokenizer(user_input, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=150, do_sample=True, temperature=0.7, top_p=0.9)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("Bot:", response.replace(user_input, "").strip())
'''
        with open(os.path.join(llm_folder, "app.py"), "w", encoding="utf-8") as f:
            f.write(app_code.strip())

        chat_ui_code = f'''import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import gradio as gr

BASE_MODEL = "{repo_id}"
ADAPTER_PATH = "lora_adapter"

print("🦙 Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,{quant_config}
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

print("🔗 Applying LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

if torch.cuda.is_available():
    model = model.cuda()

def respond(message, history):
    full_input = ""
    for human, ai in history:
        full_input += f"User: {{human}}\\nAssistant: {{ai}}\\n"
    full_input += f"User: {{message}}\\nAssistant:"

    inputs = tokenizer(full_input, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id else tokenizer.eos_token_id
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    assistant_reply = response.split("Assistant:")[-1].strip()
    return assistant_reply

with gr.Blocks(title="MyOwnLLM Chat", theme=gr.themes.Soft()) as demo:
    gr.Markdown(f"### 💬 Chat with your fine-tuned **{{os.path.basename(os.getcwd())}}** model")
    gr.Markdown("Powered by MyOwnLLM — your data, your model. All processing happens locally on your machine.")
    
    chatbot = gr.Chatbot(height=500, bubble_full_width=False, avatar_images=("🧑", "🤖"))
    msg = gr.Textbox(placeholder="Type your message here...", container=False, scale=7)
    clear = gr.Button("Clear Chat", scale=1)

    msg.submit(respond, [msg, chatbot], [msg, chatbot], queue=False)
    clear.click(lambda: None, None, chatbot, queue=False)

if __name__ == "__main__":
    print("🌍 Launching web UI at http://localhost:7860")
    demo.launch(inbrowser=True)
'''
        with open(os.path.join(llm_folder, "chat_ui.py"), "w", encoding="utf-8") as f:
            f.write(chat_ui_code.strip())

        with open(os.path.join(llm_folder, "requirements.txt"), "w", encoding="utf-8") as f:
            f.write("torch transformers datasets peft accelerate bitsandbytes gradio\n")

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(llm_folder):
                for file in files:
                    filepath = os.path.join(root, file)
                    arcname = os.path.relpath(filepath, llm_folder)
                    zf.write(filepath, arcname)
        zip_buffer.seek(0)

        shutil.rmtree(llm_folder, ignore_errors=True)
        shutil.rmtree(upload_dir, ignore_errors=True)

        return send_file(
            zip_buffer,
            mimetype="application/zip",
            as_attachment=True,
            download_name=f"{safe_zip_name}.zip"
        )

    except Exception as e:
        import traceback
        app.logger.error(traceback.format_exc())
        return jsonify({"error": f"ZIP generation failed: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)