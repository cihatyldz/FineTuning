# 🧠 LLaMA 3.2 R1-Style Reasoning Fine-Tuning

DeepSeek R1 tarzı **stream-of-consciousness** (bilinç akışı) düşünme yeteneği kazandırmak için **Llama-3.2-3B-Instruct** modelinin LoRA ile fine-tuning'i.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗_Transformers-Latest-yellow)
![Colab](https://img.shields.io/badge/Google_Colab-T4_GPU-orange?logo=googlecolab&logoColor=white)

## 📋 Proje Hakkında

Bu proje, LLM'lere **adım adım akıl yürütme** (chain-of-thought reasoning) yeteneği kazandırmayı amaçlar. Model, bir problemi çözmeden önce:

- 🔄 Düşüncelerini iteratif olarak geliştirir
- 🤔 Kendi varsayımlarını sorgular
- ✅ Sonuca varmadan önce farklı yaklaşımları değerlendirir

## 🛠️ Kullanılan Teknolojiler

| Bileşen | Açıklama |
|---------|----------|
| **Base Model** | [unsloth/Llama-3.2-3B-Instruct](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct) |
| **Dataset** | [ServiceNow-AI/R1-Distill-SFT](https://huggingface.co/datasets/ServiceNow-AI/R1-Distill-SFT) |
| **Fine-Tuning** | LoRA (Low-Rank Adaptation) |
| **Framework** | [Unsloth](https://github.com/unslothai/unsloth) + Hugging Face TRL |
| **Donanım** | Google Colab T4 GPU |

## ⚙️ LoRA Konfigürasyonu

```python
r = 16                    # LoRA rank
lora_alpha = 16           # LoRA alpha (scaling factor)
lora_dropout = 0          # Dropout oranı
target_modules = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]
```

## 📊 Eğitim Parametreleri

| Parametre | Değer |
|-----------|-------|
| Batch Size | 2 |
| Gradient Accumulation | 4 |
| Learning Rate | 2e-4 |
| Max Steps | 60 |
| Warmup Steps | 5 |
| Optimizer | AdamW 8-bit |
| Precision | BF16/FP16 |
| Max Sequence Length | 2048 |

## 🚀 Kurulum ve Kullanım

### 1. Gereksinimleri Yükle

```bash
pip install unsloth
```

### 2. Notebook'u Çalıştır

Notebook'u Google Colab'da açın ve **T4 GPU** runtime seçin:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

### 3. Inference Örneği

```python
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

# Model yükle
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name='your-finetuned-model',
    max_seq_length=2048,
    load_in_4bit=True
)

# Inference modu
FastLanguageModel.for_inference(model)

# Prompt hazırla
sys_prompt = """You are a reflective assistant engaging in thorough, iterative reasoning, mimicking human stream-of-consciousness thinking. Your approach emphasizes exploration, self-doubt, and continuous refinement before coming up with an answer.
<problem>
{}
</problem>
"""

message = sys_prompt.format("How many 'r's are present in 'strawberry'?")

messages = [{"role": "user", "content": message}]
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt"
).to("cuda")

outputs = model.generate(
    input_ids=inputs, 
    max_new_tokens=1024, 
    temperature=1.5, 
    min_p=0.1
)
response = tokenizer.batch_decode(outputs)
print(response[0])
```

## 📁 Proje Yapısı

```
├── FineTuning.ipynb    # Ana eğitim notebook'u
├── README.md           # Bu dosya
└── outputs/            # Eğitim çıktıları ve checkpoints
```

## 📈 Eğitim Sonuçları

Eğitim boyunca loss değerleri düşüş göstermiştir:

| Step | Training Loss |
|------|---------------|
| 1 | 1.2638 |
| 10 | 0.6066 |
| 30 | 0.4724 |
| 60 | 0.5035 |

## 🎯 Örnek Çıktı

**Soru:** "How many 'r's are present in 'strawberry'?"

Model, bu soruyu cevaplamadan önce düşünce sürecini açıkça gösterir ve adım adım harfleri sayarak doğru cevaba ulaşır.

## 📚 Kaynaklar

- [Unsloth Documentation](https://github.com/unslothai/unsloth)
- [Hugging Face TRL](https://huggingface.co/docs/trl)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [DeepSeek R1](https://github.com/deepseek-ai/DeepSeek-R1)

## 📄 Lisans

Bu proje MIT lisansı altında sunulmaktadır.

## 🤝 Katkıda Bulunma

Pull request'ler kabul edilmektedir. Büyük değişiklikler için lütfen önce bir issue açarak tartışmaya başlayın.

---

⭐ Bu projeyi beğendiyseniz yıldız vermeyi unutmayın!
