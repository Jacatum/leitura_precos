"""
Teste direto do modelo Gemma3:4b para OCR
"""

import asyncio
import ollama
import base64
from pathlib import Path
from rich.console import Console

console = Console()

def encode_image(image_path):
    """Codifica imagem em base64"""
    with open(image_path, 'rb') as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

async def test_gemma3_ocr():
    """Teste direto do Gemma3:4b"""
    
    console.print("🧪 Teste Direto - Gemma3:4b vs LLaVA:13b", style="bold blue")
    
    image_path = r"C:\projects\leitor_precos\teste2.jpg"
    
    if not Path(image_path).exists():
        console.print(f"❌ Imagem não encontrada: {image_path}", style="red")
        return
    
    # Codificar imagem
    image_b64 = encode_image(image_path)
    console.print(f"📷 Imagem codificada: {len(image_b64)} caracteres")
    
    prompt = """Leia o texto desta imagem com máxima precisão. 
    Transcreva EXATAMENTE o que está escrito, letra por letra.
    NÃO adicione interpretações ou explicações."""
    
    models_to_test = ["gemma3:4b", "llava:13b"]
    
    client = ollama.Client()
    
    for model in models_to_test:
        console.print(f"\n🔍 Testando modelo: {model}", style="cyan")
        
        try:
            response = client.chat(
                model=model,
                messages=[{
                    'role': 'user',
                    'content': prompt,
                    'images': [image_b64]
                }],
                options={
                    'temperature': 0.0,
                    'num_predict': 512,
                }
            )
            
            result = response['message']['content']
            console.print(f"📝 Resultado {model}:")
            console.print(result)
            console.print("-" * 80)
            
        except Exception as e:
            console.print(f"❌ Erro com {model}: {e}", style="red")

if __name__ == "__main__":
    asyncio.run(test_gemma3_ocr())
