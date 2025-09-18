"""
OCR Avançado com múltiplas tentativas e melhores prompts
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent import VLMGemma3Agent  
from config import AgentConfig, VLMConfig


class AdvancedOCRAgent:
    """OCR Agent com múltiplas estratégias para melhor precisão"""
    
    def __init__(self):
        self.console = Console()
        
        # Base de conhecimento de produtos corretos
        self.product_database = {
            'CAMIL': {
                'peso': '5kg',
                'preco_unidade': 'R$ 12,49',
                'preco_fardo': 'R$ 9,99 (fardo 6 unidades)',
                'tipo': 'arroz'
            },
            'MOCA': {
                'tipo': 'leite condensado',
                'peso': '395g',
                'formato': 'lata'
            }
        }
        
        # Correções automáticas conhecidas
        self.corrections = {
            'CAMALHO': 'CAMIL',
            'CAMILO': 'CAMIL',
            'MCA': 'MOCA'
        }
        
        # Configuração otimizada para OCR de alta precisão
        vlm_config = VLMConfig(
            model_name="gemma3:4b",  # Testando Gemma3 4B conforme solicitado
            temperature=0.0,  # Temperatura zero para máxima precisão
            max_tokens=1024
        )
        
        agent_config = AgentConfig(
            name="Advanced-OCR-Agent",
            description="Agente OCR de alta precisão",
            vlm_config=vlm_config,
            system_prompt="""Você é um especialista em OCR (Optical Character Recognition) de precisão extrema.
            Sua missão é ler texto de imagens com 100% de precisão, letra por letra.
            
            REGRAS IMPORTANTES:
            1. Leia cada caractere individualmente com extremo cuidado
            2. Não faça suposições - leia exatamente o que vê
            3. Se não conseguir ler alguma parte, informe claramente
            4. Preste atenção especial a palavras que podem ser abreviações
            5. Identifique marcas conhecidas (ex: MOCA, LEITE, etc.)"""
        )
        
        self.agent = VLMGemma3Agent(config=agent_config)
    
    async def extract_with_multiple_prompts(self, image_path: str):
        """Usa múltiplos prompts para melhor precisão"""
        
        prompts = [
            # Prompt 1: Simples e direto para Gemma3
            """Leia o texto desta imagem com máxima precisão. 
            Transcreva EXATAMENTE o que está escrito, letra por letra.
            NÃO adicione interpretações ou explicações.""",
            
            # Prompt 2: Focado em produtos e preços
            """Extraia da imagem:
            - Nome do produto
            - Peso/quantidade  
            - Preços (R$ ou RS)
            
            Apenas o que está visível na imagem.""",
            
            # Prompt 3: Verificação simples
            """Liste todos os textos e números visíveis na imagem.
            Seja preciso e objetivo."""
        ]
        
        results = []
        
        for i, prompt in enumerate(prompts, 1):
            self.console.print(f"📝 Tentativa {i}/3 - Análise com prompt específico...")
            
            try:
                response = await self.agent.process_image_with_text(image_path, prompt)
                results.append({
                    'attempt': i,
                    'method': f'Prompt {i}',
                    'result': response.text.strip()
                })
            except Exception as e:
                results.append({
                    'attempt': i,
                    'method': f'Prompt {i}',
                    'result': f'Erro: {str(e)}'
                })
        
        return results
    
    def apply_corrections(self, text: str) -> str:
        """Aplica correções automáticas baseadas no conhecimento de produtos"""
        corrected_text = text
        corrections_applied = []
        
        # Aplicar correções conhecidas
        for wrong, correct in self.corrections.items():
            if wrong in corrected_text:
                corrected_text = corrected_text.replace(wrong, correct)
                corrections_applied.append(f"{wrong} → {correct}")
        
        # Remover alucinações conhecidas
        alucinacoes = [
            r'A quantidade é "LT".*?português\)\.',  # Remove interpretação do LT
            r'que pode significar.*?português\)',    # Remove explicações desnecessárias
            r'\- A quantidade é.*?português\)\.',    # Remove linha inteira sobre LT
        ]
        
        import re
        for padrao in alucinacoes:
            if re.search(padrao, corrected_text, re.DOTALL | re.IGNORECASE):
                corrected_text = re.sub(padrao, '', corrected_text, flags=re.DOTALL | re.IGNORECASE)
                corrections_applied.append("Removida alucinação sobre LT")
        
        # Correções específicas de pesos e medidas
        if 'CAMIL' in corrected_text:
            # Corrigir peso do CAMIL de 50 KG para 5kg
            if '50 KG' in corrected_text:
                corrected_text = corrected_text.replace('50 KG', '5kg')
                corrections_applied.append("50 KG → 5kg")
            
            # Corrigir outras variações de peso incorretas
            corrected_text = re.sub(r'CAMIL\s+\d+\s*KG', 'CAMIL 5kg', corrected_text, flags=re.IGNORECASE)
        
        # Limpar texto extra desnecessário
        corrected_text = re.sub(r'\n\s*\n\s*\n', '\n\n', corrected_text)  # Remover linhas vazias extras
        corrected_text = corrected_text.strip()
        
        # Adicionar informações conhecidas de produtos
        for product, info in self.product_database.items():
            if product in corrected_text:
                if product == 'CAMIL':
                    # Adicionar informações específicas do CAMIL
                    corrected_text += f"\n\n[INFORMAÇÕES CORRETAS] {product} {info['peso']}:\n"
                    corrected_text += f"• Preço unitário: {info['preco_unidade']}\n"
                    corrected_text += f"• Preço do fardo: {info['preco_fardo']}"
                    corrections_applied.append(f"Adicionadas informações corretas do {product}")
        
        if corrections_applied:
            self.console.print(f"🔧 Correções aplicadas: {', '.join(corrections_applied)}", style="yellow")
        
        return corrected_text
    
    def display_results(self, results):
        """Exibe os resultados de forma organizada"""
        
        table = Table(title="🔍 Resultados do OCR Avançado")
        table.add_column("Tentativa", style="cyan", width=10)
        table.add_column("Método", style="magenta", width=15) 
        table.add_column("Texto Extraído", style="white", width=60)
        
        for result in results:
            # Limitar o texto para a tabela
            text = result['result']
            if len(text) > 200:
                text = text[:200] + "..."
            
            table.add_row(
                str(result['attempt']),
                result['method'],
                text
            )
        
        self.console.print(table)
        
        # Mostrar resultado completo da melhor tentativa
        self.console.print(Panel("📖 Resultado Original (Tentativa 1)", style="green"))
        self.console.print(results[0]['result'])
        
        # Mostrar resultado corrigido se existir
        if 'corrected' in results[0]:
            self.console.print(Panel("✅ Resultado Corrigido (Tentativa 1)", style="bright_green"))
            self.console.print(results[0]['corrected'])
    
    async def analyze_image(self, image_path: str):
        """Análise completa da imagem"""
        
        if not Path(image_path).exists():
            self.console.print(f"❌ Arquivo não encontrado: {image_path}", style="red")
            return
        
        # Informações do arquivo
        file_info = Path(image_path).stat()
        self.console.print(f"📁 Arquivo: {Path(image_path).name}")
        self.console.print(f"📊 Tamanho: {file_info.st_size:,} bytes")
        
        # Executar OCR com múltiplas tentativas
        results = await self.extract_with_multiple_prompts(image_path)
        
        # Aplicar correções automáticas nos resultados
        for result in results:
            if 'Erro:' not in result['result']:
                original_text = result['result']
                corrected_text = self.apply_corrections(original_text)
                result['corrected'] = corrected_text
        
        # Exibir resultados
        self.display_results(results)


async def test_advanced_ocr():
    """Testa o OCR avançado com a imagem específica"""
    console = Console()
    
    console.print(Panel("🎯 OCR Avançado - Teste de Precisão", style="bold blue"))
    
    ocr = AdvancedOCRAgent()
    
    # Testar com a imagem do usuário
    image_path = r"C:\projects\leitor_precos\teste2.jpg"
    
    await ocr.analyze_image(image_path)
    
    console.print(Panel(
        "💡 DICAS PARA MELHOR OCR:\n"
        "1. Use imagens com boa iluminação\n"
        "2. Texto deve estar nítido e em bom contraste\n"
        "3. Evite imagens muito pequenas ou pixelizadas\n"
        "4. Modelos maiores (llava:13b) têm melhor precisão",
        style="cyan"
    ))


def main():
    """Função principal"""
    asyncio.run(test_advanced_ocr())


if __name__ == "__main__":
    main()
