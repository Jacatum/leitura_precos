"""
Script principal para executar o agente VLM
"""

import asyncio
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm

from agent import VLMGemma3Agent
from config import DEFAULT_CONFIG


class VLMInterface:
    """Interface interativa para o agente VLM"""
    
    def __init__(self):
        self.console = Console()
        self.agent = None
    
    async def initialize_agent(self):
        """Inicializa o agente VLM"""
        try:
            self.console.print(Panel("🤖 Inicializando VLM Gemma 3 Agent", style="bold blue"))
            self.agent = VLMGemma3Agent(config=DEFAULT_CONFIG)
            self.console.print("✅ Agente inicializado com sucesso!")
            return True
        except Exception as e:
            self.console.print(f"❌ Erro ao inicializar: {e}", style="red")
            return False
    
    async def text_mode(self):
        """Modo de processamento de texto"""
        self.console.print(Panel("📝 Modo Texto", style="green"))
        self.console.print("Digite suas perguntas (ou 'back' para voltar ao menu)")
        
        while True:
            question = Prompt.ask("\n💬 Sua pergunta")
            
            if question.lower() == 'back':
                break
            
            try:
                self.console.print("🤔 Pensando...")
                response = await self.agent.process_text(question)
                self.console.print(Panel(response.text, title="Resposta", style="cyan"))
                
            except Exception as e:
                self.console.print(f"❌ Erro: {e}", style="red")
    
    async def image_mode(self):
        """Modo de processamento de imagens"""
        self.console.print(Panel("🖼️ Modo Imagem", style="yellow"))
        self.console.print("Analise imagens com o agente (ou 'back' para voltar)")
        
        while True:
            image_path = Prompt.ask("\n📁 Caminho da imagem")
            
            if image_path.lower() == 'back':
                break
            
            if not Path(image_path).exists():
                self.console.print("❌ Arquivo não encontrado!", style="red")
                continue
            
            # Opções de análise
            self.console.print("\nTipo de análise:")
            self.console.print("1. Análise completa")
            self.console.print("2. Extrair texto (OCR)")
            self.console.print("3. Pergunta personalizada")
            
            choice = Prompt.ask("Escolha", choices=["1", "2", "3"])
            
            try:
                if choice == "1":
                    self.console.print("🔍 Analisando...")
                    response = await self.agent.analyze_image(image_path)
                    
                elif choice == "2":
                    self.console.print("📖 Extraindo texto...")
                    response = await self.agent.extract_text_from_image(image_path)
                    
                else:
                    prompt = Prompt.ask("💭 Sua pergunta sobre a imagem")
                    self.console.print("🔍 Analisando...")
                    response = await self.agent.process_image_with_text(image_path, prompt)
                
                self.console.print(Panel(response.text, title="Análise", style="magenta"))
                
            except Exception as e:
                self.console.print(f"❌ Erro: {e}", style="red")
    
    async def run(self):
        """Executa a interface principal"""
        self.console.print(Panel("🚀 VLM Gemma 3 Agent Interface", style="bold magenta"))
        
        # Inicializar agente
        if not await self.initialize_agent():
            return
        
        # Menu principal
        while True:
            self.console.print("\n" + "="*50)
            self.console.print("📋 Menu Principal:")
            self.console.print("1. 📝 Modo Texto - Perguntas e respostas")
            self.console.print("2. 🖼️ Modo Imagem - Análise de imagens")
            self.console.print("3. ❌ Sair")
            
            choice = Prompt.ask("Escolha uma opção", choices=["1", "2", "3"])
            
            if choice == "1":
                await self.text_mode()
            elif choice == "2":
                await self.image_mode()
            elif choice == "3":
                if Confirm.ask("Deseja realmente sair?"):
                    break
        
        self.console.print(Panel("👋 Até logo!", style="bold green"))


async def main():
    """Função principal"""
    try:
        interface = VLMInterface()
        await interface.run()
    except KeyboardInterrupt:
        print("\n👋 Saindo...")
    except Exception as e:
        print(f"❌ Erro inesperado: {e}")


if __name__ == "__main__":
    asyncio.run(main())
