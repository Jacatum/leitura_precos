"""
Exemplo completo do VLM Agent integrado com Agno
"""

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent import VLMGemma3Agent
from config import AgentConfig, VLMConfig


def main():
    """Demonstração completa do agente com Agno"""
    console = Console()
    
    console.print(Panel("🚀 VLM Gemma 3 + Framework Agno - Demo Completo", style="bold blue"))
    
    # Configuração otimizada
    vlm_config = VLMConfig(
        model_name="gemma2:9b",
        temperature=0.7,
        max_tokens=512  # Resposta mais concisa
    )
    
    agent_config = AgentConfig(
        name="Agno-VLM-Pro",
        description="Agente VLM profissional usando Agno framework",
        vlm_config=vlm_config
    )
    
    try:
        # Inicializar agente
        console.print("🔧 Inicializando agente Agno...")
        agent = VLMGemma3Agent(config=agent_config)
        
        # Informações do agente
        table = Table(title="Informações do Agente")
        table.add_column("Propriedade", style="cyan")
        table.add_column("Valor", style="green")
        
        table.add_row("Nome", agent.name)
        table.add_row("Descrição", agent.description)
        table.add_row("Modelo", agent.config.vlm_config.model_name)
        table.add_row("Temperatura", str(agent.config.vlm_config.temperature))
        table.add_row("Max Tokens", str(agent.config.vlm_config.max_tokens))
        
        console.print(table)
        
        # Demonstrações
        examples = [
            {
                "title": "📚 Explicação Técnica",
                "prompt": "Explique brevemente o que é Deep Learning.",
                "style": "green"
            },
            {
                "title": "🎭 Criatividade",
                "prompt": "Escreva um haiku sobre inteligência artificial.",
                "style": "magenta"
            },
            {
                "title": "🔍 Análise",
                "prompt": "Quais são 3 vantagens do Python para iniciantes?",
                "style": "yellow"
            }
        ]
        
        for example in examples:
            console.print(Panel(f"{example['title']}", style=example['style']))
            console.print(f"❓ Pergunta: {example['prompt']}")
            
            # Usar o método run do Agno
            response = agent.run(example['prompt'])
            console.print(f"🤖 Resposta:")
            console.print(response)
            console.print()
        
        # Demonstrar uso programático
        console.print(Panel("💻 Uso Programático", style="bold cyan"))
        
        questions = [
            "O que é machine learning?",
            "Como funciona uma rede neural?",
            "Qual a diferença entre IA e ML?"
        ]
        
        responses = []
        for question in questions:
            response = agent.run(question)
            responses.append({
                'question': question,
                'response': response[:100] + "..." if len(response) > 100 else response
            })
        
        # Mostrar resultados em tabela
        results_table = Table(title="Respostas em Lote")
        results_table.add_column("Pergunta", style="cyan", width=30)
        results_table.add_column("Resposta (resumida)", style="white", width=50)
        
        for item in responses:
            results_table.add_row(item['question'], item['response'])
        
        console.print(results_table)
        
        # Status final
        console.print(Panel(
            "✅ Demo concluída com sucesso!\n"
            "🎯 O agente VLM está totalmente integrado com o framework Agno\n"
            "🚀 Pronto para uso em aplicações reais!",
            style="bold green"
        ))
        
    except Exception as e:
        console.print(f"❌ Erro: {e}", style="bold red")


if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    main()
